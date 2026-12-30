// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// Host launch, GPU weight repack, and Python bindings for gfx936 W4A8 MegaMoE prefill.

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx936__)
#error "W4A8 gfx936 MegaMoE requires the gfx936 device target"
#endif

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <tuple>

#include <torch/python.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAFunctions.h>
#include <hip/hip_runtime.h>

#include "kernels/w4a8_gfx936/buffer_layout_w4a8_gfx936.cuh"
#include "kernels/w4a8_gfx936/repack_w4a8_gfx936.cuh"
#include "kernels/w4a8_gfx936/mega_moe_preprocess_w4a8_gfx936.cuh"
#include "kernels/w4a8_gfx936/mega_moe_kernel_w4a8_gfx936.cuh"

namespace deep_gemm::mega::w4a8_gfx936 {

static inline void gfx936_hip_check(hipError_t err) {
    TORCH_CHECK(err == hipSuccess, "W4A8 gfx936 HIP error: ", hipGetErrorString(err));
}

static inline int gfx936_env_int(const char* name, int fallback) {
    const char* v = std::getenv(name);
    return (v && v[0]) ? std::atoi(v) : fallback;
}

static void require_gfx936_arch() {
    const auto* props = at::cuda::getCurrentDeviceProperties();
    const std::string_view arch = props ? props->gcnArchName : "";
    TORCH_CHECK(arch.substr(0, arch.find(':')) == "gfx936",
                "W4A8 gfx936 MegaMoE requires gfx936, got ", arch);
}

// The slot and preprocess bindings do not receive IH. Each supported (H, topk)
// pair has a single intermediate width.
static int gfx936_intermediate_width(int hidden, int topk) {
    if (hidden == 5120 && (topk == 6 || topk == 3)) return 2304;
    if (hidden == 1536 && topk == 16) return 1536;
    return 0;
}

static void check_gfx936_topology(
    int num_ranks, int num_experts, int t_max, int num_topk, int hidden, int ih)
{
    TORCH_CHECK(num_ranks >= 1 && num_ranks <= kMaxRanks,
                "W4A8 gfx936 supports 1..", kMaxRanks, " ranks, got ", num_ranks);
    TORCH_CHECK(num_experts > 0 && (num_experts % num_ranks) == 0,
                "num_experts must be positive and divisible by num_ranks");
    const int epr = num_experts / num_ranks;
    TORCH_CHECK(epr >= 1 && epr <= kMaxEPR,
                "W4A8 gfx936 supports 1..", kMaxEPR, " experts/rank, got ", epr);
    TORCH_CHECK(num_experts <= kMaxETot,
                "W4A8 gfx936 supports up to ", kMaxETot, " total experts, got ", num_experts);
    TORCH_CHECK(t_max >= 1 && t_max <= 131072,
                "W4A8 gfx936 supports num_max_tokens_per_rank in [1, 131072], got ", t_max);
    TORCH_CHECK(ih > 0 && ih == gfx936_intermediate_width(hidden, num_topk),
                "W4A8 gfx936 supports (H=5120, IH=2304, topk=6/3) and "
                "(H=1536, IH=1536, topk=16), got H=", hidden,
                " IH=", ih, " topk=", num_topk);
}

static void check_gfx936_combine_dtype(int combine_dtype) {
    TORCH_CHECK(combine_dtype >= 0 && combine_dtype <= 2,
                "W4A8 gfx936 combine_dtype must be 0 (int8), 1 (fp8) or 2 (bf16), got ",
                combine_dtype);
}

static pybind11::dict w4a8_gfx936_layout_sizes(
    int num_ranks, int num_experts, int t_max, int num_topk, int hidden, int ih,
    int combine_dtype = 0)
{
    check_gfx936_topology(num_ranks, num_experts, t_max, num_topk, hidden, ih);
    check_gfx936_combine_dtype(combine_dtype);
    const uint32_t epr = static_cast<uint32_t>(num_experts / num_ranks);
    const auto u_off = UncachedIpcOffsets::compute(num_ranks, epr, t_max, num_topk, hidden);
    const auto c_off = CombineIpcOffsets::compute(
        t_max, num_topk, hidden, static_cast<CombineDtype>(combine_dtype));
    const auto l_off = LocalWorkOffsets::compute(num_ranks, epr, t_max, num_topk, hidden, ih);

    pybind11::dict d;
    d["uncached_bytes"]  = static_cast<int64_t>(u_off.total_bytes);
    d["combine_bytes"]   = static_cast<int64_t>(c_off.total_bytes);
    d["local_bytes"]     = static_cast<int64_t>(l_off.total_bytes);
    d["mailbox_bytes"]   = static_cast<int64_t>(sizeof(HangFixMailbox));
    d["max_pool_tokens"] = static_cast<int64_t>(l_off.max_pool);
    d["max_blks"]        = static_cast<int64_t>(l_off.max_blks);
    return d;
}

static std::tuple<torch::Tensor, int64_t, pybind11::bytes>
w4a8_gfx936_allocate_cached_ipc_buffer(int64_t num_bytes)
{
    TORCH_CHECK(num_bytes > 0, "num_bytes must be positive");
    struct HipPtrGuard {
        void* ptr = nullptr;
        ~HipPtrGuard() { if (ptr) (void)hipFree(ptr); }
    } guard;
    gfx936_hip_check(hipMalloc(&guard.ptr, static_cast<size_t>(num_bytes)));
    gfx936_hip_check(hipMemset(guard.ptr, 0, static_cast<size_t>(num_bytes)));
    gfx936_hip_check(hipDeviceSynchronize());

    hipIpcMemHandle_t handle{};
    gfx936_hip_check(hipIpcGetMemHandle(&handle, guard.ptr));

    int device = 0;
    gfx936_hip_check(hipGetDevice(&device));
    void* raw = guard.ptr;
    guard.ptr = nullptr;
    auto options = torch::TensorOptions()
        .dtype(torch::kInt8)
        .device(torch::Device(torch::kCUDA, device));
    auto tensor = torch::from_blob(raw, {num_bytes}, options);
    pybind11::bytes handle_bytes(reinterpret_cast<const char*>(&handle), sizeof(handle));
    return {tensor, reinterpret_cast<int64_t>(raw), handle_bytes};
}

// The header holds pointers into separate IPC slots. Only the local workspace
// layout describes the allocation backing local_buf.
static LocalWorkOffsets check_local_work(
    const torch::Tensor& local_buf, int num_ranks, int num_experts, int t_max,
    int num_topk, int hidden, int ih)
{
    check_gfx936_topology(num_ranks, num_experts, t_max, num_topk, hidden, ih);
    TORCH_CHECK(local_buf.is_cuda() && local_buf.get_device() == c10::cuda::current_device() &&
                local_buf.is_contiguous(), "local_buf must be contiguous on the current CUDA device");
    const auto offsets = LocalWorkOffsets::compute(
        num_ranks, num_experts / num_ranks, t_max, num_topk, hidden, ih);
    const auto bytes = local_buf.nbytes();
    TORCH_CHECK(bytes >= offsets.total_bytes,
                "local_buf too small: need ", offsets.total_bytes, " bytes, got ", bytes);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(local_buf.data_ptr()) % alignof(LocalWorkHeader) == 0,
                "local_buf must be aligned to ", alignof(LocalWorkHeader), " bytes");
    return offsets;
}

static pybind11::dict w4a8_gfx936_init_local_work(
    torch::Tensor local_buf,
    int64_t slot0_my_u_ptr,
    int64_t slot1_my_u_ptr,
    torch::Tensor slot0_peers_u_ptrs,
    torch::Tensor slot1_peers_u_ptrs,
    torch::Tensor slot0_peers_c_ptrs,
    torch::Tensor slot1_peers_c_ptrs,
    int64_t slot0_my_c_ptr,
    int64_t slot1_my_c_ptr,
    torch::Tensor peers_mb_ptrs,
    int64_t my_mb_ptr,
    int num_ranks,
    int num_experts,
    int t_max,
    int num_topk,
    int hidden,
    int ih)
{
    const auto l_off = check_local_work(local_buf, num_ranks, num_experts, t_max, num_topk, hidden, ih);
    for (const auto* table : {&slot0_peers_u_ptrs, &slot1_peers_u_ptrs, &slot0_peers_c_ptrs,
                              &slot1_peers_c_ptrs, &peers_mb_ptrs}) {
        TORCH_CHECK(table->device() == local_buf.device() && table->is_contiguous() &&
                    table->scalar_type() == torch::kInt64 && table->numel() >= num_ranks,
                    "W4A8 peer tables require one contiguous int64 pointer per rank on the local device");
    }

    auto* base = static_cast<uint8_t*>(local_buf.data_ptr());
    LocalWorkHeader hdr{};
    hdr.blk_arrived     = reinterpret_cast<uint32_t*>(base + l_off.off_blk_arrived);
    hdr.l1_done         = reinterpret_cast<uint32_t*>(base + l_off.off_l1_done);
    hdr.req_q           = reinterpret_cast<uint32_t*>(base + l_off.off_req_q);
    hdr.l1_meta         = reinterpret_cast<uint32_t*>(base + l_off.off_l1_meta);
    hdr.l1_tok_sf       = reinterpret_cast<float*>(base + l_off.off_l1_tok_sf);
    hdr.l1_tok_i8       = reinterpret_cast<int8_t*>(base + l_off.off_l1_tok_i8);
    hdr.q_buf           = reinterpret_cast<int8_t*>(base + l_off.off_q_buf);
    hdr.qs_grp          = reinterpret_cast<float*>(base + l_off.off_qs_grp);
    hdr.qs_chwise       = reinterpret_cast<float*>(base + l_off.off_qs_chwise);
    hdr.local_comb_sc   = reinterpret_cast<float*>(base + l_off.off_local_comb_sc);
    hdr.max_blks        = l_off.max_blks;
    hdr.max_pool        = l_off.max_pool;
    hdr.device_epoch    = 0ull;
    hdr.slot_my_u[0]    = reinterpret_cast<uint8_t*>(slot0_my_u_ptr);
    hdr.slot_my_u[1]    = reinterpret_cast<uint8_t*>(slot1_my_u_ptr);
    hdr.slot_peers_u[0] = reinterpret_cast<uint8_t* const*>(slot0_peers_u_ptrs.data_ptr());
    hdr.slot_peers_u[1] = reinterpret_cast<uint8_t* const*>(slot1_peers_u_ptrs.data_ptr());
    hdr.slot_peers_c[0] = reinterpret_cast<uint8_t* const*>(slot0_peers_c_ptrs.data_ptr());
    hdr.slot_peers_c[1] = reinterpret_cast<uint8_t* const*>(slot1_peers_c_ptrs.data_ptr());
    hdr.slot_my_c[0]    = reinterpret_cast<const uint8_t*>(slot0_my_c_ptr);
    hdr.slot_my_c[1]    = reinterpret_cast<const uint8_t*>(slot1_my_c_ptr);
    hdr.peers_mb        = reinterpret_cast<HangFixMailbox* const*>(peers_mb_ptrs.data_ptr());
    hdr.my_mb           = reinterpret_cast<HangFixMailbox*>(my_mb_ptr);
    hdr.l1_tok_sfrsum   = reinterpret_cast<uint64_t*>(base + l_off.off_l1_tok_sfrsum);
    hdr.qs_sfrsum       = reinterpret_cast<uint64_t*>(base + l_off.off_qs_sfrsum);
    gfx936_hip_check(hipMemcpy(base, &hdr, sizeof(hdr), hipMemcpyHostToDevice));

    auto dev = local_buf.device();
    auto i8_opts = torch::TensorOptions().dtype(torch::kInt8).device(dev);
    pybind11::dict out;
    out["l1_acts"] = torch::from_blob(
        hdr.l1_tok_i8, {static_cast<int64_t>(l_off.max_pool), hidden}, i8_opts);
    out["l2_acts"] = torch::from_blob(
        hdr.q_buf, {static_cast<int64_t>(l_off.max_pool), ih}, i8_opts);
    return out;
}

static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
w4a8_gfx936_slice_uncached_slot(
    torch::Tensor slot_buf,
    int num_ranks, int num_experts, int t_max, int num_topk, int hidden)
{
    check_gfx936_topology(num_ranks, num_experts, t_max, num_topk, hidden,
                          gfx936_intermediate_width(hidden, num_topk));
    TORCH_CHECK(slot_buf.is_cuda() && slot_buf.is_contiguous(),
                "slot_buf must be a contiguous CUDA tensor");
    const uint32_t epr = static_cast<uint32_t>(num_experts / num_ranks);
    const auto u_off = UncachedIpcOffsets::compute(num_ranks, epr, t_max, num_topk, hidden);
    const uint64_t avail = static_cast<uint64_t>(slot_buf.numel()) *
                           static_cast<uint64_t>(slot_buf.element_size());
    TORCH_CHECK(avail >= u_off.total_bytes, "slot_buf too small");

    auto* base = static_cast<uint8_t*>(slot_buf.data_ptr());
    auto dev = slot_buf.device();
    auto x = torch::from_blob(
        base + u_off.off_in_i8, {t_max, hidden},
        torch::TensorOptions().dtype(torch::kInt8).device(dev));
    auto x_sf = torch::from_blob(
        base + u_off.off_in_sf, {t_max},
        torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    auto topk_idx = torch::from_blob(
        base + u_off.off_in_topk_idx, {t_max, num_topk},
        torch::TensorOptions().dtype(torch::kInt64).device(dev));
    auto topk_w = torch::from_blob(
        base + u_off.off_in_topk_w, {t_max, num_topk},
        torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    return {x, x_sf, topk_idx, topk_w};
}

static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
w4a8_gfx936_repack_weights(
    torch::Tensor w13_v1, torch::Tensor w13s_v1,
    torch::Tensor w2_v1,  torch::Tensor w2s_v1)
{
    require_gfx936_arch();
    TORCH_CHECK(w13_v1.is_cuda() && w13s_v1.is_cuda() && w2_v1.is_cuda() && w2s_v1.is_cuda(),
                "W4A8 gfx936 repack requires CUDA tensors");
    TORCH_CHECK(w13_v1.dim() == 3 && w2_v1.dim() == 3,
                "W4A8 gfx936 repack expects 3D HIPC N32 weights [E, N, K/2]");
    TORCH_CHECK(w13_v1.scalar_type() == torch::kInt8 && w2_v1.scalar_type() == torch::kInt8,
                "W4A8 gfx936 repack expects int8 packed weights");
    TORCH_CHECK(w13s_v1.scalar_type() == torch::kFloat32 && w2s_v1.scalar_type() == torch::kFloat32,
                "W4A8 gfx936 repack expects float32 per-channel scales");

    w13_v1  = w13_v1.contiguous();
    w13s_v1 = w13s_v1.contiguous();
    w2_v1   = w2_v1.contiguous();
    w2s_v1  = w2s_v1.contiguous();

    const int epr    = static_cast<int>(w13_v1.size(0));
    const int l1_n   = static_cast<int>(w13_v1.size(1));
    const int hidden = static_cast<int>(w13_v1.size(2)) * 2;
    TORCH_CHECK((l1_n % 2) == 0, "L1 N must be even (2 * IH), got ", l1_n);
    const int ih = l1_n / 2;
    TORCH_CHECK((hidden == 5120 && ih == 2304) || (hidden == 1536 && ih == 1536),
                "W4A8 gfx936 repack supports (5120, 2304) and (1536, 1536), got H=",
                hidden, " IH=", ih);
    TORCH_CHECK(w2_v1.sizes() == torch::IntArrayRef({epr, hidden, ih / 2}),
                "L2 weight shape mismatch");
    TORCH_CHECK(w13s_v1.numel() == static_cast<int64_t>(epr) * l1_n &&
                w2s_v1.numel() == static_cast<int64_t>(epr) * hidden,
                "Weight scale element count mismatch");

    auto w13_t  = torch::empty_like(w13_v1);
    auto w13s_t = torch::empty_like(w13s_v1);
    auto w2_t   = torch::empty_like(w2_v1);
    auto w2s_t  = torch::empty_like(w2s_v1);

    const int n_grp_l1 = ih / 384;
    const int k1_stg   = hidden / 64;
    const int n_blk_l2 = hidden / 256;
    const int k2_stg   = ih / 64;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    repack_w13_gfx936_tmaj_kernel<<<dim3(epr, n_grp_l1, k1_stg), 768, 0, stream>>>(
        w13_v1.data_ptr<int8_t>(), w13s_v1.data_ptr<float>(),
        w13_t.data_ptr<int8_t>(),  w13s_t.data_ptr<float>(),
        n_grp_l1, k1_stg, l1_n, 1.0f / 16.0f);
    gfx936_hip_check(hipGetLastError());

    repack_w2_gfx936_256_kernel<<<dim3(epr, n_blk_l2, k2_stg), 512, 0, stream>>>(
        w2_v1.data_ptr<int8_t>(), w2s_v1.data_ptr<float>(),
        w2_t.data_ptr<int8_t>(),  w2s_t.data_ptr<float>(),
        n_blk_l2, k2_stg, hidden, 1.0f / 16.0f);
    gfx936_hip_check(hipGetLastError());

    return {w13_t.unsqueeze(-1).unsqueeze(-1), w13s_t,
            w2_t.unsqueeze(-1).unsqueeze(-1),  w2s_t};
}

static void w4a8_gfx936_prepare_and_preprocess(
    torch::Tensor x_bf16,
    torch::Tensor topk_idx,
    torch::Tensor topk_weights,
    torch::Tensor local_buf,
    int num_ranks,
    int num_experts,
    int t_max,
    int hidden,
    int num_topk,
    int num_tokens)
{
    require_gfx936_arch();
    TORCH_CHECK(num_tokens >= 0 && num_tokens <= t_max,
                "num_tokens=", num_tokens, " out of [0, ", t_max, "]");
    check_local_work(local_buf, num_ranks, num_experts, t_max, num_topk, hidden,
                     gfx936_intermediate_width(hidden, num_topk));
    TORCH_CHECK(x_bf16.is_cuda() && x_bf16.is_contiguous() && x_bf16.scalar_type() == torch::kBFloat16,
                "x_bf16 must be contiguous BF16 on CUDA");
    TORCH_CHECK(topk_idx.is_cuda() && topk_idx.is_contiguous() &&
                (topk_idx.scalar_type() == torch::kInt64 || topk_idx.scalar_type() == torch::kInt32),
                "topk_idx must be contiguous int64/int32 on CUDA");
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.is_contiguous() &&
                (topk_weights.scalar_type() == torch::kFloat32 || topk_weights.scalar_type() == torch::kBFloat16),
                "topk_weights must be contiguous float32/bf16 on CUDA");
    TORCH_CHECK(x_bf16.device() == local_buf.device() && topk_idx.device() == local_buf.device() &&
                topk_weights.device() == local_buf.device(), "preprocess inputs must share local_buf device");
    TORCH_CHECK(x_bf16.dim() == 2 && x_bf16.size(0) >= num_tokens && x_bf16.size(1) == hidden,
                "x_bf16 shape mismatch");
    TORCH_CHECK(topk_idx.dim() == 2 && topk_idx.size(0) >= num_tokens && topk_idx.size(1) == num_topk,
                "topk_idx shape mismatch");
    TORCH_CHECK(topk_weights.dim() == 2 && topk_weights.size(0) >= num_tokens && topk_weights.size(1) == num_topk,
                "topk_weights shape mismatch");

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto* loc = reinterpret_cast<LocalWorkHeader*>(local_buf.data_ptr());
    const uint32_t epr = static_cast<uint32_t>(num_experts / num_ranks);
    const auto u_off = UncachedIpcOffsets::compute(num_ranks, epr, t_max, num_topk, hidden);
    const bool idx_i64 = (topk_idx.scalar_type() == torch::kInt64);
    const bool w_bf16  = (topk_weights.scalar_type() == torch::kBFloat16);

    w4a8_gfx936_prepare_kernel<<<1, 256, 0, stream>>>(loc, num_ranks, num_experts);
    gfx936_hip_check(hipGetLastError());
    if (num_tokens > 0) {
        launch_w4a8_gfx936_preprocess_int8(
            x_bf16.data_ptr(), topk_idx.data_ptr(), topk_weights.data_ptr(),
            loc, u_off, num_tokens, hidden, num_topk, num_experts, idx_i64, w_bf16, stream);
        gfx936_hip_check(hipGetLastError());
    }
}

template <int kH, int kIH, int kTopk, CombineDtype kComb, bool kFastMath>
static void dispatch_gfx936_pipeline(
    uint16_t* out_y,
    const int8_t* w13_tmaj,
    const float*  w13s_tmaj,
    const int8_t* w2_tmaj,
    const float*  w2s_div16,
    LocalWorkHeader* loc,
    const UncachedIpcOffsets& u_off,
    const uint64_t comb_sc_off,
    const int rank,
    const int num_ranks,
    const int epr,
    const int T,
    const int num_cu,
    const int p_pull,
    const int p_hot,
    const float clamp,
    hipStream_t stream)
{
    // K1: Routing, P2P input pull, L1 GEMM + SwiGLU, and requantization
    w4a8_gfx936_k1_pull_l1_tailscav<kH, kIH, kTopk, kFastMath><<<num_cu, 768, 0, stream>>>(
        w13_tmaj, w13s_tmaj, loc, u_off, rank, num_ranks, epr, p_pull, p_hot, T, clamp);
    gfx936_hip_check(hipGetLastError());

    // K2: L2 GEMM and P2P combine scatter
    w4a8_gfx936_k2_l2_scatter<kH, kIH, kTopk, kComb><<<num_cu * 3, 256, 0, stream>>>(
        w2_tmaj, w2s_div16, loc, num_ranks, epr);
    gfx936_hip_check(hipGetLastError());

    // K2b / K2c: P2P combine scale push and cross-rank barrier 1
    if constexpr (kComb != CombineDtype::Bf16) {
        const int k2b_grid = gfx936_env_int("DG_W4A8_GFX936_K2B_GRID", num_cu * 2);
        w4a8_gfx936_k2b_push_sc_and_barrier1<kH, kTopk><<<k2b_grid, 256, 0, stream>>>(
            loc, comb_sc_off, rank, num_ranks, epr);
        gfx936_hip_check(hipGetLastError());
    } else {
        w4a8_gfx936_k2c_barrier1<<<1, 64, 0, stream>>>(loc, rank, num_ranks);
        gfx936_hip_check(hipGetLastError());
    }

    // K3: Combine reduction and epoch retirement
    const int k3_max_grid = gfx936_env_int("DG_W4A8_GFX936_K3_GRID", num_cu * 6);
    const int k3_grid = (T > 0)
        ? std::min(k3_max_grid, std::max(1, (T * (kH / 16) + 255) / 256))
        : 1;
    w4a8_gfx936_k3_combine_and_retire<kH, kTopk, kComb><<<k3_grid, 256, 0, stream>>>(
        loc, u_off, comb_sc_off, out_y, T);
    gfx936_hip_check(hipGetLastError());
}

template <int kH, int kIH, int kTopk>
static void dispatch_gfx936_comb_and_fm(
    CombineDtype comb,
    bool fast_math,
    uint16_t* out_y,
    const int8_t* w13_tmaj,
    const float*  w13s_tmaj,
    const int8_t* w2_tmaj,
    const float*  w2s_div16,
    LocalWorkHeader* loc,
    const UncachedIpcOffsets& u_off,
    const uint64_t comb_sc_off,
    const int rank,
    const int num_ranks,
    const int epr,
    const int T,
    const int num_cu,
    const int p_pull,
    const int p_hot,
    const float clamp,
    hipStream_t stream)
{
    auto go = [&](auto comb_tag) {
        constexpr CombineDtype kComb = decltype(comb_tag)::value;
        if (fast_math) {
            dispatch_gfx936_pipeline<kH, kIH, kTopk, kComb, true>(
                out_y, w13_tmaj, w13s_tmaj, w2_tmaj, w2s_div16,
                loc, u_off, comb_sc_off, rank, num_ranks, epr, T, num_cu, p_pull, p_hot, clamp, stream);
        } else {
            dispatch_gfx936_pipeline<kH, kIH, kTopk, kComb, false>(
                out_y, w13_tmaj, w13s_tmaj, w2_tmaj, w2s_div16,
                loc, u_off, comb_sc_off, rank, num_ranks, epr, T, num_cu, p_pull, p_hot, clamp, stream);
        }
    };
    switch (comb) {
        case CombineDtype::Int8: go(std::integral_constant<CombineDtype, CombineDtype::Int8>{}); break;
        case CombineDtype::Fp8:  go(std::integral_constant<CombineDtype, CombineDtype::Fp8>{});  break;
        case CombineDtype::Bf16: go(std::integral_constant<CombineDtype, CombineDtype::Bf16>{}); break;
    }
}

static void w4a8_gfx936_launch(
    torch::Tensor y,
    torch::Tensor w13_tmaj,
    torch::Tensor w2_tmaj,
    torch::Tensor w13s_tmaj,
    torch::Tensor w2s_div16,
    torch::Tensor local_buf,
    int rank,
    int num_ranks,
    int num_experts,
    int t_max,
    int num_topk,
    float activation_clamp,
    bool fast_math,
    int combine_dtype = 0)
{
    require_gfx936_arch();
    check_gfx936_combine_dtype(combine_dtype);
    TORCH_CHECK(activation_clamp >= 0.0f, "activation_clamp must be >= 0");
    TORCH_CHECK(rank >= 0 && rank < num_ranks, "W4A8 gfx936 invalid rank");
    TORCH_CHECK(y.is_cuda() && y.is_contiguous() && y.dim() == 2 &&
                y.scalar_type() == torch::kBFloat16,
                "y must be contiguous [T, H] BF16 on CUDA");
    const int T = static_cast<int>(y.size(0));
    const int hidden = static_cast<int>(y.size(1));
    TORCH_CHECK(T >= 0 && T <= t_max, "y.size(0)=", T, " exceeds capacity ", t_max);

    TORCH_CHECK(w13_tmaj.is_cuda() && w13_tmaj.is_contiguous() && w13_tmaj.scalar_type() == torch::kInt8 &&
                w2_tmaj.is_cuda() && w2_tmaj.is_contiguous() && w2_tmaj.scalar_type() == torch::kInt8,
                "W4A8 gfx936 requires contiguous int8 Tile-Major weights on CUDA");
    TORCH_CHECK(w13_tmaj.dim() == 5 && w2_tmaj.dim() == 5 &&
                w13_tmaj.size(3) == 1 && w13_tmaj.size(4) == 1 &&
                w2_tmaj.size(3) == 1 && w2_tmaj.size(4) == 1,
                "W4A8 gfx936 requires 5D-tagged weights from transform_weights_for_mega_moe");
    TORCH_CHECK(w13s_tmaj.is_cuda() && w13s_tmaj.is_contiguous() && w13s_tmaj.scalar_type() == torch::kFloat32 &&
                w2s_div16.is_cuda() && w2s_div16.is_contiguous() && w2s_div16.scalar_type() == torch::kFloat32,
                "W4A8 gfx936 requires contiguous float32 scales on CUDA");

    const int ih = static_cast<int>(w13_tmaj.size(1)) / 2;
    check_local_work(local_buf, num_ranks, num_experts, t_max, num_topk, hidden, ih);
    TORCH_CHECK(y.device() == local_buf.device() && w13_tmaj.device() == local_buf.device() &&
                w2_tmaj.device() == local_buf.device() && w13s_tmaj.device() == local_buf.device() &&
                w2s_div16.device() == local_buf.device(), "launch tensors must share local_buf device");
    const int epr = num_experts / num_ranks;
    TORCH_CHECK(w13_tmaj.size(0) == epr && w13_tmaj.size(1) == 2 * ih && w13_tmaj.size(2) == hidden / 2 &&
                w2_tmaj.size(0) == epr && w2_tmaj.size(1) == hidden && w2_tmaj.size(2) == ih / 2,
                "W4A8 gfx936 weight dimensions do not match model shape");
    TORCH_CHECK(w13s_tmaj.numel() == static_cast<int64_t>(epr) * 2 * ih &&
                w2s_div16.numel() == static_cast<int64_t>(epr) * hidden,
                "W4A8 gfx936 weight scale dimensions do not match model shape");

    const auto* props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(props != nullptr && props->multiProcessorCount > 0, "device properties unavailable");
    const int num_cu = static_cast<int>(props->multiProcessorCount);

    const bool is_hy4_flash = (hidden == 1536 && ih == 1536 && num_topk == 16);
    const int def_p = is_hy4_flash ? ((T <= 1024) ? 12 : 16)
                                   : ((T <= 2048) ? 8 : (T >= 8192 ? 6 : 7));
    const int def_p_hot = is_hy4_flash ? 20 : 10;
    const int p_pull = std::max(1, gfx936_env_int("DG_W4A8_GFX936_PULL_CTAS", def_p));
    const int p_hot  = gfx936_env_int("DG_W4A8_GFX936_PULL_HOT_CTAS", def_p_hot);

    const auto u_off = UncachedIpcOffsets::compute(num_ranks, epr, t_max, num_topk, hidden);
    const auto c_off = CombineIpcOffsets::compute(
        t_max, num_topk, hidden, static_cast<CombineDtype>(combine_dtype));
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    auto* out_y = reinterpret_cast<uint16_t*>(y.data_ptr());
    auto* loc   = reinterpret_cast<LocalWorkHeader*>(local_buf.data_ptr());
    const auto comb = static_cast<CombineDtype>(combine_dtype);

    if (hidden == 5120 && ih == 2304 && num_topk == 6) {
        dispatch_gfx936_comb_and_fm<5120, 2304, 6>(
            comb, fast_math, out_y,
            w13_tmaj.data_ptr<int8_t>(), w13s_tmaj.data_ptr<float>(),
            w2_tmaj.data_ptr<int8_t>(),  w2s_div16.data_ptr<float>(),
            loc, u_off, c_off.off_comb_sc, rank, num_ranks, epr, T, num_cu,
            p_pull, p_hot, activation_clamp, stream);
    } else if (hidden == 5120 && ih == 2304 && num_topk == 3) {
        dispatch_gfx936_comb_and_fm<5120, 2304, 3>(
            comb, fast_math, out_y,
            w13_tmaj.data_ptr<int8_t>(), w13s_tmaj.data_ptr<float>(),
            w2_tmaj.data_ptr<int8_t>(),  w2s_div16.data_ptr<float>(),
            loc, u_off, c_off.off_comb_sc, rank, num_ranks, epr, T, num_cu,
            p_pull, p_hot, activation_clamp, stream);
    } else if (hidden == 1536 && ih == 1536 && num_topk == 16) {
        dispatch_gfx936_comb_and_fm<1536, 1536, 16>(
            comb, fast_math, out_y,
            w13_tmaj.data_ptr<int8_t>(), w13s_tmaj.data_ptr<float>(),
            w2_tmaj.data_ptr<int8_t>(),  w2s_div16.data_ptr<float>(),
            loc, u_off, c_off.off_comb_sc, rank, num_ranks, epr, T, num_cu,
            p_pull, p_hot, activation_clamp, stream);
    } else {
        TORCH_CHECK(false, "Unsupported W4A8 gfx936 shape");
    }
}

static pybind11::dict w4a8_gfx936_query_occupancy() {
    require_gfx936_arch();
    pybind11::dict d;
    auto q = [&](const char* name, auto fn, int blk) {
        int occ = 0;
        gfx936_hip_check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, blk, 0));
        d[name] = occ;
    };
    q("v41_k1_fm1",          w4a8_gfx936_k1_pull_l1_tailscav<5120, 2304, 6, true>,             768);
    q("v41_k2_i8",           w4a8_gfx936_k2_l2_scatter<5120, 2304, 6, CombineDtype::Int8>,     256);
    q("v41_k2_fp8",          w4a8_gfx936_k2_l2_scatter<5120, 2304, 6, CombineDtype::Fp8>,      256);
    q("v41_k2_bf16",         w4a8_gfx936_k2_l2_scatter<5120, 2304, 6, CombineDtype::Bf16>,     256);
    q("v41_k3_i8",           w4a8_gfx936_k3_combine_and_retire<5120, 6, CombineDtype::Int8>,   256);
    q("v41_k3_fp8",          w4a8_gfx936_k3_combine_and_retire<5120, 6, CombineDtype::Fp8>,    256);
    q("v41_k3_bf16",         w4a8_gfx936_k3_combine_and_retire<5120, 6, CombineDtype::Bf16>,   256);
    q("hy4_k1_fm1",          w4a8_gfx936_k1_pull_l1_tailscav<1536, 1536, 16, true>,            768);
    q("hy4_k2_i8",           w4a8_gfx936_k2_l2_scatter<1536, 1536, 16, CombineDtype::Int8>,    256);
    q("hy4_k2_fp8",          w4a8_gfx936_k2_l2_scatter<1536, 1536, 16, CombineDtype::Fp8>,     256);
    q("hy4_k2_bf16",         w4a8_gfx936_k2_l2_scatter<1536, 1536, 16, CombineDtype::Bf16>,    256);
    q("hy4_k3_i8",           w4a8_gfx936_k3_combine_and_retire<1536, 16, CombineDtype::Int8>,  256);
    q("hy4_k3_fp8",          w4a8_gfx936_k3_combine_and_retire<1536, 16, CombineDtype::Fp8>,   256);
    q("hy4_k3_bf16",         w4a8_gfx936_k3_combine_and_retire<1536, 16, CombineDtype::Bf16>,  256);
    return d;
}

void register_w4a8_gfx936_bindings(pybind11::module& m) {
    m.def("w4a8_gfx936_layout_sizes", &w4a8_gfx936_layout_sizes,
          pybind11::arg("num_ranks"), pybind11::arg("num_experts"),
          pybind11::arg("t_max"), pybind11::arg("num_topk"),
          pybind11::arg("hidden"), pybind11::arg("ih"),
          pybind11::arg("combine_dtype") = 0);
    m.def("w4a8_gfx936_allocate_cached_ipc_buffer", &w4a8_gfx936_allocate_cached_ipc_buffer);
    m.def("w4a8_gfx936_init_local_work", &w4a8_gfx936_init_local_work);
    m.def("w4a8_gfx936_slice_uncached_slot", &w4a8_gfx936_slice_uncached_slot);
    m.def("w4a8_gfx936_repack_weights", &w4a8_gfx936_repack_weights);
    m.def("w4a8_gfx936_prepare_and_preprocess", &w4a8_gfx936_prepare_and_preprocess);
    m.def("w4a8_gfx936_launch", &w4a8_gfx936_launch,
          pybind11::arg("y"), pybind11::arg("w13_tmaj"), pybind11::arg("w2_tmaj"),
          pybind11::arg("w13s_tmaj"), pybind11::arg("w2s_div16"),
          pybind11::arg("local_buf"), pybind11::arg("rank"), pybind11::arg("num_ranks"),
          pybind11::arg("num_experts"), pybind11::arg("t_max"), pybind11::arg("num_topk"),
          pybind11::arg("activation_clamp"), pybind11::arg("fast_math"),
          pybind11::arg("combine_dtype") = 0);
    m.def("w4a8_gfx936_query_occupancy", &w4a8_gfx936_query_occupancy);
}

}  // namespace deep_gemm::mega::w4a8_gfx936
