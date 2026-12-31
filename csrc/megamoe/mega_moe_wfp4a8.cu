// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// WFP4A8 Prefill host launcher and Python bindings.
// Tile registration and BM64 launches live in inst/inst_wfp4a8_prefill.cu.
// core/wfp4a8_prefill.h resolves the schedule for both Tune and forward.

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx938__)
#error "WFP4A8 MegaMoE requires the gfx938 device target"
#endif

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include <torch/python.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>

#define DG_MEGA_EXTERN_DEVICE_GLOBALS 1
#include "core/wfp4a8_prefill.h"
#include "core/wfp4a8_validation.h"
#include "kernels/wfp4a8/buffer_layout_wfp4a8.cuh"
#include "kernels/wfp4a8/runtime_experiment_flags.cuh"
#include "kernels/wfp4a8/mega_moe_preprocess_fp8.cuh"

namespace deep_gemm::mega::wfp4a8 {

// Keep launch overrides local to one call. A process can change them after
// buffer creation, in which case the layout must be checked again.
static std::optional<int> env_int(const char* name) {
    const char* value = std::getenv(name);
    if (!value || !*value) return std::nullopt;
    return std::atoi(value);
}

static PrefillOptions prefill_options() {
    // The live CPU watchdog samples IPC state directly.
    const char* sampler = std::getenv("DG_HANG_WATCHDOG_S");
    const bool watchdog = sampler && std::atof(sampler) > 0.0;
    PrefillOptions options{};
    options.scheduler       = DG_W4A8_SCHED_OPT != 0;
    options.cached_control  = !watchdog && env_int("W4A8_LOCAL_CONTROL_CACHED").value_or(1) != 0;
    options.ngroup          = env_int("W4A8_L1_NGROUP");
    options.grid            = env_int("W4A8_GRID");
    options.dispatch_shards = env_int("W4A8_NDISP");
    options.eight_waves     = env_int("W4A8_WFP4A8_W8");
    options.prepull_experts = env_int("W4A8_L1_PREPULL_EXPERTS");
    options.pull_ctas       = env_int("W4A8_L1_PULL_SMS");
    return options;
}

static int require_wfp4a8_gfx938() {
    const auto* props = at::cuda::getCurrentDeviceProperties();
    const std::string_view arch = props ? props->gcnArchName : "";
    TORCH_CHECK(arch.substr(0, arch.find(':')) == "gfx938",
                "WFP4A8 MegaMoE requires gfx938, got ", arch);
    return props->multiProcessorCount;
}

// Each wave dispatches whole tokens and indexes up to two experts per lane.
static PrefillTopology check_topology(int ranks, int experts, int topk) {
    TORCH_CHECK(ranks > 0 && ranks <= kPrefillMaxRanks && (ranks & (ranks - 1)) == 0,
                "WFP4A8 Prefill requires EP 1, 2, 4 or 8, got ", ranks);
    TORCH_CHECK(experts > 0 && experts % ranks == 0, "Invalid WFP4A8 expert partition");
    const int epr = experts / ranks;
    TORCH_CHECK(epr > 0 && epr <= kPrefillMaxEPR,
                "WFP4A8 Prefill requires 1..128 experts per rank, got ", epr);
    TORCH_CHECK(topk > 0 && topk <= kPrefillMaxTopK && topk <= epr,
                "WFP4A8 Prefill requires TopK in 1..", kPrefillMaxTopK,
                " and <= experts per rank, got ", topk, " and ", epr);
    return {ranks, epr};
}

static void check_dimensions(int hidden, int ih) {
    TORCH_CHECK(hidden > 0 && hidden % 512 == 0 && hidden <= INT32_MAX / 2,
                "WFP4A8 Prefill requires positive H divisible by 512 with a 32-bit BF16 stride, got ", hidden);
    TORCH_CHECK(ih > 0 && ih % 256 == 0 && ih <= kPrefillMaxIH,
                "WFP4A8 Prefill requires IH divisible by 256 in 256..", kPrefillMaxIH, ", got ", ih);
}

// Dimensions and topology have been validated. Guard index arithmetic before
// the layout helpers narrow strides, pool offsets and L2 ticket counters.
static void check_capacity(int capacity, PrefillTopology ep, int topk, int hidden, int ih) {
    const auto [ranks, epr] = ep;
    TORCH_CHECK(capacity >= 0, "WFP4A8 Prefill requires nonnegative capacity, got ", capacity);
    const uint64_t rows = uint64_t(ranks) * capacity;
    TORCH_CHECK(rows * std::max(ranks, topk) <= UINT32_MAX && uint64_t(capacity) * hidden <= INT32_MAX,
                "WFP4A8 capacity exceeds device index range: ", capacity);
    const auto padded = rows * topk + uint64_t(epr) * (kMaxCandidateBlockM - 1);
    const auto pool_bound = padded + kLCMCandidateBlockM - 1;
    // Each 64-row block consumes one ticket per output panel. Reserve
    // room for a final unsuccessful claim by every resident or late CTA.
    TORCH_CHECK(pool_bound / 64 * (hidden / 512) <= UINT32_MAX - kPrefillMaxShards,
                "WFP4A8 L2 ticket range exceeded for capacity ", capacity, " and H ", hidden);
    TORCH_CHECK(pool_bound <= UINT32_MAX &&
                pool_bound <= INT64_MAX / (3ull * hidden + 6ull * ih + 64),
                "WFP4A8 receive pool exceeds device index range");
}

static PrefillConfig prefill_config(int ranks, int experts, int capacity, int topk, int hidden, int ih) {
    const auto ep = check_topology(ranks, experts, topk);
    check_dimensions(hidden, ih);
    check_capacity(capacity, ep, topk, hidden, ih);
    return select_prefill(ep, capacity, topk, hidden, ih,
                          require_wfp4a8_gfx938(), prefill_options());
}

// The IPC header and the local scratch must match the exact layout used by
// slice_sym_buffers. A larger buffer can also belong to a different layout.
static void wfp4a8_check_buffers(const torch::Tensor& ipc, const torch::Tensor& local,
                                 uint64_t ipc_bytes, uint64_t local_bytes) {
    TORCH_CHECK(ipc.is_cuda() && ipc.device() == local.device() &&
                ipc.is_contiguous() && local.is_contiguous(),
                "WFP4A8 requires contiguous IPC and local buffers on the same GPU");
    TORCH_CHECK(static_cast<uint64_t>(ipc.numel()) * ipc.element_size() == ipc_bytes &&
                static_cast<uint64_t>(local.numel()) * local.element_size() == local_bytes,
                "WFP4A8 buffer layout mismatch: expected ", ipc_bytes, " IPC bytes and ",
                local_bytes, " local bytes. Recreate the SymmBuffer for this model and build.");
}

static int check_prefill_weights(const torch::Tensor& l1, const torch::Tensor& l2,
                                 const torch::Tensor& l1_sf, const torch::Tensor& l2_sf,
                                 int epr, int hidden, bool two_planes) {
    // Plane 0 always contains the complete Packed8 weight. Validate both
    // projections against the same logical dimensions, with or without a cache.
    const auto parse = [two_planes](const torch::Tensor& w, const char* tag) {
        if (two_planes) {
            TORCH_CHECK(w.dim() == 6 && w.size(0) == 2 && w.is_contiguous() &&
                        (reinterpret_cast<uintptr_t>(w.data_ptr()) & 15u) == 0,
                        "WFP4A8 Prefill requires both weights to have two contiguous, aligned planes");
            return wfp4a8_common::parse_bf8_packed8_weight(w[0], tag);
        }
        return wfp4a8_common::parse_bf8_packed8_weight(w, tag);
    };
    const auto w1 = parse(l1, "L1");
    const auto w2 = parse(l2, "L2");
    TORCH_CHECK(w1.experts == epr && w2.experts == epr &&
                w1.k == hidden && w2.n == hidden && w2.k <= INT32_MAX && w1.n == 2 * w2.k,
                "WFP4A8 Packed8 weight dimensions do not match this problem");
    const int ih = static_cast<int>(w2.k);

    // Packed8 scales follow the same per-channel layout as Decode.
    TORCH_CHECK(l1_sf.scalar_type() == torch::kFloat32 && l2_sf.scalar_type() == torch::kFloat32,
                "WFP4A8 Prefill weight scales must be FP32");
    TORCH_CHECK(l1_sf.dim() == 2 && l1_sf.size(0) == epr && l1_sf.size(1) == w1.n,
                "WFP4A8 Prefill L1 requires one FP32 scale per channel, shape [", epr, ", ", w1.n, "]");
    TORCH_CHECK(l2_sf.dim() == 2 && l2_sf.size(0) == epr && l2_sf.size(1) == hidden,
                "WFP4A8 Prefill L2 requires one FP32 scale per channel, shape [", epr, ", ", hidden, "]");
    TORCH_CHECK(l1_sf.is_contiguous() && l2_sf.is_contiguous(),
                "WFP4A8 Prefill weight scales must be contiguous");
    return ih;
}

// Generic instances use the all-zero problem key and read the shape at launch.
static KernelHandle resolve_generic_handle(int ngroup, CombineType combine) {
    const auto desc = PrefillW4TileBase::make_descriptor(ngroup, combine);
    const auto handle = KernelRegistry::instance().resolve_by_hash(
        hash_kernel_descriptor(desc), Wfp4a8PrefillContract::kBLayout, 0, 0, 0, 0, 0);
    TORCH_CHECK(handle != kInvalidKernelHandle, "Missing WFP4A8 Prefill generic instance: ngroup=",
                ngroup, ", combine=", combine_name(combine));
    return handle;
}

// Only native fallback chooses a tile. A Tune handle always keeps its identity.
static KernelHandle resolve_specialized_handle(const PrefillModel& model, const PrefillLoad& load,
                                               bool two_planes) {
    const auto variant = model.default_variant(load);
    const auto resolve = [&](bool cache) {
        return KernelRegistry::instance().resolve_by_hash(
            default_prefill_hash(variant, load.combine, cache), Wfp4a8PrefillContract::kBLayout,
            model.topk, model.hidden, model.ih, model.epr, model.ranks);
    };
    // Only the native heuristic has a threshold. An explicit tactic can
    // benchmark either reader at any T. A pruned build may lack the reader.
    if (two_planes && load.combine != CombineType::Bf16 && load.tokens >= 2048) {
        const auto cached = resolve(true);
        if (cached != kInvalidKernelHandle) return cached;
    }
    const auto handle = resolve(false);
    TORCH_CHECK(handle != kInvalidKernelHandle, "Missing WFP4A8 Prefill specialized instance: variant=",
                variant_name(variant), ", combine=", combine_name(load.combine));
    return handle;
}

static void check_tactic(KernelHandle handle, const PrefillOptions& options, CombineType combine) {
    TORCH_CHECK(!options.has_launch_override(),
                "WFP4A8 Prefill tactics conflict with manual grid, dispatch or pull settings");
    const auto* meta = KernelRegistry::instance().get_meta(handle);
    TORCH_CHECK(meta && meta->buffer_layout == Wfp4a8PrefillContract::kBLayout &&
                meta->weight_layout == Wfp4a8PrefillContract::kWLayout &&
                meta->desc.schedule == ExecSchedule::WFP4A8_PREFILL && meta->nr != 0 &&
                descriptor_combine(meta->desc) == combine,
                "Invalid WFP4A8 Prefill kernel handle or return format");
    // The selected wrapper checks the full problem and the input order.
}

static void wfp4a8_mega_moe_launch(
    const torch::Tensor& y,
    const torch::Tensor& l1_weights,
    const torch::Tensor& l2_weights,
    const torch::Tensor& l1_weights_sf,
    const torch::Tensor& l2_weights_sf,
    const torch::Tensor& sym_buffer,
    const torch::Tensor& local_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs,
    const std::vector<int64_t>& signal_ptrs,
    int rank_idx,
    int num_max_tokens_per_rank,
    int num_experts,
    int num_topk,
    float activation_clamp,
    bool fast_math,
    const std::string& layout,
    KernelHandle kernel_handle,
    const LaunchConfig& launch_config,
    const std::optional<std::string>& combine_dtype,
    std::optional<bool> specialized) {
    const int num_cus = require_wfp4a8_gfx938();
    TORCH_CHECK(num_cus > 0, "WFP4A8: invalid device CU count");
    const auto device = y.device();
    TORCH_CHECK(y.is_cuda() && device.index() == c10::cuda::current_device() &&
                l1_weights.device() == device && l2_weights.device() == device &&
                l1_weights_sf.device() == device && l2_weights_sf.device() == device &&
                sym_buffer.device() == device && local_buffer.device() == device,
                "WFP4A8 output, weights, scales and buffers must be on the current GPU");
    TORCH_CHECK(y.dim() == 2 && y.size(1) > 0 && y.size(1) <= INT32_MAX &&
                y.scalar_type() == torch::kBFloat16 && y.is_contiguous() &&
                (!y.size(0) || (reinterpret_cast<uintptr_t>(y.data_ptr()) & 7u) == 0),
                "WFP4A8 requires a contiguous, 8-byte aligned BF16 output [T, H]");
    TORCH_CHECK(activation_clamp >= 0.0f, "activation_clamp must be >= 0");
    TORCH_CHECK(y.size(0) <= num_max_tokens_per_rank,
                "num_tokens=", y.size(0), " exceeds num_max_tokens_per_rank=", num_max_tokens_per_rank);

    const int num_tokens = static_cast<int>(y.size(0));
    const int hidden = static_cast<int>(y.size(1));
    const int num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    TORCH_CHECK(rank_idx >= 0 && rank_idx < num_ranks, "WFP4A8: invalid rank index");
    const auto ep = check_topology(num_ranks, num_experts, num_topk);
    const int epr = ep.epr;

    const bool two_planes = l1_weights.dim() == 6 || l2_weights.dim() == 6;
    const int ih = check_prefill_weights(l1_weights, l2_weights, l1_weights_sf, l2_weights_sf,
                                         epr, hidden, two_planes);
    check_dimensions(hidden, ih);
    check_capacity(num_max_tokens_per_rank, ep, num_topk, hidden, ih);
    wfp4a8_check_buffers(
        sym_buffer, local_buffer,
        get_total_ipc_buffer_bytes(num_ranks, num_experts, num_max_tokens_per_rank, num_topk, hidden, ih),
        get_local_buffer_total_bytes(num_ranks, num_experts, num_max_tokens_per_rank, num_topk, hidden, ih));

    const auto options = prefill_options();
    const auto config = select_prefill(ep, num_max_tokens_per_rank,
                                       num_topk, hidden, ih, num_cus, options,
                                       KernelRegistry::instance(), specialized);
    TORCH_CHECK(layout.empty() || layout == kPrefillInputLayout,
                "WFP4A8 launch configuration changed after buffer allocation");

    MegaMoeTensorArgs args{};
    args.y                       = reinterpret_cast<hip_bfloat16*>(y.data_ptr());
    args.l1_weights              = l1_weights.data_ptr();
    args.l2_weights              = l2_weights.data_ptr();
    args.l1_weights_scale        = l1_weights_sf.data_ptr<float>();
    args.l2_weights_scale        = l2_weights_sf.data_ptr<float>();
    args.sym_buffer              = static_cast<uint8_t*>(sym_buffer.data_ptr());
    args.local_buffer            = static_cast<uint8_t*>(local_buffer.data_ptr());
    args.signal_buffers          = reinterpret_cast<int**>(get_peer_signal_ptrs(args.sym_buffer, num_ranks));
    args.rank_idx                = rank_idx;
    args.num_experts_per_rank    = epr;
    args.num_ranks               = num_ranks;
    args.num_tokens              = num_tokens;
    args.num_max_tokens_per_rank = num_max_tokens_per_rank;
    args.num_topk                = num_topk;
    args.hidden                  = hidden;
    args.intermediate_hidden     = ih;
    args.prefill_input           = layout.empty() ? PrefillInputKind::ManualLinear : PrefillInputKind::K8;
    args.activation_clamp        = activation_clamp;
    args.fast_math               = fast_math;
    (void)signal_ptrs;  // Peer signal pointers live in the IPC header.

    const auto stream = at::cuda::getCurrentCUDAStream().stream();
    const bool can_quantize = !layout.empty() && fast_math;
    // Manual inputs and precise math use the generic implementation even
    // when the buffer was allocated for a specialization.
    const auto path = can_quantize ? config.path : PrefillPath::Generic;
    const auto default_combine = path == PrefillPath::Specialized ? CombineType::Fp8 : CombineType::Bf16;
    const auto combine = combine_dtype ? parse_combine_type(*combine_dtype) : default_combine;
    TORCH_CHECK(can_quantize || combine == CombineType::Bf16,
                "Quantized WFP4A8 return requires preprocessed inputs and fast math");
    if (kernel_handle == kInvalidKernelHandle) {
        TORCH_CHECK(empty_prefill_launch(launch_config),
                    "WFP4A8 Prefill launch overrides require an explicit kernel");
        const PrefillLoad load{num_tokens, num_max_tokens_per_rank, num_cus, combine};
        kernel_handle = path == PrefillPath::Specialized
            ? resolve_specialized_handle(*config.model, load, two_planes)
            : resolve_generic_handle(options.checked_ngroup(ih), combine);
    } else {
        TORCH_CHECK(path == PrefillPath::Specialized,
                    "WFP4A8 Prefill tactics require a matching specialization and preprocessed fast math");
        check_tactic(kernel_handle, options, combine);
    }

    PrefillLaunch call{options, two_planes};
    args.prefill = &call;

    KernelRegistry::instance().launch(kernel_handle, args, launch_config, num_cus, stream);
    const hipError_t err = hipGetLastError();
    TORCH_CHECK(err == hipSuccess, "WFP4A8 fused launch failed: ", hipGetErrorString(err));
}

// Keep the IPC header and the eleven Python slice positions compatible.
static std::tuple<int64_t, int64_t, pybind11::object>
get_symm_buffer_size_for_wfp4a8_mega_moe(
    int num_ranks, int num_experts,
    int num_max_tokens_per_rank, int num_topk,
    int hidden, int intermediate_hidden) {
    const auto ep = check_topology(num_ranks, num_experts, num_topk);
    check_dimensions(hidden, intermediate_hidden);
    check_capacity(num_max_tokens_per_rank, ep, num_topk, hidden, intermediate_hidden);
    // Validate the per-CTA scratch bound at buffer allocation too.
    const auto* props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(props && props->multiProcessorCount > 0, "WFP4A8: invalid device CU count");
    prefill_options().checked_grid(generic_prefill_plan(props->multiProcessorCount).grid);

    const auto ipc_bytes = get_total_ipc_buffer_bytes(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden);
    const auto local_bytes = get_local_buffer_total_bytes(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden);

    auto slice_fn = pybind11::cpp_function([=](const torch::Tensor& ipc_buffer,
                                               const torch::Tensor& local_buffer) {
        wfp4a8_check_buffers(ipc_buffer, local_buffer, ipc_bytes, local_bytes);
        auto* ipc_base = static_cast<uint8_t*>(ipc_buffer.data_ptr());
        auto* local_base = static_cast<uint8_t*>(local_buffer.data_ptr());
        uint8_t* workspace_base = get_workspace_base(ipc_base, num_ranks);
        auto slices = slice_sym_buffers(workspace_base, local_base, num_ranks, num_experts,
                                        num_max_tokens_per_rank, num_topk,
                                        hidden, intermediate_hidden);

        auto device = ipc_buffer.device();
        auto i8_opts = torch::TensorOptions().dtype(torch::kInt8).device(device);
        auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
        auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).device(device);
        auto bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device);

        auto x = torch::from_blob(slices.input_token_buffer.base,
                                  {num_max_tokens_per_rank, hidden}, i8_opts);
        auto x_sf = torch::from_blob(slices.input_sf_buffer.base,
                                     {num_max_tokens_per_rank}, f32_opts);
        auto topk_idx = torch::from_blob(slices.input_topk_idx_buffer.base,
                                         {num_max_tokens_per_rank, num_topk}, i64_opts);
        auto topk_weights = torch::from_blob(slices.input_topk_weights_buffer.base,
                                             {num_max_tokens_per_rank, num_topk}, f32_opts);

        const int64_t pool = get_num_max_pool_tokens(
            num_ranks, num_max_tokens_per_rank, num_topk, num_experts / num_ranks);
        auto l1_acts = torch::from_blob(slices.l1_token_buffer.base, {pool, hidden}, i8_opts);
        auto l1_acts_sf = torch::from_blob(slices.l1_sf_buffer.base, {pool}, f32_opts);
        auto l2_acts = torch::from_blob(slices.l2_token_buffer.base, {pool, intermediate_hidden}, i8_opts);
        // Keep the W8A8 allocation stride even when scales use groups of 256 or 768.
        auto l2_acts_sf = torch::from_blob(slices.l2_sf_buffer.base, {pool, intermediate_hidden / 128}, f32_opts);
        auto l1_topk_weights = torch::from_blob(slices.l1_topk_weights_buffer.base, {pool}, f32_opts);
        auto l1_output = torch::from_blob(slices.l1_output_buffer.base, {pool, 2 * intermediate_hidden}, bf16_opts);
        auto l2_output = torch::from_blob(slices.l2_output_buffer.base, {pool, hidden}, bf16_opts);

        // SymmBuffer unpacks the first eight slices in the same order as W8A8.
        return pybind11::make_tuple(x, x_sf, topk_idx, topk_weights,
                                    l1_acts, l1_acts_sf, l2_acts, l2_acts_sf,
                                    l1_topk_weights, l1_output, l2_output);
    });

    return {static_cast<int64_t>(ipc_bytes), static_cast<int64_t>(local_bytes), slice_fn};
}

static void mega_moe_preprocess_fp8_launch(
    torch::Tensor x_bf16,
    torch::Tensor topk_idx,
    torch::Tensor topk_weights,
    torch::Tensor out_fp8,
    torch::Tensor out_scale,
    torch::Tensor out_topk_idx,
    torch::Tensor out_topk_weights,
    int64_t rows, const std::string& layout) {
    require_wfp4a8_gfx938();
    wfp4a8_common::validate_preprocess_tensors(
        x_bf16, topk_idx, topk_weights, out_fp8, out_scale,
        out_topk_idx, out_topk_weights, rows, /*require_hidden_mult8=*/true);
    TORCH_CHECK(layout == kPrefillInputLayout, "WFP4A8 Prefill preprocess requires K8 input layout");
    TORCH_CHECK(x_bf16.size(1) > 0 && x_bf16.size(1) <= INT32_MAX / 2 && rows <= INT32_MAX,
                "Invalid WFP4A8 preprocess dimensions");
    const int hidden = static_cast<int>(x_bf16.size(1));
    const int topk = static_cast<int>(topk_idx.size(1));
    const int n_rows = static_cast<int>(rows);
    const bool topk_idx_i64 = (topk_idx.scalar_type() == torch::kInt64);
    const bool topk_weights_bf16 = (topk_weights.scalar_type() == torch::kBFloat16);

    TORCH_CHECK(hidden % 512 == 0, "Invalid WFP4A8 K8 input shape");
    const auto device = x_bf16.device();
    TORCH_CHECK(x_bf16.is_cuda() && device.index() == c10::cuda::current_device() &&
                topk_idx.device() == device && topk_weights.device() == device &&
                x_bf16.is_contiguous() && topk_idx.is_contiguous() && topk_weights.is_contiguous() &&
                (!rows || (reinterpret_cast<uintptr_t>(x_bf16.data_ptr()) & 7u) == 0) &&
                (topk_idx_i64 || topk_idx.scalar_type() == torch::kInt32) &&
                (topk_weights_bf16 || topk_weights.scalar_type() == torch::kFloat32),
                "WFP4A8 prefill requires contiguous BF16 inputs and compatible TopK tensors on the current GPU");
    TORCH_CHECK(out_fp8.device() == device && out_scale.device() == device &&
                out_topk_idx.device() == device && out_topk_weights.device() == device &&
                out_fp8.is_contiguous() && out_scale.is_contiguous() &&
                out_topk_idx.is_contiguous() && out_topk_weights.is_contiguous() &&
                (!rows || (reinterpret_cast<uintptr_t>(out_fp8.data_ptr()) & 7u) == 0) &&
                out_fp8.element_size() == 1 && out_scale.scalar_type() == torch::kFloat32 &&
                out_topk_idx.scalar_type() == torch::kInt64 && out_topk_weights.scalar_type() == torch::kFloat32,
                "WFP4A8 prefill requires contiguous buffer slices on the input GPU");
    launch_mega_moe_preprocess_fp8(
        x_bf16.data_ptr(),
        topk_idx.data_ptr(),
        topk_weights.data_ptr(),
        out_fp8.data_ptr(),
        out_scale.data_ptr<float>(),
        out_topk_idx.data_ptr<int64_t>(),
        out_topk_weights.data_ptr<float>(),
        n_rows, hidden, topk,
        topk_idx_i64, topk_weights_bf16);
    const hipError_t err = hipGetLastError();
    TORCH_CHECK(err == hipSuccess, "WFP4A8 preprocess launch failed: ", hipGetErrorString(err));
}

void register_wfp4a8_bindings(pybind11::module& m) {
    m.def("wfp4a8_prefill_config", [](int ranks, int experts, int capacity, int topk, int h, int ih) {
        const auto cfg = prefill_config(ranks, experts, capacity, topk, h, ih);
        const auto bucket = prefill_table_bucket(cfg, capacity, require_wfp4a8_gfx938());
        return std::make_tuple(kPrefillInputLayout, cfg.path == PrefillPath::Specialized, bucket);
    });
    // Inspect uses the same fallback selection as a forward with no table hit.
    m.def("wfp4a8_prefill_default_handle", [](int ranks, int experts, int capacity, int topk, int h, int ih,
                                             int tokens, const std::optional<std::string>& dtype, bool two_planes) {
        TORCH_CHECK(tokens >= 0 && tokens <= capacity, "Invalid WFP4A8 Prefill tokens");
        const auto cfg = prefill_config(ranks, experts, capacity, topk, h, ih);
        if (!cfg.model) return kInvalidKernelHandle;
        const auto combine = dtype ? parse_combine_type(*dtype) : CombineType::Fp8;
        return resolve_specialized_handle(*cfg.model, {tokens, capacity, require_wfp4a8_gfx938(), combine}, two_planes);
    }, pybind11::arg("ranks"), pybind11::arg("experts"), pybind11::arg("capacity"), pybind11::arg("topk"),
       pybind11::arg("hidden"), pybind11::arg("ih"), pybind11::arg("tokens"), pybind11::arg("dtype"),
       pybind11::arg("two_planes") = false);
    m.attr("WFP4A8_SCHEDULER_VERSION") = 2;
    m.def("get_symm_buffer_size_for_wfp4a8_mega_moe",
          &get_symm_buffer_size_for_wfp4a8_mega_moe,
          pybind11::arg("num_ranks"), pybind11::arg("num_experts"),
          pybind11::arg("num_max_tokens_per_rank"), pybind11::arg("num_topk"),
          pybind11::arg("hidden"), pybind11::arg("intermediate_hidden"));

    m.def("mega_moe_preprocess_fp8", &mega_moe_preprocess_fp8_launch,
          pybind11::arg("x_bf16"),
          pybind11::arg("topk_idx"), pybind11::arg("topk_weights"),
          pybind11::arg("out_fp8"), pybind11::arg("out_scale"),
          pybind11::arg("out_topk_idx"), pybind11::arg("out_topk_weights"),
          pybind11::arg("rows"), pybind11::arg("input_layout"));

    m.def("wfp4a8_mega_moe", &wfp4a8_mega_moe_launch,
          pybind11::arg("y"),
          pybind11::arg("l1_weights"), pybind11::arg("l2_weights"),
          pybind11::arg("l1_weights_sf"), pybind11::arg("l2_weights_sf"),
          pybind11::arg("sym_buffer"),
          pybind11::arg("local_buffer"),
          pybind11::arg("sym_buffer_ptrs"), pybind11::arg("signal_ptrs"),
          pybind11::arg("rank_idx"), pybind11::arg("num_max_tokens_per_rank"),
          pybind11::arg("num_experts"), pybind11::arg("num_topk"),
          pybind11::arg("activation_clamp") = 10.0f, pybind11::arg("fast_math") = true,
          pybind11::arg("input_layout") = "",
          pybind11::arg("kernel_handle") = kInvalidKernelHandle,
          pybind11::arg("launch_config") = LaunchConfig{},
          pybind11::arg("combine_dtype") = pybind11::none(),
          pybind11::arg("specialized") = pybind11::none(),
          pybind11::call_guard<pybind11::gil_scoped_release>());
}

}  // namespace deep_gemm::mega::wfp4a8
