// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// WFP4A8 Prefill host launcher and Python bindings.
// Tile registration and BM64 launches live in inst/inst_wfp4a8_prefill.cu.
// core/wfp4a8_prefill.h resolves the schedule for both Tune and forward.

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx938__)
#error "WFP4A8 MegaMoE requires the gfx938 device target"
#endif

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string_view>
#include <tuple>
#include <utility>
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

// Input order is fixed at buffer creation. A zero bucket leaves the input
// linear and disables registered FP8-return tactics.
static int prefill_bucket(int ranks, int experts, int capacity, int topk, int hidden, int ih,
                          int cus, const PrefillOptions& options) {
    const bool v41 = hidden == 5120 && ih == 2304 && (topk == 6 || topk == 3) && experts == 384;
    const bool v42 = hidden == 6144 && ih == 2048 && topk == 8 && experts == 256;
    if (!options.scheduler || (DG_W4A8_RUNTIME_OPT & 6) || ranks != 8 || !(v41 || v42) ||
        !options.cached_control || options.has_launch_override() || options.l1_ngroup(ih, capacity) != 1) {
        return 0;
    }
    return prefill_input_bucket(topk, capacity, cus);
}

static int wfp4a8_prefill_bucket(int ranks, int experts, int capacity, int topk, int hidden, int ih) {
    const auto* props = at::cuda::getCurrentDeviceProperties();
    if (!props) return 0;
    return prefill_bucket(ranks, experts, capacity, topk, hidden, ih,
                          props->multiProcessorCount, prefill_options());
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
                                 int epr, int topk, int hidden, bool packed8) {
    int ih;
    if (packed8) {
        const auto w1 = wfp4a8_common::parse_bf8_packed8_weight(l1, "L1");
        const auto w2 = wfp4a8_common::parse_bf8_packed8_weight(l2, "L2");
        TORCH_CHECK(w1.experts == epr && w2.experts == epr &&
                    w1.k == hidden && w2.n == hidden && w1.n == 2 * w2.k,
                    "WFP4A8 Packed8 weight dimensions do not match this problem");
        ih = static_cast<int>(w2.k);
    } else {
        // HIPC accepts flattened and tiled storage without a Packed8 marker.
        for (const auto* w : {&l1, &l2}) {
            TORCH_CHECK(w->scalar_type() == torch::kInt8 || w->scalar_type() == torch::kUInt8,
                        "WFP4A8 HIPC weights must be INT8/UINT8 packed FP4");
            TORCH_CHECK((w->dim() == 3 || w->dim() == 6) && w->size(0) == epr && w->is_contiguous(),
                        "WFP4A8 requires contiguous HIPC or BF8 Packed8 weights");
        }
        ih = static_cast<int>(l2.numel() * 2 / (epr * hidden));
        TORCH_CHECK((l1.dim() != 3 || l1.size(2) * 2 == hidden) &&
                    (l2.dim() != 3 || l2.size(1) == hidden) &&
                    l2.numel() * 2 == static_cast<int64_t>(epr) * hidden * ih &&
                    l1.numel() == 2 * l2.numel(), "WFP4A8 HIPC weight shape mismatch");
    }

    const bool v41 = hidden == 5120 && ih == 2304 && (topk == 6 || topk == 3);
    const bool v42 = hidden == 6144 && ih == 2048 && topk == 8;
    TORCH_CHECK(v41 || v42, "WFP4A8 supports (topk=6/3, H=5120, IH=2304) and "
                "(topk=8, H=6144, IH=2048), got topk=", topk,
                " hidden=", hidden, " intermediate_hidden=", ih);
    TORCH_CHECK(l1_sf.scalar_type() == torch::kFloat32 && l2_sf.scalar_type() == torch::kFloat32 &&
                l1_sf.numel() == epr * 2 * ih && l2_sf.numel() == epr * hidden,
                "WFP4A8 requires one FP32 scale per expert and output channel");
    return ih;
}

// These legacy switches are still accepted, but only the production BM64
// configuration is compiled. The quantization group varies by shape and T.
static int check_prefill_options(const PrefillOptions& options, int ih, int tokens) {
    const int bm = env_int("W4A8_BM").value_or(64);
    const auto* layout = std::getenv("W4A8_L1_LAYOUT");
    const int tail = env_int("W4A8_L2_PREEMPT_TAIL").value_or(48);
    TORCH_CHECK(bm == 64, "WFP4A8 currently supports BM=64 only, got W4A8_BM=", bm);
    TORCH_CHECK(!layout || !*layout || std::string_view(layout) == "tile256",
                "WFP4A8 BM=64 requires W4A8_L1_LAYOUT=tile256, got ", layout);
    TORCH_CHECK(tail == 48, "WFP4A8 requires W4A8_L2_PREEMPT_TAIL=48, got ", tail);
    TORCH_CHECK(env_int("W4A8_SPIN_TRAP").value_or(0) == 0,
                "This WFP4A8 build disables spin trap; set W4A8_SPIN_TRAP=0");

    const int ngroup = options.l1_ngroup(ih, tokens);
    const int tiles = (2 * ih) / 512;
    TORCH_CHECK(ngroup >= 1 && ngroup <= 4, "W4A8_L1_NGROUP must be 1, 2, 3 or 4, got ", ngroup);
    TORCH_CHECK(tiles % ngroup == 0, "W4A8_L1_NGROUP=", ngroup,
                " needs 2*IH/512 divisible, got ", tiles, " L1 N tiles for IH=", ih);
    return ngroup;
}

static uint64_t default_prefill_hash(int bucket) {
    switch (bucket) {
        case 512:  return Wfp4a8PrefillTileSpec<512>::kSpecHash;
        case 1024: return Wfp4a8PrefillTileSpec<1024>::kSpecHash;
        case 8192: return Wfp4a8PrefillTileSpec<8192>::kSpecHash;
        default:   TORCH_CHECK(false, "Invalid WFP4A8 Prefill bucket: ", bucket);
    }
}

static KernelHandle resolve_prefill_handle(KernelHandle handle, const MegaMoeTensorArgs& args,
                                            int topk, int hidden, int ih) {
    const auto& registry = KernelRegistry::instance();
    constexpr auto layout = Wfp4a8PrefillContract::kBLayout;
    if (handle == kInvalidKernelHandle) {
        handle = registry.resolve_by_hash(default_prefill_hash(args.input_bucket), layout,
                                          topk, hidden, ih, args.num_experts_per_rank, args.num_ranks);
    }

    const auto* meta = registry.get_meta(handle);
    TORCH_CHECK(meta && meta->buffer_layout == layout &&
                meta->weight_layout == Wfp4a8PrefillContract::kWLayout &&
                meta->topk == topk && meta->hidden == hidden && meta->ih == ih &&
                meta->nr == args.num_ranks && meta->epr == args.num_experts_per_rank &&
                meta->desc.input_bucket() == args.input_bucket,
                "WFP4A8 Prefill kernel handle does not match the problem or input bucket");
    return handle;
}

// W4A8_HOST_LOG=1 logs every launch, 2 logs the first valid launch per process.
// The binding releases the GIL, so two threads can race to claim that first log.
static bool log_prefill_launch(const MegaMoeTensorArgs& args, const Bm64Plan& plan,
                               int num_cus, int topk, int ngroup, bool packed8, KernelHandle handle) {
    const char* env = std::getenv("W4A8_HOST_LOG");
    const int mode = env ? std::atoi(env) : 2;
    static std::atomic<bool> logged{false};
    if (mode != 1) {
        if (mode != 2 || logged.load(std::memory_order_relaxed)) return false;
        if (logged.exchange(true, std::memory_order_relaxed)) return false;
    }

    const int experts = args.num_experts_per_rank * args.num_ranks;
    const float expected = static_cast<float>(args.num_tokens) * args.num_ranks * topk / experts;
    printf("[HOST] WFP4A8 launch BM=64 BN=512 grid=%d cus=%d ctas/cu=%d ndisp=%d "
           "epi=%d warps=%d/%d pin=%d pipe=2/2 smem=%zu rank=%d tokens=%d "
           "expected_tok/e=%.2f l2_tail=48 spin_trap=0 l1_ngroup=%d prepull=%d/%d "
           "weight_layout=%s return_format=%s input_bucket=%d kernel_handle=%d\n",
           plan.grid, num_cus, (plan.grid + num_cus - 1) / num_cus, plan.dispatch_shards,
           std::max(0, plan.grid - plan.dispatch_shards), plan.waves, plan.waves, plan.waves,
           prefill_smem_bytes(experts), args.rank_idx, args.num_tokens, expected, ngroup,
           plan.prepull_experts, plan.pull_ctas, packed8 ? "bf8" : "hipc",
           handle == kInvalidKernelHandle ? "bf16" : "fp8", args.input_bucket, handle);
    fflush(stdout);
    return true;
}

static void log_block_timer(const torch::Tensor& span_buf, const Bm64Plan& plan,
                            int rank_idx, int ngroup) {
    const auto spans_cpu = span_buf.cpu();
    const auto* spans = static_cast<const W4A8BlockSpan*>(spans_cpu.data_ptr());
    const auto summarize = [&](bool pull_group, const char* tag) {
        std::vector<uint64_t> pull, l1, l2, total;
        for (int i = 0; i < plan.grid; ++i) {
            const auto& span = spans[i];
            if (span.t_enter == 0 || span.t_l2_exit == 0) continue;
            if ((span.logical_id < static_cast<uint32_t>(plan.pull_ctas)) != pull_group) continue;
            pull.push_back(span.t_l1_enter - span.t_pull_go);
            l1.push_back(span.t_l1_exit - span.t_l1_enter);
            l2.push_back(span.t_l2_exit - span.t_l1_exit);
            total.push_back(span.t_l2_exit - span.t_enter);
        }

        const auto stats = [](std::vector<uint64_t>& cycles) -> std::pair<double, double> {
            if (cycles.empty()) return {0, 0};
            std::sort(cycles.begin(), cycles.end());
            return {cycles[cycles.size() / 2] / 1e3, cycles.back() / 1e3};
        };
        const auto [pull_med, pull_max] = stats(pull);
        const auto [l1_med, l1_max] = stats(l1);
        const auto [l2_med, l2_max] = stats(l2);
        const auto [total_med, total_max] = stats(total);
        printf("[TIMER-WFP4A8] rank=%d ndisp=%d ng=%d E=%d P=%d | %s n=%zu | "
               "pull %.0f/%.0f | L1 %.0f/%.0f | L2 %.0f/%.0f | "
               "total %.0f/%.0f (kcyc med/max)\n",
               rank_idx, plan.dispatch_shards, ngroup, plan.prepull_experts, plan.pull_ctas,
               tag, total.size(), pull_med, pull_max, l1_med, l1_max, l2_med, l2_max, total_med, total_max);
        fflush(stdout);
    };
    if (plan.pull_ctas > 0) {
        summarize(true, "pullgrp");
        summarize(false, "L1grp");
    } else {
        summarize(false, "all");
    }
}

// Graph capture records both the scale copies and the kernels. Never
// synchronize the stream or read device timers while capture is active.
static bool sync_prefill_if_requested(hipStream_t stream, bool copied_scales) {
    if (!copied_scales && env_int("W4A8_HOST_SYNC").value_or(0) == 0) return false;
    hipStreamCaptureStatus status;
    const hipError_t err = hipStreamIsCapturing(stream, &status);
    TORCH_CHECK(err == hipSuccess, "WFP4A8 capture query failed: ", hipGetErrorString(err));
    if (status != hipStreamCaptureStatusNone) return false;
    const hipError_t sync_error = hipStreamSynchronize(stream);
    TORCH_CHECK(sync_error == hipSuccess, "WFP4A8 stream sync failed: ", hipGetErrorString(sync_error));
    return true;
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
    int input_bucket,
    KernelHandle kernel_handle,
    const LaunchConfig& launch_config) {
    const int num_cus = require_wfp4a8_gfx938();
    TORCH_CHECK(num_cus > 0, "WFP4A8: invalid device CU count");
    const auto device = y.device();
    TORCH_CHECK(y.is_cuda() && device.index() == c10::cuda::current_device() &&
                l1_weights.device() == device && l2_weights.device() == device &&
                l1_weights_sf.device() == device && l2_weights_sf.device() == device &&
                sym_buffer.device() == device && local_buffer.device() == device,
                "WFP4A8 output, weights, scales and buffers must be on the current GPU");
    TORCH_CHECK(y.dim() == 2 && (y.size(1) == 5120 || y.size(1) == 6144) &&
                y.scalar_type() == torch::kBFloat16 && y.is_contiguous() &&
                (!y.size(0) || (reinterpret_cast<uintptr_t>(y.data_ptr()) & 7u) == 0),
                "WFP4A8 requires a contiguous, 8-byte aligned BF16 output [T, 5120 or 6144]");
    TORCH_CHECK(activation_clamp >= 0.0f, "activation_clamp must be >= 0");
    TORCH_CHECK(y.size(0) <= num_max_tokens_per_rank,
                "num_tokens=", y.size(0), " exceeds num_max_tokens_per_rank=", num_max_tokens_per_rank);

    const int num_tokens = static_cast<int>(y.size(0));
    const int hidden = static_cast<int>(y.size(1));
    const int num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    TORCH_CHECK(rank_idx >= 0 && rank_idx < num_ranks, "WFP4A8: invalid rank index");
    TORCH_CHECK(num_ranks <= kMaxRanks, "WFP4A8 supports at most ", kMaxRanks, " ranks");
    TORCH_CHECK(num_experts > 0 && num_experts % num_ranks == 0,
                "WFP4A8 requires positive num_experts divisible by num_ranks");
    const int epr = num_experts / num_ranks;
    TORCH_CHECK(epr <= 64 * kW4A8ExpertsPerLaneCap,
                "WFP4A8: num_experts_per_rank must be <= ", 64 * kW4A8ExpertsPerLaneCap,
                " (LDS-capped scheduler expert cache), got ", epr);

    const bool packed8 = l1_weights.dim() == 5 || l1_weights.dim() == 8;
    const int ih = check_prefill_weights(l1_weights, l2_weights, l1_weights_sf, l2_weights_sf,
                                         epr, num_topk, hidden, packed8);
    wfp4a8_check_buffers(
        sym_buffer, local_buffer,
        get_total_ipc_buffer_bytes(num_ranks, num_experts, num_max_tokens_per_rank, num_topk, hidden, ih),
        get_local_buffer_total_bytes(num_ranks, num_experts, num_max_tokens_per_rank, num_topk, hidden, ih));

    const auto options = prefill_options();
    const int ngroup = check_prefill_options(options, ih, num_tokens);
    TORCH_CHECK(!input_bucket || input_bucket == prefill_bucket(
                    num_ranks, num_experts, num_max_tokens_per_rank, num_topk, hidden, ih, num_cus, options),
                "WFP4A8 launch configuration changed after buffer allocation");

    // Raw per-channel FP32 scales. Keep any contiguous copies alive through launch.
    const bool copied_scales = !l1_weights_sf.is_contiguous() || !l2_weights_sf.is_contiguous();
    const auto l1_sf = l1_weights_sf.contiguous();
    const auto l2_sf = l2_weights_sf.contiguous();

    MegaMoeTensorArgs args{};
    args.y                       = reinterpret_cast<hip_bfloat16*>(y.data_ptr());
    args.l1_weights              = l1_weights.data_ptr();
    args.l2_weights              = l2_weights.data_ptr();
    args.l1_weights_scale        = l1_sf.data_ptr<float>();
    args.l2_weights_scale        = l2_sf.data_ptr<float>();
    args.sym_buffer              = static_cast<uint8_t*>(sym_buffer.data_ptr());
    args.local_buffer            = static_cast<uint8_t*>(local_buffer.data_ptr());
    args.signal_buffers          = reinterpret_cast<int**>(get_peer_signal_ptrs(args.sym_buffer, num_ranks));
    args.rank_idx                = rank_idx;
    args.num_experts_per_rank    = epr;
    args.num_ranks               = num_ranks;
    args.num_tokens              = num_tokens;
    args.num_max_tokens_per_rank = num_max_tokens_per_rank;
    args.input_bucket            = input_bucket;
    args.activation_clamp        = activation_clamp;
    args.fast_math               = fast_math;
    (void)signal_ptrs;  // Peer signal pointers live in the IPC header.

    // The buffer fixes the input order. Only Packed8 fast math uses FP8 return.
    const bool fp8_return = input_bucket != 0 && packed8 && fast_math;
    Bm64Plan plan{};
    if (fp8_return) {
        plan = resolve_prefill_plan(num_topk, num_tokens, num_max_tokens_per_rank, num_cus, launch_config);
        kernel_handle = resolve_prefill_handle(kernel_handle, args, num_topk, hidden, ih);
    } else {
        TORCH_CHECK(kernel_handle == kInvalidKernelHandle && !launch_config.ctas_per_cu &&
                    !launch_config.grid_size && !launch_config.num_dispatch_ctas &&
                    std::holds_alternative<NoExtraLaunch>(launch_config.extra),
                    "WFP4A8 Prefill tactics require FP8 return, Packed8 weights and a preprocessed input bucket");
        plan = resolve_bf16_plan(args, num_topk, num_cus, ngroup, packed8, options);
    }

    torch::Tensor span_buf;
    if (env_int("W4A8_BLOCK_TIMER").value_or(0) == 1) {
        const auto bytes = static_cast<int64_t>(plan.grid * sizeof(W4A8BlockSpan));
        span_buf = torch::empty({bytes}, torch::TensorOptions().dtype(torch::kUInt8).device(device));
        args.aux_diag_ptr = span_buf.data_ptr();
    }

    const auto stream = at::cuda::getCurrentCUDAStream().stream();
    const bool host_log = log_prefill_launch(args, plan, num_cus, num_topk, ngroup, packed8, kernel_handle);
    int occ = 0;
    if (fp8_return) {
        auto& registry = KernelRegistry::instance();
        if (host_log) {
            HwKernelAttrs attrs{};
            registry.get_meta(kernel_handle)->query_hw_attrs_with_capacity(
                num_cus, num_tokens, epr, launch_config, &attrs, num_max_tokens_per_rank);
            occ = attrs.max_occ_per_cu;
        }
        LaunchConfig resolved = launch_config;
        resolved.num_dispatch_ctas = plan.dispatch_shards;
        resolved.extra = Wfp4a8PrefillExtraLaunch{plan.prepull_experts, plan.pull_ctas};
        registry.launch(kernel_handle, args, resolved, num_cus, stream);
    } else {
        occ = launch_bf16_return(args, plan, num_topk, ngroup, packed8, options.cached_control, stream);
    }
    const hipError_t err = hipGetLastError();
    TORCH_CHECK(err == hipSuccess, "WFP4A8 fused launch failed: ", hipGetErrorString(err));

    if (host_log) {
        printf("[HOST] WFP4A8 occupancy=%d CTAs/CU (grid=%d), smem_dyn=%zu l1_ngroup=%d\n",
               occ, plan.grid, prefill_smem_bytes(num_experts), ngroup);
        fflush(stdout);
    }
    const bool synced = sync_prefill_if_requested(stream, copied_scales);
    if (span_buf.defined() && host_log && synced) {
        log_block_timer(span_buf, plan, rank_idx, ngroup);
    }
}

// Keep the IPC header and the eleven Python slice positions compatible.
static std::tuple<int64_t, int64_t, pybind11::object>
get_symm_buffer_size_for_wfp4a8_mega_moe(
    int num_ranks, int num_experts,
    int num_max_tokens_per_rank, int num_topk,
    int hidden, int intermediate_hidden) {
    TORCH_CHECK(num_ranks > 0 && num_experts > 0 && num_experts % num_ranks == 0,
                "WFP4A8 requires positive ranks and experts with num_experts divisible by num_ranks");
    TORCH_CHECK(num_ranks <= kMaxRanks, "WFP4A8 supports at most ", kMaxRanks, " ranks");
    TORCH_CHECK(num_max_tokens_per_rank >= 0 && num_topk > 0, "Invalid WFP4A8 capacity or topk");
    const bool shape_v41 = (hidden == 5120 && intermediate_hidden == 2304);
    const bool shape_v42 = (hidden == 6144 && intermediate_hidden == 2048);
    TORCH_CHECK(shape_v41 || shape_v42,
                "WFP4A8 supports (H=5120, IH=2304) and (H=6144, IH=2048), got hidden=",
                hidden, " intermediate_hidden=", intermediate_hidden);
    // Validate the per-CTA scratch bound at buffer allocation too.
    const auto* props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(props && props->multiProcessorCount > 0, "WFP4A8: invalid device CU count");
    prefill_options().checked_grid(props->multiProcessorCount, /*waves=*/4);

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
    int64_t rows, int input_bucket) {
    const bool matrix_order = input_bucket >= 1024;
    require_wfp4a8_gfx938();
    wfp4a8_common::validate_preprocess_tensors(
        x_bf16, topk_idx, topk_weights, out_fp8, out_scale,
        out_topk_idx, out_topk_weights, rows, /*require_hidden_mult8=*/true);
    TORCH_CHECK(input_bucket == 0 || input_bucket == 512 || input_bucket == 1024 ||
                input_bucket == 8192, "Invalid WFP4A8 input bucket");
    const int hidden = static_cast<int>(x_bf16.size(1));
    const int topk = static_cast<int>(topk_idx.size(1));
    const int n_rows = static_cast<int>(rows);
    const bool topk_idx_i64 = (topk_idx.scalar_type() == torch::kInt64);
    const bool topk_weights_bf16 = (topk_weights.scalar_type() == torch::kBFloat16);

    if (input_bucket) {
        TORCH_CHECK((hidden == 5120 && (topk == 6 || topk == 3)) ||
                    (hidden == 6144 && topk == 8 && input_bucket == 512),
                    "Invalid WFP4A8 FP8 prefill shape");
    }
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
    const auto launch = matrix_order ? launch_mega_moe_preprocess_fp8<true>
                                     : launch_mega_moe_preprocess_fp8<false>;
    launch(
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
    m.def("wfp4a8_prefill_bucket", &wfp4a8_prefill_bucket);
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
          pybind11::arg("rows"), pybind11::arg("input_bucket") = 0);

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
          pybind11::arg("input_bucket") = 0,
          pybind11::arg("kernel_handle") = kInvalidKernelHandle,
          pybind11::arg("launch_config") = LaunchConfig{},
          pybind11::call_guard<pybind11::gil_scoped_release>());
}

}  // namespace deep_gemm::mega::wfp4a8
