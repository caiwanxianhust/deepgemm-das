// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// All BM64 kernels live in this translation unit, including the BF16-return
// variants used for manual input, HIPC, EP4 and non-fast-math calls.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>

#include <hip/hip_runtime.h>

#include "core/mega_moe_aot.h"
#include "core/wfp4a8_prefill.h"
#include "kernels/wfp4a8/mega_moe_kernel_wfp4a8_bm64.cuh"

namespace deep_gemm::mega {
namespace {

static_assert(wfp4a8::kPrefillMaxShards == wfp4a8::kW4A8Bm64L2TileCtas);

// Both return formats share the prepare + fused launch sequence. The scheduler
// claims shards dynamically, so only one CTA needs to fit per CU.
template <typename Problem, typename Tile>
int launch_bm64(const MegaMoeTensorArgs& args, const wfp4a8::Bm64Plan& plan,
                bool cached, hipStream_t stream) {
    const auto kernel = &wfp4a8::mega_moe_wfp4a8_kernel_bm64<Problem, Tile>;
    const int experts = args.num_experts_per_rank * args.num_ranks;
    const size_t smem = wfp4a8::prefill_smem_bytes(experts);
    const int occ = cached_max_active_blocks_per_cu(
        reinterpret_cast<const void*>(kernel), Tile::kNumThreads, smem);
    TORCH_CHECK(occ >= 1, "WFP4A8 kernel cannot fit one CTA per CU");

#if DG_MEGAMOE_DBUG
    const char* level = std::getenv("DG_DBUG_LEVEL");
    dg_dbug_level_wfp4a8 = level ? std::atoi(level) : 2;
    printf("[HOST] WFP4A8 DG_DBUG_LEVEL=%d\n", dg_dbug_level_wfp4a8);
    fflush(stdout);
#endif
    wfp4a8::launch_wfp4a8_prepare(
        args.sym_buffer, args.local_buffer, args.num_ranks, experts,
        args.num_max_tokens_per_rank, Problem::kTopK, Problem::kHidden, Problem::kIH,
        cached, stream, Tile::kFp8Return ? args.l2_weights_scale : nullptr);
    const hipError_t err = hipGetLastError();
    TORCH_CHECK(err == hipSuccess, "WFP4A8 prepare launch failed: ", hipGetErrorString(err));

    // The input order comes from preprocess, even on a BF16 fallback.
    kernel<<<plan.grid, Tile::kNumThreads, smem, stream>>>(
        args.y, static_cast<const uint8_t*>(args.l1_weights),
        static_cast<const uint8_t*>(args.l2_weights),
        args.l1_weights_scale, args.l2_weights_scale,
        args.sym_buffer, args.local_buffer, args.signal_buffers,
        args.rank_idx, args.num_experts_per_rank, args.num_ranks, args.num_tokens,
        args.num_max_tokens_per_rank, args.activation_clamp, args.fast_math,
        static_cast<wfp4a8::W4A8BlockSpan*>(args.aux_diag_ptr),
        plan.prepull_experts, plan.pull_ctas, plan.dispatch_shards,
        cached, args.input_bucket >= 1024);
    return occ;
}

template <typename Problem, typename Tile>
struct Wfp4a8PrefillWrapper {
    static_assert(Problem::kNR == 8 && Tile::kFp8Return);
    static constexpr size_t kSmemBytes = wfp4a8::prefill_smem_bytes(Problem::kEPR * Problem::kNR);

    static constexpr auto kernel_ptr() noexcept {
        return &wfp4a8::mega_moe_wfp4a8_kernel_bm64<Problem, Tile>;
    }

    static wfp4a8::Bm64Plan query_plan(int cus, int tokens, int epr,
                                        const LaunchConfig& rt, int capacity) {
        if (capacity == 0) capacity = Tile::kInputBucket;
        TORCH_CHECK(epr == Problem::kEPR &&
                    wfp4a8::prefill_input_bucket(Problem::kTopK, capacity, cus) == Tile::kInputBucket,
                    "WFP4A8 Prefill capacity or experts mismatch");
        return wfp4a8::resolve_prefill_plan(Problem::kTopK, tokens, capacity, cus, rt);
    }

    static void query_hw_attrs(int cus, int tokens, int epr, const LaunchConfig& rt,
                               HwKernelAttrs* out, int capacity) {
        const auto plan = query_plan(cus, tokens, epr, rt, capacity);
        const void* sym = reinterpret_cast<const void*>(kernel_ptr());
        hipFuncAttributes attr{};
        hipError_t err = hipFuncGetAttributes(&attr, sym);
        TORCH_CHECK(err == hipSuccess, "hipFuncGetAttributes failed: ", hipGetErrorString(err));
        const int occ = cached_max_active_blocks_per_cu(sym, Tile::kNumThreads, kSmemBytes);
        if (out != nullptr) {
            out->num_regs                 = attr.numRegs;
            out->spill_bytes              = attr.localSizeBytes;
            out->smem_bytes               = kSmemBytes;
            out->max_occ_per_cu           = occ;
            out->resolved_grid            = plan.grid;
            out->resolved_ndisp           = plan.dispatch_shards;
            out->resolved_prepull_experts = plan.prepull_experts;
            out->resolved_pull_ctas       = plan.pull_ctas;
        }
    }

    static bool supports_runtime(const MegaMoeTensorArgs& args, const LaunchConfig& rt, int cus) {
        if (!args.fast_math || args.num_ranks != Problem::kNR || args.num_experts_per_rank != Problem::kEPR) {
            return false;
        }
        const int capacity = args.num_max_tokens_per_rank;
        if (args.num_tokens < 0 || args.num_tokens > capacity) return false;
        if (args.input_bucket != Tile::kInputBucket ||
            wfp4a8::prefill_input_bucket(Problem::kTopK, capacity, cus) != Tile::kInputBucket) {
            return false;
        }

        // The host must resolve the dispatch and pull defaults before launch.
        const auto* extra = std::get_if<Wfp4a8PrefillExtraLaunch>(&rt.extra);
        if (!extra || extra->prepull_experts < 0 || rt.num_dispatch_ctas <= 0) return false;
        return wfp4a8::valid_prefill_schedule(rt, args.num_experts_per_rank, cus);
    }

    static std::vector<LaunchAxis> suggest_launch_axes(int cus, int tokens, int epr, int capacity) {
        const auto plan = query_plan(cus, tokens, epr, {}, capacity);
        LaunchAxis dispatch{"num_dispatch_ctas", {}};
        const int d = plan.dispatch_shards;
        for (const int n : {d - 2, d - 1, d, d + 1, d + 2}) {
            if (n < 1 || n > wfp4a8::kPrefillMaxShards) continue;
            LaunchConfig cfg{};
            cfg.num_dispatch_ctas = n;
            dispatch.candidates.push_back(cfg);
        }
        LaunchAxis pull{"prepull", {}};
        const auto add_pair = [&](int e, int p) {
            LaunchConfig cfg{};
            cfg.extra = Wfp4a8PrefillExtraLaunch{e, p};
            pull.candidates.push_back(cfg);
        };
        add_pair(0, 0);
        const int base_e = std::max(1, plan.prepull_experts);
        const int base_p = plan.pull_ctas ? plan.pull_ctas : 12;
        for (int e : {base_e, base_e == 1 ? 2 : base_e - 1}) {
            for (int p : {base_p - 2, base_p, base_p + 2}) {
                if (e <= epr && p > 0 && p <= plan.grid) add_pair(e, p);
            }
        }
        return {std::move(dispatch), std::move(pull)};
    }

    static void launch(const MegaMoeTensorArgs& args, const LaunchConfig& rt, int cus, hipStream_t stream) {
        const auto& ep = std::get<Wfp4a8PrefillExtraLaunch>(rt.extra);
        const wfp4a8::Bm64Plan plan{cus * static_cast<int>(Tile::kCTAsPerCU),
                                   rt.num_dispatch_ctas, ep.prepull_experts, ep.pull_ctas,
                                   Tile::kTotalWarps, Tile::kInputBucket};
        launch_bm64<Problem, Tile>(args, plan, /*cached=*/true, stream);
    }
};

template <typename Problem, uint32_t Bucket>
void register_one_prefill_tile(KernelRegistry& reg) {
    using Tile = Wfp4a8PrefillTileSpec<Bucket>;
    if constexpr (aot_kernel_enabled(
                      Tile::kSpecHash, Problem::kTopK, Problem::kHidden, Problem::kIH)) {
        using Wrapper = Wfp4a8PrefillWrapper<Problem, Tile>;
        auto meta = make_kernel_meta<Wfp4a8PrefillContract, Problem, Tile>(kCuMask64Or72);
        meta.query_hw_attrs_with_capacity      = &Wrapper::query_hw_attrs;
        meta.suggest_launch_axes_with_capacity = &Wrapper::suggest_launch_axes;
        meta.supports_runtime                  = &Wrapper::supports_runtime;
        meta.launch                            = &Wrapper::launch;
        reg.register_kernel(std::move(meta));
    }
}

template <typename Problem>
void register_v41_prefill_tiles(KernelRegistry& reg) {
    register_one_prefill_tile<Problem,  512>(reg);
    register_one_prefill_tile<Problem, 1024>(reg);
    register_one_prefill_tile<Problem, 8192>(reg);
}

}  // namespace

void register_wfp4a8_prefill_kernels(KernelRegistry& reg) {
#if DG_W4A8_SCHED_OPT && !(DG_W4A8_RUNTIME_OPT & 6)
    // FP8 return: V4.1 and DSpark share three tiles. V4.2 uses linear input.
    register_v41_prefill_tiles<ProblemSpec<6, 5120, 2304, 48, 8>>(reg);
    register_v41_prefill_tiles<ProblemSpec<3, 5120, 2304, 48, 8>>(reg);
    register_one_prefill_tile<ProblemSpec<8, 6144, 2048, 32, 8>, 512>(reg);
#endif
}

namespace {

// BF16 return uses generic topology for EP4, manual inputs, HIPC and overrides.
// These tiles select the kernel schedule. The actual input order stays in args.
using V41    = ProblemSpec<6, 5120, 2304>;
using DSpark = ProblemSpec<3, 5120, 2304>;
using V42    = ProblemSpec<8, 6144, 2048>;

template <bool Packed8, uint32_t NGroup, bool Fast = false>
struct Bf16W4Tile : BaseGemmTileSpec<64, 64, 512, 512, 4, 2, 3> {
    static constexpr uint32_t kInputBucket = 0;
    static constexpr uint32_t kL1NGroup = NGroup;
    static constexpr bool kBf8Weights = Packed8;
    static constexpr bool kFastFp4Activation = Fast;
    static constexpr bool kFp8Return = false;
};

template <uint32_t Bucket>
struct Bf16W8Tile : BaseGemmTileSpec<64, 64, 512, 512, 8, 2, 2> {
    static constexpr uint32_t kInputBucket = Bucket;
    static constexpr uint32_t kL1NGroup = 1;
    static constexpr bool kBf8Weights = true;
    static constexpr bool kFastFp4Activation = true;
    static constexpr bool kFp8Return = false;
};

template <bool Packed8>
auto select_bf16_w4(int topk, int ngroup, bool fast_math) {
    switch (topk) {
        case 6:
            if (ngroup == 3) return &launch_bm64<V41, Bf16W4Tile<Packed8, 3>>;
            if (fast_math)   return &launch_bm64<V41, Bf16W4Tile<Packed8, 1, true>>;
            return &launch_bm64<V41, Bf16W4Tile<Packed8, 1>>;
        case 3:
            if (ngroup == 3) return &launch_bm64<DSpark, Bf16W4Tile<Packed8, 3>>;
            return &launch_bm64<DSpark, Bf16W4Tile<Packed8, 1>>;
        case 8:
            if (ngroup == 2) return &launch_bm64<V42, Bf16W4Tile<Packed8, 2>>;
            if (ngroup == 4) return &launch_bm64<V42, Bf16W4Tile<Packed8, 4>>;
            return &launch_bm64<V42, Bf16W4Tile<Packed8, 1>>;
        default:
            TORCH_CHECK(false, "Unsupported WFP4A8 Prefill topk: ", topk);
    }
}

#if DG_W4A8_SCHED_OPT
auto select_bf16_w8(int bucket) {
    switch (bucket) {
        case 0:    return &launch_bm64<V41, Bf16W8Tile<0>>;
        case 512:  return &launch_bm64<V41, Bf16W8Tile<512>>;
        case 1024: return &launch_bm64<V41, Bf16W8Tile<1024>>;
        case 8192: return &launch_bm64<V41, Bf16W8Tile<8192>>;
        default:
            TORCH_CHECK(false, "Unsupported WFP4A8 BF16 kernel bucket: ", bucket);
    }
}
#endif

}  // namespace

int wfp4a8::launch_bf16_return(const MegaMoeTensorArgs& args, const Bm64Plan& plan,
                               int topk, int ngroup, bool packed8, bool cached, hipStream_t stream) {
#if DG_W4A8_SCHED_OPT
    if (plan.waves == 8) {
        const auto launch = select_bf16_w8(plan.kernel_bucket);
        return launch(args, plan, cached, stream);
    }
#endif
    const auto launch = packed8 ? select_bf16_w4<true>(topk, ngroup, args.fast_math)
                                : select_bf16_w4<false>(topk, ngroup, args.fast_math);
    return launch(args, plan, cached, stream);
}

}  // namespace deep_gemm::mega
