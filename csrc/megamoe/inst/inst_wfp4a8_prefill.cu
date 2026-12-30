// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// Exact model/topology specializations and one runtime-shape kernel family.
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

using wfp4a8::CombineType;
using wfp4a8::PrefillVariant;
using wfp4a8::PrefillInputKind;

static_assert(wfp4a8::kPrefillMaxShards == wfp4a8::kW4A8Bm64L2TileCtas);

// All return formats share the prepare + fused launch sequence. The scheduler
// claims shards dynamically, so only one CTA needs to fit per CU.
template <typename Problem, typename Tile, bool kCache>
int launch_bm64_impl(const MegaMoeTensorArgs& args, const wfp4a8::Bm64Plan& plan,
                     bool cached, hipStream_t stream) {
    const auto kernel = &wfp4a8::mega_moe_wfp4a8_kernel_bm64<Problem, Tile, kCache>;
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
    const wfp4a8::Wfp4a8PrefillShape shape{
        uint32_t(args.num_topk), uint32_t(args.hidden), uint32_t(args.intermediate_hidden)};
    // Dynamic quantization takes its scale from the completed BF16 row.
    // Only specialized tiles consume the per-expert peaks from prepare.
    constexpr auto prepare = Problem::kTopK == 0 ? CombineType::Bf16 : Tile::kCombineType;
    wfp4a8::launch_wfp4a8_prepare<prepare>(
        args.sym_buffer, args.local_buffer, args.num_ranks, experts,
        args.num_max_tokens_per_rank, shape.topk, shape.hidden, shape.ih,
        cached, stream, args.l2_weights_scale,
        args.rank_idx, args.num_tokens,
        wfp4a8::kDispatchInPrepare<Problem, Tile> ? plan.dispatch_shards : 0);
    const hipError_t err = hipGetLastError();
    TORCH_CHECK(err == hipSuccess, "WFP4A8 prepare launch failed: ", hipGetErrorString(err));

    // A preprocessed K8 buffer can still fall back to generic BF16 at forward.
    wfp4a8::PrefillInput<Problem> input;
    if constexpr (Problem::kTopK == 0) input = {shape, args.prefill_input == PrefillInputKind::K8};
    else input = args.prefill_input == PrefillInputKind::K8;

    kernel<<<plan.grid, Tile::kNumThreads, smem, stream>>>(
        args.y, static_cast<const uint8_t*>(args.l1_weights),
        static_cast<const uint8_t*>(args.l2_weights),
        args.l1_weights_scale, args.l2_weights_scale,
        args.sym_buffer, args.local_buffer, args.signal_buffers,
        args.rank_idx, args.num_experts_per_rank, args.num_ranks, args.num_tokens,
        args.num_max_tokens_per_rank, args.activation_clamp, args.fast_math,
        static_cast<wfp4a8::W4A8BlockSpan*>(args.aux_diag_ptr),
        plan.prepull_experts, plan.pull_ctas, plan.dispatch_shards,
        cached, input);
    return occ;
}

template <typename Problem, typename Tile>
int launch_bm64(const MegaMoeTensorArgs& args, const wfp4a8::Bm64Plan& plan,
                bool cached, hipStream_t stream) {
    // "cached" selects the shared control path, independently of weight layout.
    if constexpr (wfp4a8::KernelTraits<Problem, Tile, true>::kHasCacheReader) {
        // Below 2K tokens the unpacked plane costs more to read than it saves.
        if (args.prefill->two_planes && args.num_tokens >= 2048) {
            args.prefill->using_cache = true;
            return launch_bm64_impl<Problem, Tile, true>(args, plan, cached, stream);
        }
    }
    return launch_bm64_impl<Problem, Tile, false>(args, plan, cached, stream);
}

template <typename Problem, typename Tile>
struct Wfp4a8PrefillWrapper {
    // Fixed shapes must register a complete topology. Only the generic
    // family accepts runtime dimensions and runtime topology together.
    static_assert((Problem::kTopK == 0) == (Problem::kNR == 0) &&
                  (Problem::kTopK == 0) == (Problem::kHidden == 0) &&
                  (Problem::kTopK == 0) == (Problem::kIH == 0));
    static constexpr size_t kSmemBytes = wfp4a8::prefill_smem_bytes(Problem::kEPR * Problem::kNR);

    static constexpr auto* model = wfp4a8::find_prefill_model(
        Problem::kTopK, Problem::kHidden, Problem::kIH, Problem::kEPR, Problem::kNR);
    static_assert(Problem::kNR == 0 || model != nullptr);

    static constexpr auto kernel_ptr() noexcept {
        return &wfp4a8::mega_moe_wfp4a8_kernel_bm64<Problem, Tile>;
    }

    static wfp4a8::Bm64Plan query_plan(int cus, int tokens, int epr,
                                        const LaunchConfig& rt, int capacity) {
        TORCH_CHECK(epr == Problem::kEPR, "WFP4A8 Prefill experts mismatch");
        return wfp4a8::resolve_prefill_plan(*model, tokens, capacity, cus, rt,
                                             Tile::kCombineType, Tile::kVariant);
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
        if (!args.prefill || args.prefill_input == PrefillInputKind::Unset ||
            args.num_tokens < 0 || args.num_tokens > args.num_max_tokens_per_rank) return false;
        const bool preprocessed = args.prefill_input != PrefillInputKind::ManualLinear;
        if constexpr (Problem::kNR == 0) {
            return wfp4a8::empty_prefill_launch(rt) &&
                   (Tile::kCombineType == CombineType::Bf16 || (preprocessed && args.fast_math)) &&
                   (args.intermediate_hidden / 256) % Tile::kL1NGroup == 0;
        } else {
            return preprocessed && args.fast_math &&
                   args.num_ranks == Problem::kNR && args.num_experts_per_rank == Problem::kEPR &&
                   args.num_topk == Problem::kTopK && args.hidden == Problem::kHidden &&
                   args.intermediate_hidden == Problem::kIH &&
                   (args.prefill_input == PrefillInputKind::K8) == wfp4a8::uses_matrix(Tile::kVariant) &&
                   wfp4a8::compatible_variant(Tile::kVariant, model->preferred(args.num_max_tokens_per_rank, cus)) &&
                   wfp4a8::valid_prefill_schedule(rt, Problem::kEPR, cus);
        }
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
        auto& call = *args.prefill;
        if constexpr (Problem::kNR == 0) {
            call.plan = wfp4a8::generic_prefill_plan(cus);
        } else {
            call.plan = query_plan(cus, args.num_tokens, args.num_experts_per_rank, rt,
                                   args.num_max_tokens_per_rank);
        }
        wfp4a8::apply_launch_overrides(call.plan, call.options, args.num_experts_per_rank);
        call.occupancy = launch_bm64<Problem, Tile>(args, call.plan, call.options.cached_control, stream);
    }
};

template <typename Problem, typename Tile>
void register_one_prefill_tile(KernelRegistry& reg) {
    if constexpr (aot_kernel_enabled(
                      Tile::kSpecHash, Problem::kTopK, Problem::kHidden, Problem::kIH)) {
        using Wrapper = Wfp4a8PrefillWrapper<Problem, Tile>;
        auto meta = make_kernel_meta<Wfp4a8PrefillContract, Problem, Tile>(
            Wrapper::model ? Wrapper::model->cu_mask : kCuMask64Or72);
        // Generic schedules use the runtime topology and host overrides.
        // Only exact topologies expose offline tuning axes.
        if constexpr (Problem::kNR != 0) {
            meta.query_hw_attrs_with_capacity      = &Wrapper::query_hw_attrs;
            meta.suggest_launch_axes_with_capacity = &Wrapper::suggest_launch_axes;
        }
        meta.supports_runtime                  = &Wrapper::supports_runtime;
        meta.launch                            = &Wrapper::launch;
        reg.register_kernel(std::move(meta));
    }
}

template <CombineType C>
void register_generic_prefill(KernelRegistry& reg) {
    using Generic = ProblemSpec<0, 0, 0>;
    register_one_prefill_tile<Generic, Wfp4a8PrefillW4TileSpec<1, C>>(reg);
    register_one_prefill_tile<Generic, Wfp4a8PrefillW4TileSpec<2, C>>(reg);
    register_one_prefill_tile<Generic, Wfp4a8PrefillW4TileSpec<3, C>>(reg);
    register_one_prefill_tile<Generic, Wfp4a8PrefillW4TileSpec<4, C>>(reg);
}

// Take the problem key and tile family from the same list used by Host.
template <CombineType C, size_t I>
void register_prefill_model(KernelRegistry& reg) {
    constexpr auto& m = wfp4a8::kPrefillModels[I];
    using Problem = ProblemSpec<m.topk, m.hidden, m.ih, m.epr, m.ranks>;
    register_one_prefill_tile<Problem, Wfp4a8PrefillTileSpec<PrefillVariant::LinearM80, C>>(reg);
    if constexpr (m.tiles == wfp4a8::PrefillTiles::LinearAndMatrix) {
        register_one_prefill_tile<Problem, Wfp4a8PrefillTileSpec<PrefillVariant::Matrix, C>>(reg);
        register_one_prefill_tile<Problem, Wfp4a8PrefillTileSpec<PrefillVariant::MatrixOverlap, C>>(reg);
    }
}

template <CombineType C, size_t... I>
void register_prefill_format(KernelRegistry& reg, std::index_sequence<I...>) {
    (..., register_prefill_model<C, I>(reg));
}

}  // namespace

void register_wfp4a8_prefill_kernels(KernelRegistry& reg) {
#if DG_W4A8_SCHED_OPT && !(DG_W4A8_RUNTIME_OPT & 6)
    constexpr auto models = std::make_index_sequence<std::size(wfp4a8::kPrefillModels)>{};
    register_prefill_format<CombineType::Fp8>(reg, models);
    register_prefill_format<CombineType::Int8>(reg, models);
    register_prefill_format<CombineType::Bf16>(reg, models);
#endif

    register_generic_prefill<CombineType::Bf16>(reg);
    register_generic_prefill<CombineType::Fp8>(reg);
    register_generic_prefill<CombineType::Int8>(reg);
}

}  // namespace deep_gemm::mega
