// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>

#include "mega_moe_registry.h"
#include "wfp4a8_prefill_policy.h"

namespace deep_gemm::mega::wfp4a8 {

// One uint32_t per expert, rounded to a 256-byte shared memory allocation.
constexpr size_t prefill_smem_bytes(int experts) {
    return (sizeof(uint32_t) * experts + 255) / 256 * 256;
}

struct PrefillTopology {
    int ranks;
    int epr;
};

struct Bm64Plan {
    int grid;
    int dispatch_shards;
    int prepull_experts;
    int pull_ctas;
    int waves;
    PrefillVariant variant;
};

// Stack-owned host context. Only the selected wrapper knows whether the
// second plane is usable and what schedule was actually sent to both kernels.
struct PrefillLaunch {
    const PrefillOptions& options;
    bool two_planes;
    Bm64Plan plan{};
    bool using_cache = false;
    int occupancy = 0;
};

// Generic and LinearM80 share an input order but not a scheduling protocol.
constexpr bool compatible_variant(PrefillVariant candidate, PrefillVariant preferred) {
    if (candidate == PrefillVariant::Generic || preferred == PrefillVariant::Generic)
        return candidate == preferred;
    return prefill_input_order(candidate) == prefill_input_order(preferred);
}

constexpr int kPrefillMaxShards = 240;
constexpr int kPrefillCtasPerCu = PrefillTileBase::kCTAsPerCU;

constexpr bool valid_pull_split(int e, int p, int epr, int grid) {
    return (e == 0 && p == 0) || (e > 0 && e <= epr && p > 0 && p <= grid);
}

// Offline tactics use the tile's fixed occupancy. A manual debug grid is
// applied separately, after the host has selected an implementation.
inline bool valid_prefill_schedule(const LaunchConfig& rt, int epr, int cus) {
    const int grid = cus * kPrefillCtasPerCu;
    if ((rt.ctas_per_cu && rt.ctas_per_cu != kPrefillCtasPerCu) ||
        (rt.grid_size && rt.grid_size != grid) ||
        rt.num_dispatch_ctas < 0 || rt.num_dispatch_ctas > kPrefillMaxShards) return false;
    if (const auto* extra = std::get_if<Wfp4a8PrefillExtraLaunch>(&rt.extra)) {
        const int e = extra->prepull_experts, p = extra->pull_ctas;
        return (e == -1 && p == -1) || valid_pull_split(e, p, epr, grid);
    }
    return std::holds_alternative<NoExtraLaunch>(rt.extra);
}

// Both Tune and Forward start with the model's measured defaults. A
// supplied tactic overrides D and the E/P pair, including full pull (0/0).
inline Bm64Plan resolve_prefill_plan(const PrefillModel& model, int tokens, int capacity, int cus,
                                    const LaunchConfig& rt, CombineType combine = CombineType::Fp8,
                                    std::optional<PrefillVariant> selected = std::nullopt) {
    const PrefillLoad load{tokens, capacity, cus, combine};
    const auto variant = selected ? *selected : model.default_variant(load);
    TORCH_CHECK(compatible_variant(variant, model.preferred(capacity, cus)),
                "WFP4A8 Prefill input layout mismatch");
    TORCH_CHECK(tokens >= 0 && tokens <= capacity && variant != PrefillVariant::Generic,
                "Invalid WFP4A8 Prefill problem");
    TORCH_CHECK(valid_prefill_schedule(rt, model.epr, cus),
                "WFP4A8 Prefill requires two CTAs/CU, D in [0, 240], and paired E/P "
                "within experts/grid bounds (-1/-1 for automatic, 0/0 for full pull)");
    auto schedule = model.defaults(load, variant);
    if (schedule.prepull_experts > model.epr) {
        schedule.prepull_experts = 0;
        schedule.pull_ctas = 0;
    }
    if (rt.num_dispatch_ctas) schedule.dispatch_shards = rt.num_dispatch_ctas;
    if (const auto* extra = std::get_if<Wfp4a8PrefillExtraLaunch>(&rt.extra)) {
        if (extra->prepull_experts != -1) {
            schedule.prepull_experts = extra->prepull_experts;
            schedule.pull_ctas = extra->pull_ctas;
        }
    }
    return {cus * kPrefillCtasPerCu, schedule.dispatch_shards, schedule.prepull_experts,
            schedule.pull_ctas, PrefillTileBase::kTotalWarps, variant};
}

inline int PrefillOptions::checked_ngroup(int ih, int tokens) const {
    // Each L1 tile produces 256 columns after SwiGLU. A group must contain whole tiles.
    const int tiles = ih / 256;
    const int group = l1_ngroup(ih, tokens);
    TORCH_CHECK(group >= 1 && group <= 4, "W4A8_L1_NGROUP must be in [1, 4], got ", group);
    TORCH_CHECK(tiles % group == 0, "W4A8_L1_NGROUP=", group,
                " must divide the number of L1 tiles (", tiles, " for IH=", ih, ")");
    return group;
}

inline int PrefillOptions::checked_grid(int default_grid) const {
    const int blocks = grid.value_or(default_grid);
    TORCH_CHECK(blocks > 0 && blocks <= kPrefillMaxShards,
                "W4A8_GRID must be in [1, ", kPrefillMaxShards,
                "] to fit the per-CTA scratch, got ", blocks);
    return blocks;
}

// Keep the runtime default and registered descriptors identical.
constexpr uint64_t default_prefill_hash(PrefillVariant variant, CombineType combine = CombineType::Bf16) {
    return hash_kernel_descriptor(PrefillTileBase::make_descriptor(variant, combine));
}

enum class PrefillPath { Generic, Specialized };

struct PrefillConfig {
    PrefillPath path = PrefillPath::Generic;
    InputLayout layout = InputLayout::Linear;
    const PrefillModel* model = nullptr;  // Points into the immutable specialization list.
};

// Keep the existing CSV/schema-v2 label at the serialization boundary.
// Both Matrix and Overlap kernels can run on a K8 buffer regardless of this label.
inline int prefill_table_bucket(const PrefillConfig& config, int capacity, int cus) {
    if (!config.model) return 0;
    switch (config.model->preferred(capacity, cus)) {
        case PrefillVariant::LinearM80:     return 512;
        case PrefillVariant::Matrix:        return 1024;
        case PrefillVariant::MatrixOverlap: return 8192;
        case PrefillVariant::Generic:       return 0;
    }
    TORCH_CHECK(false, "Invalid WFP4A8 Prefill variant");
}

inline PrefillConfig select_prefill(PrefillTopology ep, int capacity, int topk, int hidden, int ih,
                                    int cus, const PrefillOptions& options,
                                    const KernelRegistry& registry = KernelRegistry::instance(),
                                    std::optional<bool> specialized = std::nullopt) {
    constexpr auto layout = Wfp4a8PrefillContract::kBLayout;
    TORCH_CHECK(cus == 64 || cus == 72, "WFP4A8 Prefill requires 64 or 72 CUs, got ", cus);

    const auto* model = find_prefill_model(topk, hidden, ih, ep.epr, ep.ranks);
    const auto variant = model && model->accepts_options(options, ih, capacity)
        ? model->preferred(capacity, cus) : PrefillVariant::Generic;
    // Forward reuses the negotiated path. A change of environment cannot
    // silently turn a specialized linear buffer into a generic BF16 one.
    if (specialized) {
        if (!*specialized) return {};
        TORCH_CHECK(variant != PrefillVariant::Generic,
                    "WFP4A8 Prefill settings changed after buffer allocation");
        return {PrefillPath::Specialized, prefill_input_order(variant), model};
    }
    if (variant == PrefillVariant::Generic) return {};

    // BF16 is mandatory for every specialization. Probe it before the caller
    // chooses a return format, and reject the registry's wildcard fallback.
    const auto handle = registry.resolve_by_hash(default_prefill_hash(variant), layout,
                                                 topk, hidden, ih, ep.epr, ep.ranks);
    const auto* meta = registry.get_meta(handle);
    if (!meta || int(meta->nr) != ep.ranks || int(meta->epr) != ep.epr ||
        !cu_mask_matches(meta->supported_cu_mask, cus))
        return {};

    return {PrefillPath::Specialized, prefill_input_order(variant), model};
}

// Generic calls and the explicit native baseline use no per-tactic overrides.
inline bool empty_prefill_launch(const LaunchConfig& rt) {
    if (rt.ctas_per_cu || rt.grid_size || rt.num_dispatch_ctas) return false;
    if (const auto* extra = std::get_if<Wfp4a8PrefillExtraLaunch>(&rt.extra))
        return extra->prepull_experts == -1 && extra->pull_ctas == -1;
    return std::holds_alternative<NoExtraLaunch>(rt.extra);
}

// The all-zero problem key uses the same schedule for all model shapes.
constexpr Bm64Plan generic_prefill_plan(int cus) {
    using Tile = Wfp4a8PrefillW4TileSpec<1>;
    return {cus * static_cast<int>(Tile::kCTAsPerCU), 48, 0, 0, Tile::kTotalWarps, PrefillVariant::Generic};
}

inline void apply_launch_overrides(Bm64Plan& plan, const PrefillOptions& options, int epr) {
    if (!options.has_launch_override()) return;
    plan.grid = options.checked_grid(plan.grid);
    plan.dispatch_shards = options.dispatch_shards.value_or(plan.dispatch_shards);
    TORCH_CHECK(plan.dispatch_shards > 0 && plan.dispatch_shards <= kPrefillMaxShards,
                "W4A8_NDISP must be in [1, ", kPrefillMaxShards, "], got ", plan.dispatch_shards);
    // A split measured for the default grid may exceed a small manual grid.
    if (options.prepull_experts || options.pull_ctas || plan.pull_ctas > plan.grid) {
        plan.prepull_experts = options.prepull_experts.value_or(0);
        plan.pull_ctas = options.pull_ctas.value_or(0);
    }
    TORCH_CHECK(valid_pull_split(plan.prepull_experts, plan.pull_ctas, epr, plan.grid),
                "W4A8_L1_PREPULL_EXPERTS and W4A8_L1_PULL_SMS must both be zero or both be "
                "positive within experts/grid bounds, got E=", plan.prepull_experts, " P=", plan.pull_ctas);
}

}  // namespace deep_gemm::mega::wfp4a8
