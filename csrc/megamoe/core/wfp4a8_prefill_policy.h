// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <iterator>
#include <optional>

#include "mega_moe_contract.h"

namespace deep_gemm::mega::wfp4a8 {

// Explicit zeroes disable features. Keep them distinct from unset overrides.
struct PrefillOptions {
    bool scheduler = false;
    bool cached_control = true;
    std::optional<int> ngroup;
    std::optional<int> grid;
    std::optional<int> dispatch_shards;
    std::optional<int> eight_waves;
    std::optional<int> prepull_experts;
    std::optional<int> pull_ctas;

    bool has_launch_override() const {
        return grid || dispatch_shards || prepull_experts || pull_ctas;
    }

    int checked_ngroup(int ih) const;
    int checked_grid(int default_grid) const;
};

// Only the current W8 implementations require this combination. A manual
// launch override opts out unless W8 was explicitly requested.
inline bool use_w8(const PrefillOptions& options) {
    return options.scheduler && options.cached_control &&
           options.eight_waves.value_or(!options.has_launch_override());
}

// Older shapes allow an explicit group override to request Generic (e.g. NG3).
inline bool accepts_w8_options(const PrefillOptions& options) {
    return use_w8(options) && options.ngroup.value_or(1) == PrefillTileBase::kL1NGroup;
}

struct PrefillSchedule {
    int dispatch_shards;   // Logical work queues, independent of the physical grid.
    int prepull_experts;   // Experts initially pulled by all CTAs.
    int pull_ctas;         // CTAs that continue pulling the remaining experts.
};

// Capacity bounds the buffer. Local token counts select a launch schedule.
struct PrefillLoad {
    int tokens;
    int capacity;
    int cus;
    CombineType combine;
};

constexpr PrefillSchedule full_pull(const PrefillLoad&, PrefillVariant) {
    return {24, 0, 0};
}

constexpr PrefillSchedule v41_ep4(const PrefillLoad& load, PrefillVariant variant) {
    if (load.cus == 64 && load.tokens >= 1024)
        return {load.tokens == 1024 ? 13 : 24, 2, 14};
    return full_pull(load, variant);
}

// Measurements shared by the original EP8 models. A zero D means this
// load was not measured and the calling policy supplies its own fallback.
constexpr PrefillSchedule measured_ep8(const PrefillLoad& load) {
    const auto [tokens, capacity, cus, combine] = load;
    if (cus == 72 && capacity != tokens && capacity != 8192) return {};
    const bool narrow = cus == 64 && combine != CombineType::Bf16;
    switch (tokens) {
        case 256:
            if (capacity != 8192) return {4, 6, 6};
            if (cus == 72) return {4, 2, 12};
            return {8, 2, 24};
        case 512:  return {8, 2, narrow ? 14 : 18};
        case 1024: return {13, 1, narrow ? 12 : 18};
        case 2048: return {26, 1, narrow ? 14 : 20};
        case 4096:
            if (cus == 72 && capacity == 4096) return {24, 1, 22};
            return {26, 1, narrow ? 13 : 20};
        case 8192: return {24, 1, narrow ? 14 : 20};
        default:   return {};
    }
}

// Only the native fallback chooses a schedule using the local token count.
constexpr PrefillVariant v41_ep8_variant(const PrefillLoad& load, PrefillVariant preferred) {
    if (preferred == PrefillVariant::Generic || load.combine == CombineType::Bf16) return preferred;
    if (load.cus == 64 && load.tokens == 2048 && load.capacity > load.tokens) return preferred;
    return load.tokens <= 2048 ? PrefillVariant::Standard : PrefillVariant::Overlap;
}

constexpr PrefillSchedule v41_ep8(const PrefillLoad& load, PrefillVariant variant) {
    const auto [tokens, capacity, cus, combine] = load;
    const auto measured = measured_ep8(load);
    // With spare capacity the 64-CU 2K case keeps Overlap and 14 Pull CTAs.
    if (cus == 64 && tokens == 2048 && capacity > tokens) return measured;
    if (variant != PrefillVariant::Generic) {
        const bool quantized = combine != CombineType::Bf16;
        if (tokens >= 2048 && (quantized || !measured.dispatch_shards)) {
            const bool use_26 = tokens == 2048 || (tokens == 4096 && cus == 64);
            return {use_26 ? 26 : 24, 1, quantized ? 11 : 20};
        }
        if (!measured.dispatch_shards && (tokens == 1024 || tokens == 512))
            return {tokens == 1024 ? 13 : 8, tokens == 1024 ? 1 : 2, 18};
    }
    if (measured.dispatch_shards) return measured;
    return {capacity == 512 && cus == 64 ? 8 : 24, 0, 0};
}

constexpr PrefillSchedule dspark_ep8(const PrefillLoad& load, PrefillVariant variant) {
    const auto measured = measured_ep8(load);
    return measured.dispatch_shards ? measured : full_pull(load, variant);
}

constexpr PrefillSchedule v42_ep8(const PrefillLoad& load, PrefillVariant variant) {
    const auto measured = measured_ep8(load);
    if (measured.dispatch_shards) return measured;
    if (load.tokens < 256) return full_pull(load, variant);
    const int grid = load.cus * PrefillTileBase::kCTAsPerCU;
    return {24, 2, grid / (load.tokens <= 1024 ? 12 : 6)};
}

// ReturnRow packs the rank into the low three bits of an aligned byte
// offset. Bound the whole peer allocation before the return format is known.
template <typename Problem>
constexpr bool fits_return_rows(int capacity) {
    constexpr auto row = std::max(CombineLayout<CombineType::Fp8, Problem::kHidden>::kRowBytes,
                                  CombineLayout<CombineType::Int8, Problem::kHidden>::kRowBytes);
    return capacity > 0 && uint64_t(capacity) <= UINT32_MAX / row / Problem::kTopK;
}

constexpr bool standard_capacity(int capacity) {
    return capacity >= 256 && capacity <= 8192 && (capacity & (capacity - 1)) == 0;
}

enum class PrefillSchedules { StandardOnly, WithOverlap };

using OptionsFn = bool (*)(const PrefillOptions&);
using VariantFn = PrefillVariant (*)(const PrefillLoad&, PrefillVariant);
using ScheduleFn = PrefillSchedule (*)(const PrefillLoad&, PrefillVariant);

struct PrefillModel {
    int topk, hidden, ih, epr, ranks;
    PrefillSchedules schedules;
    bool (*accepts_capacity)(int);
    OptionsFn accepts_options;
    ScheduleFn defaults;
    uint32_t cu_mask;
    VariantFn select_variant;

    PrefillVariant default_variant(const PrefillLoad& load) const {
        const auto v = preferred(load.capacity, load.cus);
        return select_variant ? select_variant(load, v) : v;
    }

    PrefillVariant preferred(int capacity, int cus) const {
        if (!cu_mask_matches(cu_mask, cus) || !accepts_capacity(capacity))
            return PrefillVariant::Generic;
        return schedules == PrefillSchedules::WithOverlap && capacity > 2048
            ? PrefillVariant::Overlap : PrefillVariant::Standard;
    }

    bool supports(PrefillVariant variant, int capacity, int cus) const {
        if (preferred(capacity, cus) == PrefillVariant::Generic) return false;
        return variant == PrefillVariant::Standard ||
               (variant == PrefillVariant::Overlap && schedules == PrefillSchedules::WithOverlap);
    }
};

using V41EP8    = ProblemSpec<6, 5120, 2304, 48, 8>;
using V41EP4    = ProblemSpec<6, 5120, 2304, 96, 4>;
using E192EP4   = ProblemSpec<6, 5120, 2304, 48, 4>;
using DSparkEP8 = ProblemSpec<3, 5120, 2304, 48, 8>;
using V42EP8    = ProblemSpec<8, 6144, 2048, 32, 8>;

template <typename P>
constexpr PrefillModel prefill_model(PrefillSchedules schedules, bool (*capacity)(int),
                                     OptionsFn accepts_options, ScheduleFn defaults = full_pull,
                                     uint32_t cu_mask = kCuMask64Or72, VariantFn variant = nullptr) {
    static_assert(P::kNR && P::kTopK && P::kHidden && P::kIH, "A specialization needs a complete problem");
    return {P::kTopK, P::kHidden, P::kIH, P::kEPR, P::kNR, schedules, capacity, accepts_options,
            defaults, cu_mask, variant};
}

// Registration and runtime lookup share this ordered list. Each entry
// expands to all three return formats. Unlisted problems use Generic.
inline constexpr PrefillModel kPrefillModels[] = {
    prefill_model<V41EP8>(PrefillSchedules::WithOverlap, fits_return_rows<V41EP8>, accepts_w8_options,
                          v41_ep8, kCuMask64Or72, v41_ep8_variant),
    prefill_model<V41EP4>(PrefillSchedules::WithOverlap, fits_return_rows<V41EP4>, accepts_w8_options, v41_ep4),
    prefill_model<E192EP4>(PrefillSchedules::WithOverlap, fits_return_rows<E192EP4>, accepts_w8_options, v41_ep4),
    prefill_model<DSparkEP8>(PrefillSchedules::WithOverlap, standard_capacity, accepts_w8_options, dspark_ep8),
    // V4.2 fixes NG1. A conflicting override must not silently force Generic.
    prefill_model<V42EP8>(PrefillSchedules::StandardOnly, fits_return_rows<V42EP8>, use_w8, v42_ep8),
};

constexpr const PrefillModel* find_prefill_model(int topk, int hidden, int ih, int epr, int ranks) {
    for (const auto& model : kPrefillModels) {
        if (model.topk == topk && model.hidden == hidden && model.ih == ih &&
            model.epr == epr && model.ranks == ranks) return &model;
    }
    return nullptr;
}

static_assert([] {
    for (const auto& m : kPrefillModels)
        if (find_prefill_model(m.topk, m.hidden, m.ih, m.epr, m.ranks) != &m) return false;
    return true;
}(), "Duplicate WFP4A8 Prefill model");

}  // namespace deep_gemm::mega::wfp4a8
