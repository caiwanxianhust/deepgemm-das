// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <optional>
#include <tuple>
#include <utility>

#include "mega_moe_registry.h"

namespace deep_gemm::mega::wfp4a8 {

// One uint32_t per expert, rounded to a 256-byte shared memory allocation.
constexpr size_t prefill_smem_bytes(int experts) {
    return (sizeof(uint32_t) * experts + 255) / 256 * 256;
}

struct Bm64Plan {
    int grid;
    int dispatch_shards;
    int prepull_experts;
    int pull_ctas;
    int waves;
    int kernel_bucket;
};

int launch_bf16_return(const MegaMoeTensorArgs& args, const Bm64Plan& plan, int topk,
                       int ngroup, bool packed8, bool cached, hipStream_t stream);

// Wave count and pull width were measured together. A zero wave count
// leaves the existing capacity-based launch policy in control.
struct Wfp4a8Ep8Plan {
    int waves;
    int dispatch_shards;
    int prepull_experts;
    int pull_ctas;
};

constexpr Wfp4a8Ep8Plan wfp4a8_ep8_plan(int num_tokens, int capacity, int num_cus,
                                      bool fp8_return = false) {
    // On 72 CUs we tuned exact-size buffers and the 8192-row preallocation.
    const bool tuned_72 = num_cus == 72 && (capacity == num_tokens || capacity == 8192);
    if (num_cus != 64 && !tuned_72) return {};
    // Only change Pull concurrency for the measured 64-CU FP8 path.
    const bool compressed = fp8_return && num_cus == 64;
    switch (num_tokens) {
        case 256:
            // With the large buffer W8 uses M144 instead of M80. Only
            // the 64-CU device benefits from switching back to W4 here.
            if (capacity == 8192) {
                if (tuned_72) return {8, 4, 2, 12};
                return {4, 8, 2, 24};
            }
            return {8, 4, 6, 6};
        case 512:  return {8, 8, 2, compressed ? 14 : 18};
        case 1024: return {8, 13, 1, compressed ? 12 : 18};
        case 2048: return {8, 26, 1, compressed ? 14 : 20};
        case 4096:
            if (tuned_72 && capacity == 4096) return {8, 24, 1, 22};
            return {8, 26, 1, compressed ? 13 : 20};
        case 8192: return {8, 24, 1, compressed ? 14 : 20};
        default:   return {};
    }
}

constexpr int prefill_input_bucket(int topk, int capacity, int cus) {
    if (wfp4a8_ep8_plan(capacity, capacity, cus).waves != 8) return 0;
    if (topk == 8) return 512;
    switch (capacity) {
        case 256: case 512: return 512;    // M80, linear input
        case 1024: case 2048: return 1024; // K8 input
        case 4096: case 8192: return 8192; // K8 input and split Combine
        default: return 0;
    }
}

constexpr int kPrefillMaxShards = 240;
constexpr int kPrefillCtasPerCu = Wfp4a8PrefillTileSpec<512>::kCTAsPerCU;

inline bool valid_prefill_schedule(const LaunchConfig& rt, int epr, int cus) {
    const int grid = cus * kPrefillCtasPerCu;
    if ((rt.ctas_per_cu && rt.ctas_per_cu != kPrefillCtasPerCu) ||
        (rt.grid_size && rt.grid_size != grid) ||
        rt.num_dispatch_ctas < 0 || rt.num_dispatch_ctas > kPrefillMaxShards) return false;
    if (const auto* extra = std::get_if<Wfp4a8PrefillExtraLaunch>(&rt.extra)) {
        const int e = extra->prepull_experts, p = extra->pull_ctas;
        return (e == -1 && p == -1) || (e == 0 && p == 0) ||
               (e > 0 && e <= epr && p > 0 && p <= grid);
    }
    return std::holds_alternative<NoExtraLaunch>(rt.extra);
}

// The same default is used for offline queries and real launches. The input
// bucket alone cannot distinguish a 4096-row buffer from an 8192-row buffer.
inline Bm64Plan resolve_prefill_plan(int topk, int tokens, int capacity, int cus,
                                    const LaunchConfig& rt) {
    const int grid = cus * kPrefillCtasPerCu;
    const int bucket = prefill_input_bucket(topk, capacity, cus);
    TORCH_CHECK(tokens >= 0 && tokens <= capacity && bucket, "Invalid WFP4A8 Prefill problem");
    TORCH_CHECK(valid_prefill_schedule(rt, topk == 8 ? 32 : 48, cus),
                "WFP4A8 Prefill requires two CTAs/CU, D in [0, 240], and paired E/P "
                "within experts/grid bounds (-1/-1 for automatic, 0/0 for full pull)");
    auto plan = wfp4a8_ep8_plan(tokens, capacity, cus, /*fp8_return=*/true);
    if (!plan.waves) {
        // Small or unmeasured local loads retain the original EP8 policy.
        plan.dispatch_shards = topk == 6 && capacity == 512 && cus == 64 ? 8 : 24;
        if (topk == 8 && tokens >= 256) {
            plan.prepull_experts = 2;
            plan.pull_ctas = grid / (tokens <= 1024 ? 12 : 6);
        }
    }
    if (rt.num_dispatch_ctas) plan.dispatch_shards = rt.num_dispatch_ctas;
    if (const auto* extra = std::get_if<Wfp4a8PrefillExtraLaunch>(&rt.extra)) {
        if (extra->prepull_experts != -1) {
            plan.prepull_experts = extra->prepull_experts;
            plan.pull_ctas = extra->pull_ctas;
        }
    }
    // Even when the mixed-capacity heuristic prefers W4 for BF16 return,
    // FP8 return uses the registered W8 kernel for this fixed input order.
    return {grid, plan.dispatch_shards, plan.prepull_experts, plan.pull_ctas, 8, bucket};
}

// The BF16 path also serves EP4, HIPC and manual inputs. Explicit zeroes
// disable features, so keep them distinct from unset environment variables.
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
        return grid || dispatch_shards || eight_waves || prepull_experts || pull_ctas;
    }

    int l1_ngroup(int ih, int tokens) const {
        const int tiles = (2 * ih) / 512;
        return ngroup.value_or(tiles % 4 == 0 && tokens >= 2048 ? 4 : 1);
    }

    int checked_grid(int cus, int waves) const {
        const int blocks = grid.value_or(cus * (waves == 8 ? kPrefillCtasPerCu : 3));
        TORCH_CHECK(blocks > 0 && blocks <= kPrefillMaxShards,
                    "W4A8_GRID must be in [1, ", kPrefillMaxShards,
                    "] to fit the per-CTA scratch, got ", blocks);
        return blocks;
    }
};

// The BF16 kernel may consume preprocessed K8 rows, but its work partition
// depends on the launch, not the order in which the input was stored.
constexpr int bf16_ep8_bucket(int capacity, int tokens, bool tuned) {
    if (capacity <= 256 || capacity == 512) return 512;
    if (capacity == 1024 || capacity == 2048) return 1024;
    if (tuned && tokens == capacity && (capacity == 4096 || capacity == 8192)) return 8192;
    return 0;
}

// Yields {experts pulled by all CTAs, CTAs that continue pulling}.
inline std::pair<int, int> bf16_ep4_pull(int tokens, int grid, bool w8, bool automatic) {
    if (automatic && tokens < 128) return {16, 4};
    if (tokens == 128) return {16, 18};
    if (tokens <= 192) return {8, 20};
    if (!automatic && w8 && tokens == 256) return {10, 6};

    int pull;
    if (w8) {
        pull = tokens == 2048 ? 16 : 14;
        if (!automatic && tokens == 512) pull = 10;
    } else {
        pull = tokens == 1024 ? 28 : 32;
        if (tokens == 512 || tokens >= 4096) pull = 20;
    }
    return {2, std::min(pull, grid)};
}

constexpr std::pair<int, int> bf16_ep8_pull(int tokens) {
    switch (tokens) {
        case 256:  return {4, 6};
        case 512:
        case 1024: return {2, 14};
        case 2048: return {2, 18};
        case 4096: return {3, 18};
        case 8192: return {2, 22};
        default:   return {0, 0};
    }
}

inline Bm64Plan resolve_bf16_plan(const MegaMoeTensorArgs& args, int topk, int cus,
                                 int ngroup, bool packed8, const PrefillOptions& options) {
    const int tokens = args.num_tokens;
    const int capacity = args.num_max_tokens_per_rank;
    const int epr = args.num_experts_per_rank;
    const bool packed_v41 = packed8 && topk == 6 && epr == 48 && ngroup == 1 && options.cached_control;
    const bool ep4 = packed_v41 && args.num_ranks == 4;
    const bool ep8 = packed_v41 && args.num_ranks == 8;
    const bool can_tune = options.scheduler && args.fast_math;
    const bool automatic = can_tune && !options.has_launch_override();

    // A measured EP8 point fixes the entire schedule, including the pull split.
    if (ep8 && automatic) {
        const auto plan = wfp4a8_ep8_plan(tokens, capacity, cus);
        if (plan.waves) {
            const int bucket = plan.waves == 8 ? bf16_ep8_bucket(capacity, tokens, true) : 0;
            return {options.checked_grid(cus, plan.waves), plan.dispatch_shards,
                    plan.prepull_experts, plan.pull_ctas, plan.waves, bucket};
        }
    }

    // Select the wave count before sizing the grid. EP4 uses local rows,
    // while the EP8 fallback also knows the shared buffer capacity.
    const bool short_w8 = tokens == 1 || tokens == 4;
    const bool auto_ep4 = ep4 && automatic && cus == 64 &&
        (short_w8 || (tokens >= 128 && tokens <= 8192));
    const bool default_ep8 = ep8 && cus == 64 && options.grid.value_or(128) == 128;
    const bool use_d8 = default_ep8 && capacity == 512;
    const int ep8_dispatch = options.dispatch_shards.value_or(use_d8 ? 8 : 24);
    const bool ep8_w8 = default_ep8 && (ep8_dispatch == 24 || (use_d8 && ep8_dispatch == 8));
    const bool auto_w8 = (auto_ep4 && (short_w8 || tokens > 384)) || ep8_w8;
    const bool w8 = can_tune && (ep4 || ep8) && options.eight_waves.value_or(auto_w8);
    const int waves = w8 ? 8 : 4;
    const int grid = options.checked_grid(cus, waves);
    const bool ep8_grid = ep8 && w8 && cus == 64 && grid == 128;
    const int bucket = ep8_grid ? bf16_ep8_bucket(capacity, tokens, false) : 0;

    // Shards are claimed dynamically and may outnumber the CTAs.
    const bool ep4_grid = ep4 && cus == 64 && grid == (w8 ? 128 : 192);
    const bool ep4_policy = ep4 && cus == 64 && (w8 || grid == 192) &&
        (tokens == 512 || tokens == 1024 || tokens == 2048 ||
         ((tokens == 4096 || tokens == 8192) && ep4_grid));
    int default_dispatch = 48;
    if (ep4_policy && tokens == 512) default_dispatch = 16;
    if (ep4_policy && tokens == 1024) default_dispatch = 26;
    if (w8) default_dispatch /= 2;
    const int dispatch = w8 && ep8 ? ep8_dispatch : options.dispatch_shards.value_or(default_dispatch);
    TORCH_CHECK(dispatch > 0 && dispatch <= kPrefillMaxShards,
                "W4A8_NDISP must be in [1, ", kPrefillMaxShards, "], got ", dispatch);

    const bool short_ep4 = can_tune && ep4_grid && dispatch == (w8 ? 24 : 48) &&
        (tokens == 256 || (tokens == 128 && !w8));
    int e = 0, p = 0;
    if (options.prepull_experts || options.pull_ctas) {
        e = options.prepull_experts.value_or(0);
        p = options.pull_ctas.value_or(0);
    } else if (ep8_grid && (dispatch == 24 || (use_d8 && dispatch == 8))) {
        std::tie(e, p) = bf16_ep8_pull(tokens);
    } else if (auto_ep4 || ep4_policy || short_ep4) {
        std::tie(e, p) = bf16_ep4_pull(tokens, grid, w8, auto_ep4);
    } else if (topk != 8 && args.num_ranks == 8 && epr == 48 && ngroup == 3 &&
               grid == 240 && tokens >= 1024 && options.cached_control) {
        e = tokens >= 4096 ? 8 : 16;
        p = tokens >= 4096 ? 16 : 24;
    } else if (topk == 8 && tokens >= 256) {
        e = std::min(2, epr);
        p = std::clamp(grid / (tokens <= 1024 ? 12 : 6), 8, 48);
        p = std::min(p, std::max(1, grid - 1));
    }
    TORCH_CHECK(e >= 0 && p >= 0 && (e == 0) == (p == 0),
                "W4A8_L1_PREPULL_EXPERTS and W4A8_L1_PULL_SMS must both be 0 "
                "or both be > 0, got E=", e, " P=", p);
    TORCH_CHECK(e <= epr, "W4A8_L1_PREPULL_EXPERTS=", e, " exceeds experts per rank (", epr, ")");
    TORCH_CHECK(p <= grid, "W4A8_L1_PULL_SMS=", p, " exceeds grid=", grid);
    return {grid, dispatch, e, p, waves, bucket};
}

}  // namespace deep_gemm::mega::wfp4a8
