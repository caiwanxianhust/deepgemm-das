// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// MegaMoE scheduler for HCU gfx938 (64-lane wavefront).
// Ported from SM90 scheduler/mega_moe.cuh, with 32-lane intrinsics
// replaced by DeepEP-style 64-lane warp_reduce.

#include <cstdint>
#include <hip/hip_runtime.h>
#include "params_wfp4a8.h"
#include "workspace_wfp4a8.cuh"
#include "warp_reduce_wfp4a8.cuh"
#include "comm_wfp4a8.cuh"
#include "runtime_experiment_flags.cuh"

namespace deep_gemm::mega::wfp4a8 {

template <bool kTuneV41 = false>
__host__ __device__ constexpr uint32_t wfp4a8_ten_count(uint32_t rows) {
    if constexpr (kTuneV41) return 0u;
    const uint32_t n = (rows + 159u) / 160u;
    return rows > 128u * n ? n : 0u;
}

// Q full 128-row tiles and R in [1,128], even for multiples of 128.
// Merge only when ceil(R/16) preceding tiles are available. The scheduler
// already handles R<=16. This computation also covers zero-row experts.
__host__ __device__ constexpr uint32_t wfp4a8_fold_width(uint32_t rows) {
    const uint32_t last = rows == 0 ? 0u : rows - 1u;
    const uint32_t q = last >> 7;
    const uint32_t d = ((last & 127u) >> 4) + 1u;
    return d >= 2u && d <= q ? d : 0u;
}

// 'm' is in logical M64 units. All unaffected full and partial tiles
// retain their original addresses. A skipped ticket never computes a pointer.
struct Wfp4a8FoldTile {
    uint32_t valid;
    uint32_t bias;
};
template <bool kTuneV41 = false>
__host__ __device__ constexpr Wfp4a8FoldTile wfp4a8_fold_tile(
        uint32_t rows, uint32_t m, uint32_t valid) {
    if constexpr (kTuneV41) {
        if (rows == 0) return {0u, 0u};
        const uint32_t q = (rows - 1u) >> 7;
        const uint32_t d = ((rows - 1u) >> 4 & 7u) + 1u;
        const uint32_t tile = m >> 1;
        // The final 1..128 rows need d extra M16 panels. If q full
        // tiles can absorb them, widen the last d tiles to M144 and
        // skip the tail ticket. Bias counts extra rows before this tile.
        const uint32_t left = d <= q ? q - d : q;
        const bool wide = tile >= left && tile < q;
        const uint32_t bias = wide ? ((tile - left) << 4) : 0u;
        const uint32_t start = (tile << 7) + bias;
        const uint32_t width = wide ? 144u : 128u;
        const bool skip = tile > q || (tile == q && d <= q);
        const uint32_t len = rows - start;
        return {skip ? 0u : (len < width ? len : width), bias};
    }
    const uint32_t wide = wfp4a8_ten_count<kTuneV41>(rows);
    if (wide) {
        // All 128-row tiles start at multiples of 64. Then 160-row
        // tiles may start at row 0 or 32 of a physical block. Last,
        // the 144-row tiles may also start at row 16 or 48 of a block.
        const uint32_t j = m >> 1;
        const uint32_t extra = (rows - 128u * wide + 15u) >> 4;
        const uint32_t tens = extra > wide ? extra - wide : 0u;
        const uint32_t small = wide + tens - extra;
        const uint32_t full = small + tens;
        const uint32_t prefix = (j < small ? small : j) - small;
        const uint32_t bias = (prefix + (prefix < tens ? prefix : tens)) << 4;
        const uint32_t span = j < small ? 128u : j < full ? 160u : 144u;
        const uint32_t remaining = rows - (j * 128u + bias);
        return {remaining < span ? remaining : span, bias};
    }
    const uint32_t d = wfp4a8_fold_width(rows);
    if (d == 0u)
        return {valid, 0u};
    const uint32_t q = (rows - 1u) >> 7;
    const uint32_t tile = m >> 1;
    if (tile >= q)
        return {0u, 0u};
    if (tile < q - d)
        return {valid, 0u};
    const uint32_t bias = (tile - (q - d)) * 16u;
    const uint32_t left = rows - (tile * 128u + bias);
    return {left < 144u ? left : 144u, bias};
}


template <uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
          uint32_t L1_SHAPE_N, uint32_t L1_SHAPE_K,
          uint32_t L2_SHAPE_N, uint32_t L2_SHAPE_K,
          uint32_t kExpertsPerLaneCap,
          uint32_t kL1NGroup, bool kShareSchedulerTables,
          uint32_t kPairedRows = 0, bool kL2LargeMFirst = false, bool kFoldTickets = false,
          bool kTuneV41 = false>
struct MegaMoEScheduler {
    // Use the same row limit for ticket counts, valid_m and Pull layout.
    static constexpr uint32_t kPairedMBlocks = kPairedRows / BLOCK_M;
    static constexpr uint32_t kMergedTailRows = kPairedRows % BLOCK_M;
    static constexpr bool kPairPreemptM = kPairedMBlocks != 0;
    // Compile-time constants from shapes
    static constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
    static constexpr uint32_t kNumL2BlockNs = L2_SHAPE_N / BLOCK_N;
    // KA-W4A8-L1-NGROUP: L1 的 N 方向工作单元数。kL1NGroup = 3 时一个单元是
    // 同一 (专家, m) 的连续 3 个 n_blk（一个 768 列量化组），L2 仍是 kNumL2BlockNs。
    static constexpr uint32_t kNumL1TileNs = kNumL1BlockNs / kL1NGroup;

    static_assert(L1_SHAPE_N % BLOCK_N == 0, "Invalid shape");
    static_assert(L2_SHAPE_N % BLOCK_N == 0, "Invalid shape");
    static_assert(L1_SHAPE_K % BLOCK_K == 0, "Invalid shape");
    static_assert(L2_SHAPE_K % BLOCK_K == 0, "Invalid shape");
    static_assert(kNumL1BlockNs % kL1NGroup == 0,
                  "KA-W4A8-L1-NGROUP: L1 N tiles must split into whole groups");

    const HCUMegaMoeWorkspace& workspace;

    // Per-lane cached token counts stored in shared memory to reduce VGPR pressure.
    // smem_expert_counts[lane_id * kExpertsPerLaneCap + i] holds
    // expert (i * 64 + lane_id)'s count.
    uint32_t* smem_expert_counts;  // [kWarpSize * kExpertsPerLaneCap] in shared memory
#if DG_W4A8_SCHED_OPT
    // The BM64 scheduler has one or two expert entries per lane.
    static constexpr bool kUsePrefixScheduler =
        BLOCK_M == 64 && kExpertsPerLaneCap >= 1 && kExpertsPerLaneCap <= 2;
    static_assert(!kShareSchedulerTables || kUsePrefixScheduler,
                  "CTA-shared scheduler tables require the BM64 prefix scheduler");
    static_assert(!kPairPreemptM || (kUsePrefixScheduler && kShareSchedulerTables),
                  "paired M tickets require the CTA-shared BM64 prefix scheduler");
    static_assert(!kL2LargeMFirst || kPairPreemptM, "large-M L2 ordering uses paired M tickets");
    static constexpr uint32_t kPrefixEntries = 64 * kExpertsPerLaneCap + 1;
    static constexpr uint32_t kL2LargePrefix = 2 * kPrefixEntries;
    static constexpr uint32_t kL2SmallPrefix = 3 * kPrefixEntries;

    __device__ uint32_t l2_prefix_value(uint32_t base, uint32_t expert) const {
        return __builtin_amdgcn_readfirstlane(smem_m_prefix[base + expert]);
    }

    static __host__ __device__ constexpr bool small_last_m(uint32_t rows, uint32_t pairs) {
        return pairs != 0 && rows - (pairs - 1) * 2 * BLOCK_M <= BLOCK_M + 16;
    }
    uint32_t* smem_m_prefix = nullptr;

    __device__ uint32_t prefix_value(uint32_t i) const {
        return __builtin_amdgcn_readfirstlane(smem_m_prefix[i]);
    }

    __device__ uint32_t ticket_prefix_value(uint32_t i) const {
        if constexpr (kPairPreemptM)
            return __builtin_amdgcn_readfirstlane(smem_m_prefix[kPrefixEntries + i]);
        return prefix_value(i);
    }

    // Upper bound skips empty experts even when adjacent prefixes coincide.
    // The ticket prefix counts paired units only when enabled. All workspace
    // offsets still come from the original physical M64 prefix.
    template <bool kUseL2Order = false>
    __device__ bool claim_prefix(uint32_t ticket, uint32_t begin, uint32_t ns,
                                 uint32_t& expert, uint32_t& m, uint32_t& n,
                                 uint32_t l2_prefix = 0, bool last_m_only = false) {
        auto work_prefix = [&](uint32_t e) {
            if constexpr (kUseL2Order)
                return l2_prefix_value(l2_prefix, e);
            else
                return ticket_prefix_value(e);
        };
        const uint32_t epr = get_num_experts_per_rank();
        // A wave can search one upper bound per lane. Wider expert
        // tables use the prefix search below, even on the same device kernel.
        if constexpr (kTuneV41 && kFoldTickets && !kUseL2Order) {
            if (!begin && epr <= kWarpSize) {
                uint32_t lane;
                asm volatile("v_mbcnt_lo_u32_b32 %0, -1, 0\n\t"
                             "v_mbcnt_hi_u32_b32 %0, -1, %0" : "=v"(lane));
                const uint32_t count = smem_m_prefix[kPrefixEntries + lane + 1u];
                const uint32_t before = smem_m_prefix[kPrefixEntries + lane];
                const uint32_t pool = smem_m_prefix[lane];
                const uint32_t rows = smem_expert_counts[lane * kExpertsPerLaneCap];
                // Each lane holds an exclusive ticket bound. Count
                // ranges ending at or before this ticket to select its expert.
                const uint32_t who = __popcll(__ballot(count * ns <= ticket));
                if (who == 64u) return false;
                const uint32_t base = __builtin_amdgcn_readlane(before, who);
                const uint32_t size = __builtin_amdgcn_readlane(count, who) - base;
                const uint32_t rel = ticket - base * ns;
                // Each N panel owns size M tiles. Count whole panels
                // before rel and convert the remainder to logical M64 units.
                n = __popcll(__ballot((lane + 1u) * size <= rel));
                m = (rel - n * size) * kPairedMBlocks;
                expert = who;
                current_local_expert_idx = who;
                current_num_tokens = __builtin_amdgcn_readlane(rows, who);
                current_pool_block_offset = __builtin_amdgcn_readlane(pool, who);
                m_block_idx = m;
                n_block_idx = n;
                return true;
            }
        }
        const uint32_t start = work_prefix(begin);
        if (ticket >= (work_prefix(epr)-start)*ns) return false;
        const uint32_t target = __builtin_amdgcn_readfirstlane(ticket/ns + start);
        uint32_t lo=begin, hi=epr;
        while (lo<hi) {
            const uint32_t mid=(lo+hi)/2;
            if (work_prefix(mid+1)<=target) lo=mid+1;
            else hi=mid;
        }
        expert=lo;
        const uint32_t base=work_prefix(expert);
        const uint32_t num_m=work_prefix(expert+1)-base;
        const uint32_t local=ticket-(base-start)*ns;
        n=local/num_m;
        uint32_t unit_m = local - n * num_m;
        if constexpr (kUseL2Order) {
            if (last_m_only)
                unit_m = ticket_prefix_value(expert + 1) - ticket_prefix_value(expert) - 1;
        }
        m = kPairPreemptM ? unit_m * kPairedMBlocks : unit_m;
        current_local_expert_idx=expert;
        current_num_tokens=get_num_tokens(expert);
        current_pool_block_offset = kPairPreemptM ? prefix_value(expert) : base;
        m_block_idx=m;n_block_idx=n;
        return true;
    }
#else
    static_assert(!kPairPreemptM, "paired M tickets require DG_W4A8_SCHED_OPT=1");
#endif

    uint32_t current_local_expert_idx = 0;
    uint32_t current_num_tokens = 0;
    uint32_t current_pool_block_offset = 0;
    uint32_t m_block_idx = 0;
    uint32_t n_block_idx = 0;

    // Static instances keep compile-time divisors. A zero-shape instance
    // gets the actual N tile counts once, before it starts claiming work.
    const uint32_t l1_tiles, l2_tiles;

    __device__ MegaMoEScheduler(const HCUMegaMoeWorkspace& ws, uint32_t* counts,
                               uint32_t l1 = kNumL1TileNs, uint32_t l2 = kNumL2BlockNs)
        : workspace(ws), smem_expert_counts(counts),
          l1_tiles(kNumL1TileNs ? kNumL1TileNs : l1), l2_tiles(kNumL2BlockNs ? kNumL2BlockNs : l2) {}

    __device__ uint32_t get_stored_expert_count(uint32_t i) const {
        return smem_expert_counts[lane_id() * kExpertsPerLaneCap + i];
    }
    __device__ void set_stored_expert_count(uint32_t i, uint32_t val) {
        smem_expert_counts[lane_id() * kExpertsPerLaneCap + i] = val;
    }

    // Accessors for uniform values read from workspace
    __device__ uint32_t get_num_experts_per_rank() const { return workspace.num_experts_per_rank; }
    __device__ uint32_t get_num_experts_per_lane() const {
        return (workspace.num_experts_per_rank + 63) / 64;
    }

    __device__ uint32_t get_num_tokens(const uint32_t expert_idx) const {
        // fetch_expert_recv_count() publishes the table to every wave.
        // The layout is [lane][expert / 64] for all W8 callers.
        if constexpr (kPairedMBlocks == 2 && !kL2LargeMFirst && kShareSchedulerTables)
            return smem_expert_counts[(expert_idx & 63u) * kExpertsPerLaneCap + (expert_idx >> 6)];
        uint32_t valid_value = 0;
        const uint32_t epl = get_num_experts_per_lane();
        #pragma unroll
        for (uint32_t i = 0; i < kExpertsPerLaneCap; ++i) {
            if (i >= epl) break;
            if (expert_idx == i * 64 + lane_id())
                valid_value = get_stored_expert_count(i);
        }
        // Broadcast from the lane that holds the value
        return shfl_sync(valid_value, expert_idx % 64);
    }

    __device__ uint32_t get_pool_block_offset(const uint32_t expert_idx) {
#if DG_W4A8_SCHED_OPT
        if constexpr (kUsePrefixScheduler)
            return prefix_value(expert_idx);
#endif
        uint32_t num_blocks = 0;
        const uint32_t epl = get_num_experts_per_lane();
        #pragma unroll
        for (uint32_t i = 0; i < kExpertsPerLaneCap; ++i) {
            if (i >= epl) break;
            if (i * 64 + lane_id() < expert_idx)
                num_blocks += ceil_div_u32(get_stored_expert_count(i), BLOCK_M);
        }
        return warp_reduce_sum(num_blocks);
    }

    __device__ void set_expert_idx(const uint32_t expert_idx) {
        current_local_expert_idx = expert_idx;
        current_num_tokens = get_num_tokens(expert_idx);
        current_pool_block_offset = get_pool_block_offset(expert_idx);
    }

    __device__ uint32_t get_current_pool_block_offset() const {
        return current_pool_block_offset;
    }

    __device__ uint32_t get_valid_m() const {
        return constexpr_min(current_num_tokens - m_block_idx * BLOCK_M, BLOCK_M);
    }

    template <uint32_t TailRows = 0>
    __device__ uint32_t get_valid_paired_m() const {
        static_assert(kPairPreemptM, "valid paired rows require a paired ticket");
        static_assert(TailRows <= BLOCK_M, "a paired tile can merge at most one physical tail");
        constexpr uint32_t kPairRows = kPairedMBlocks * BLOCK_M;
        const uint32_t remaining = current_num_tokens - m_block_idx * BLOCK_M;
        if constexpr (TailRows != 0) {
            // The preceding full pair covers this final short ticket.
            if (m_block_idx >= kPairedMBlocks && remaining <= TailRows)
                return 0;
            if (remaining <= kPairRows + TailRows)
                return remaining;
        }
        return constexpr_min(remaining, kPairRows);
    }

    // Both GEMMs consume the same physical rows. Ticket masks still use
    // the logical M64 block, independent of the folded row displacement.
    struct MTile {
        uint32_t valid, bias, expert_rows;
    };

    __device__ __forceinline__ MTile resolve_m_tile(uint32_t m_blk) const {
        const uint32_t valid = [&] {
            if constexpr (kPairPreemptM)
                return __builtin_amdgcn_readfirstlane(get_valid_paired_m<kMergedTailRows>());
            else
                return get_valid_m();
        }();
        if constexpr (kFoldTickets) {
            const uint32_t rows = __builtin_amdgcn_readfirstlane(current_num_tokens);
            const auto tile = wfp4a8_fold_tile<kTuneV41>(rows, m_blk, valid);
            return {tile.valid, tile.bias, rows};
        }
        return {valid, 0, 0};
    }

    __device__ __forceinline__ void build_expert_recv_count() {
        const uint32_t epr = get_num_experts_per_rank();
        const uint32_t epl = get_num_experts_per_lane();
        // Each lane caches experts at indices (i * 64 + lane_id)
        #pragma unroll
        for (uint32_t i = 0; i < kExpertsPerLaneCap; ++i) {
            if (i >= epl) break;
            const auto expert_idx = i * 64 + lane_id();
            uint64_t value = 0;
            if (expert_idx < epr) {
                // The leader published all sums before pull_ready. No late
                // CTA can race with a writer or a cleanup during this epoch.
                value = *workspace.get_expert_recv_count_sum_ptr(expert_idx);
            }
            set_stored_expert_count(i, static_cast<uint32_t>(value));
        }
        syncwarp();
#if DG_W4A8_SCHED_OPT
        if constexpr (kUsePrefixScheduler) {
            const uint32_t lane = lane_id();
            if (lane == 0) {
                smem_m_prefix[0] = 0;
                if constexpr (kPairPreemptM)
                    smem_m_prefix[kPrefixEntries] = 0;
                if constexpr (kL2LargeMFirst) {
                    smem_m_prefix[kL2LargePrefix] = 0;
                    smem_m_prefix[kL2SmallPrefix] = 0;
                }
            }
            uint32_t carry = 0;
            uint32_t pair_carry = 0;
            uint32_t large_carry = 0;
            uint32_t small_carry = 0;
            #pragma unroll
            for (uint32_t i = 0; i < kExpertsPerLaneCap; ++i) {
                const uint32_t e = i * 64 + lane;
                const uint32_t rows = e < epr ? get_stored_expert_count(i) : 0;
                uint32_t inclusive = ceil_div_u32(rows, BLOCK_M);
                uint32_t pair_inclusive = 0;
                if constexpr (kPairPreemptM) {
                    pair_inclusive = ceil_div_u32(inclusive, kPairedMBlocks);
                    constexpr uint32_t kPairRows = kPairedMBlocks * BLOCK_M;
                    const uint32_t remainder = rows % kPairRows;
                    const bool merged_tail = rows > kPairRows && remainder > 0 &&
                                             remainder <= kMergedTailRows;
                    pair_inclusive -= static_cast<uint32_t>(merged_tail);
                    if constexpr (kFoldTickets) {
                        static_assert(kPairRows == 128 && !kL2LargeMFirst && kMergedTailRows == 16);
                        pair_inclusive -= static_cast<uint32_t>(wfp4a8_fold_width(rows) != 0u);
                        const uint32_t wide = wfp4a8_ten_count<kTuneV41>(rows);
                        if (wide) pair_inclusive = wide;
                    }
                }
                uint32_t small_inclusive = 0;
                uint32_t large_inclusive = 0;
                if constexpr (kL2LargeMFirst) {
                    small_inclusive = small_last_m(rows, pair_inclusive) ? 1u : 0u;
                    large_inclusive = pair_inclusive - small_inclusive;
                }
                #pragma unroll
                for (uint32_t delta = 1; delta < 64; delta <<= 1) {
                    const uint32_t prev = __shfl_up(inclusive, delta, 64);
                    if (lane >= delta) inclusive += prev;
                    if constexpr (kPairPreemptM) {
                        const uint32_t prev_pair = __shfl_up(pair_inclusive, delta, 64);
                        if (lane >= delta) pair_inclusive += prev_pair;
                    }
                    if constexpr (kL2LargeMFirst) {
                        const uint32_t prev_large = __shfl_up(large_inclusive, delta, 64);
                        const uint32_t prev_small = __shfl_up(small_inclusive, delta, 64);
                        if (lane >= delta) {
                            large_inclusive += prev_large;
                            small_inclusive += prev_small;
                        }
                    }
                }
                smem_m_prefix[e + 1] = carry + inclusive;
                carry += shfl_sync(inclusive, 63);
                if constexpr (kPairPreemptM) {
                    smem_m_prefix[kPrefixEntries + e + 1] = pair_carry + pair_inclusive;
                    pair_carry += shfl_sync(pair_inclusive, 63);
                }
                if constexpr (kL2LargeMFirst) {
                    smem_m_prefix[kL2LargePrefix + e + 1] = large_carry + large_inclusive;
                    smem_m_prefix[kL2SmallPrefix + e + 1] = small_carry + small_inclusive;
                    large_carry += shfl_sync(large_inclusive, 63);
                    small_carry += shfl_sync(small_inclusive, 63);
                }
            }
            syncwarp();
        }
#endif
    }

    // CTA collective when the count and prefix tables are shared by all waves.
    __device__ void fetch_expert_recv_count() {
#if DG_W4A8_SCHED_OPT
        if constexpr (kUsePrefixScheduler) {
            constexpr uint32_t kTableRows = kL2LargeMFirst ? 4 : (kPairPreemptM ? 2 : 1);
            constexpr uint32_t kTableEntries = kPrefixEntries * kTableRows;
            __shared__ uint32_t m_prefix[kShareSchedulerTables ? 1 : 4][kTableEntries];
            smem_m_prefix = m_prefix[kShareSchedulerTables ? 0 : threadIdx.x / kWarpSize];
        }
#endif
        if (!kShareSchedulerTables || threadIdx.x < kWarpSize) {
            build_expert_recv_count();
        }
        if constexpr (kShareSchedulerTables) {
            __syncthreads();
        }

        // Only the printing lane participates here, so use a direct lookup
        // for the CTA-shared table instead of a wave shuffle.
#if DG_MEGAMOE_DBUG
        if (lane_id() == 0 && blockIdx.x == 0 && (!kShareSchedulerTables || threadIdx.x == 0)) {
            for (uint32_t e = 0; e < get_num_experts_per_rank(); ++e) {
                const uint32_t cnt = kShareSchedulerTables
                    ? smem_expert_counts[(e % kWarpSize) * kExpertsPerLaneCap + e / kWarpSize]
                    : get_num_tokens(e);
                DG_DBUG_PRINTF("[DBUG] SCHED blk=%d expert[%u] recv_count=%u\n",
                       blockIdx.x, e, cnt);
            }
        }
#endif
    }

    // Each wave claims consecutive rows of this expert range. Tickets count
    // real rows within the segment. Pool offsets still count physical M64
    // blocks from expert zero, including padding at every expert boundary.
    template <bool PairClaim = false, typename Func>
    __device__ void for_each_pulled_token(uint32_t expert_begin, uint32_t expert_end,
                                          uint32_t* pull_next, Func&& func) {
        // A V4.1 pair claims consecutive positions in the flattened
        // segment. Only the final claim can be short. Pool rows
        // still skip padding at every expert boundary.
        constexpr uint32_t kPullChunk = kPairPreemptM ? (PairClaim ? 2 : 1) : 4;
        uint32_t rows = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kExpertsPerLaneCap; ++i) {
            const uint32_t e = i * kWarpSize + lane_id();
            if (e >= expert_begin && e < expert_end)
                rows += get_stored_expert_count(i);
        }
        const uint32_t total = __builtin_amdgcn_readfirstlane(warp_reduce_sum(rows));
        if (total == 0) return;

        uint32_t expert_pool_block_offset = get_pool_block_offset(expert_begin);
        uint32_t current_expert_idx = expert_begin;
        uint32_t expert_start_idx = 0;
        uint32_t expert_end_idx = get_num_tokens(current_expert_idx);
        uint32_t token_idx = 0, chunk_end = 0;
        while (true) {
            if (token_idx == chunk_end) {
                uint32_t first = 0;
                if (lane_id() == 0)
                    first = __hip_atomic_fetch_add(pull_next, kPullChunk,
                                                   __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                token_idx = __builtin_amdgcn_readfirstlane(first);
                if (token_idx >= total) return;
                chunk_end = constexpr_min(token_idx + kPullChunk, total);
            }
            // A wave's claims are monotonic even when other waves interleave.
            // Advance through empty experts and any chunks claimed elsewhere.
            while (token_idx >= expert_end_idx) {
                expert_pool_block_offset += ceil_div_u32(expert_end_idx - expert_start_idx, BLOCK_M);
                expert_start_idx = expert_end_idx;
                expert_end_idx += get_num_tokens(++current_expert_idx);
            }
            const uint32_t token_idx_in_expert = token_idx - expert_start_idx;
            const uint32_t pool_token_idx = expert_pool_block_offset * BLOCK_M + token_idx_in_expert;
            const uint32_t pool_block_idx = expert_pool_block_offset + token_idx_in_expert / BLOCK_M;
            func(current_expert_idx, token_idx_in_expert, pool_token_idx, pool_block_idx,
                 expert_end_idx - expert_start_idx);
            ++token_idx;
        }
    }

    // Total L1 work units over every expert, each worth l1_tiles tiles
    // (kL1NGroup n_blk collapsed into one 256/768-column quant group).
    // All lanes of the calling wave must enter. KA-W4A8-FULL-PREEMPT
    __device__ uint32_t l1_preempt_tile_count() {
#if DG_W4A8_SCHED_OPT
        if constexpr (kUsePrefixScheduler)
            return ticket_prefix_value(get_num_experts_per_rank()) * l1_tiles;
#endif
        uint32_t total = 0;
        const uint32_t epr = get_num_experts_per_rank();
        for (uint32_t e = 0; e < epr; ++e) {
            const uint32_t num_m = ceil_div_u32(get_num_tokens(e), BLOCK_M);
            total += num_m * l1_tiles;
        }
        return total;
    }

    // Map a global L1 ticket onto (expert, m, n_grp) and point this scheduler
    // at it. Ticket 0 is the first work unit of expert 0. Same (n, m) order
    // as the static L1 walk, so the GEMM/body caller is unchanged.
    __device__ bool claim_l1_preempt_tile(uint32_t ticket,
                                          uint32_t& expert, uint32_t& m, uint32_t& n) {
#if DG_W4A8_SCHED_OPT
        if constexpr (kUsePrefixScheduler)
            return claim_prefix(ticket,0,l1_tiles,expert,m,n);
#endif
        uint32_t left = ticket;
        const uint32_t epr = get_num_experts_per_rank();
        for (uint32_t e = 0; e < epr; ++e) {
            const uint32_t num_m = ceil_div_u32(get_num_tokens(e), BLOCK_M);
            const uint32_t tiles = num_m * l1_tiles;
            if (left < tiles) {
                n = left / num_m;
                m = left - n * num_m;
                expert = e;
                set_expert_idx(e);
                m_block_idx = m;
                n_block_idx = n;
                return true;
            }
            left -= tiles;
        }
        return false;
    }

    // Tile count of experts [preempt_from, epr). All lanes of the calling
    // wave must enter. KA-W4A8-L2-PREEMPT
    __device__ uint32_t l2_preempt_tile_count(uint32_t preempt_from) {
#if DG_W4A8_SCHED_OPT
        if constexpr (kUsePrefixScheduler)
            return (ticket_prefix_value(get_num_experts_per_rank()) -
                    ticket_prefix_value(preempt_from)) * l2_tiles;
#endif
        uint32_t total = 0;
        const uint32_t epr = get_num_experts_per_rank();
        for (uint32_t e = preempt_from; e < epr; ++e) {
            const uint32_t num_m = ceil_div_u32(get_num_tokens(e), BLOCK_M);
            total += num_m * l2_tiles;
        }
        return total;
    }

#if DG_W4A8_SCHED_OPT
    // Split the N axis globally. Within a segment keep the same expert
    // order as the up projection, including each expert's short last tile.
    template <uint32_t FirstN>
    __device__ bool claim_l2_segmented_tile(uint32_t ticket, uint32_t first_count,
                                            uint32_t& expert, uint32_t& m, uint32_t& n) {
        static_assert(kPairPreemptM && FirstN > 0 && FirstN < kNumL2BlockNs);
        const bool front = ticket < first_count;
        const uint32_t ns = front ? FirstN : kNumL2BlockNs - FirstN;
        const uint32_t local = front ? ticket : ticket - first_count;
        if (!claim_prefix(local, 0, ns, expert, m, n))
            return false;
        if (!front) n += FirstN;
        n_block_idx = n;
        return true;
    }

#endif

    // Map a tail ticket onto (expert, m, n) and point this scheduler at it.
    // Ticket 0 is the first tile of preempt_from. Same (n, m) order as the
    // static walk. Returns false when the ticket is past the tail.
    __device__ bool claim_l2_preempt_tile(uint32_t ticket, uint32_t preempt_from,
                                          uint32_t& expert, uint32_t& m, uint32_t& n) {
#if DG_W4A8_SCHED_OPT
        if constexpr (kL2LargeMFirst) {
            const uint32_t epr = get_num_experts_per_rank();
            if (preempt_from >= epr) return false;
            const uint32_t large_tickets = (l2_prefix_value(kL2LargePrefix, epr) -
                l2_prefix_value(kL2LargePrefix, preempt_from)) * l2_tiles;
            const bool small = ticket >= large_tickets;
            return claim_prefix<true>(small ? ticket - large_tickets : ticket,
                preempt_from, l2_tiles, expert, m, n,
                small ? kL2SmallPrefix : kL2LargePrefix, small);
        }
        if constexpr (kUsePrefixScheduler)
            return claim_prefix(ticket,preempt_from,l2_tiles,expert,m,n);
#endif
        uint32_t left = ticket;
        const uint32_t epr = get_num_experts_per_rank();
        for (uint32_t e = preempt_from; e < epr; ++e) {
            const uint32_t tok = get_num_tokens(e);
            const uint32_t num_m = ceil_div_u32(tok, BLOCK_M);
            const uint32_t tiles = num_m * l2_tiles;
            if (left < tiles) {
                n = left / num_m;
                m = left - n * num_m;
                expert = e;
                set_expert_idx(e);
                m_block_idx = m;
                n_block_idx = n;
                return true;
            }
            left -= tiles;
        }
        return false;
    }
};

} // namespace deep_gemm::mega::wfp4a8
