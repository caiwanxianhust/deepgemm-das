// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "mega_moe_kernel_hang_fix_w4a8_bm64.cuh"
#include "gemm_device_w4a8_groupwise_generic.cuh"

namespace deep_gemm::mega::w4a8 {

using W4A8GenericScheduler = MegaMoEScheduler<
    64, 512, 64, 0, 0, 0, 0, 0, 0, kW4A8ExpertsPerLaneCap, 0, 0, 1, true>;

struct W4A8GenericTile {
    uint32_t expert;
    uint32_t pool_block;
    uint32_t n;
    uint32_t rows;
};

// The scheduler's expert prefix and M-tail handling are shared with BM64.
// Only the number of N tiles comes from the launch geometry.
__device__ __forceinline__ W4A8GenericTile w4a8_generic_tile(
    W4A8GenericScheduler& scheduler, uint32_t ticket, uint32_t n_tiles) {
    uint32_t expert = 0;
    uint32_t m = 0;
    uint32_t n = 0;
#if DG_W4A8_SCHED_OPT
    scheduler.claim_prefix(ticket, 0, n_tiles, expert, m, n);
#else
    for (; expert < scheduler.get_num_experts_per_rank(); ++expert) {
        const uint32_t m_tiles = ceil_div_u32(scheduler.get_num_tokens(expert), 64);
        const uint32_t tiles = m_tiles * n_tiles;
        if (ticket < tiles) {
            n = ticket / m_tiles;
            m = ticket % m_tiles;
            scheduler.set_expert_idx(expert);
            scheduler.m_block_idx = m;
            break;
        }
        ticket -= tiles;
    }
#endif
    return {expert, scheduler.get_current_pool_block_offset() + m, n,
            scheduler.get_valid_m()};
}

struct W4A8GenericSource {
    uint32_t rank;
    uint32_t index;
};

// Keep the BM64 round-robin order, choosing across all lanes of each wave.
__device__ __forceinline__ W4A8GenericSource w4a8_generic_pull_source(
    const uint32_t (&counts)[kMaxRanksPerLane], uint32_t slot) {
    uint32_t remaining[kMaxRanksPerLane];
    #pragma unroll
    for (uint32_t i = 0; i < kMaxRanksPerLane; ++i)
        remaining[i] = counts[i];

    uint32_t offset = 0;
    while (true) {
        uint32_t active = 0;
        uint32_t shortest = ~0u;
        #pragma unroll
        for (uint32_t i = 0; i < kMaxRanksPerLane; ++i) {
            if (remaining[i] != 0) {
                ++active;
                shortest = constexpr_min(shortest, remaining[i]);
            }
        }
        active = warp_reduce_sum(active);
        shortest = warp_reduce_min(shortest);
        const uint32_t round_size = shortest * active;
        if (slot < round_size) {
            uint32_t rank_slot = slot % active;
            #pragma unroll
            for (uint32_t i = 0; i < kMaxRanksPerLane; ++i) {
                uint64_t mask = __ballot(remaining[i] != 0);
                const uint32_t size = __builtin_popcountll(mask);
                if (rank_slot < size) {
                    for (uint32_t j = 0; j < rank_slot; ++j)
                        mask &= mask - 1;
                    return {i * kWarpSize + static_cast<uint32_t>(__builtin_ctzll(mask)),
                            offset + slot / active};
                }
                rank_slot -= size;
            }
        }
        slot -= round_size;
        offset += shortest;
        #pragma unroll
        for (uint32_t i = 0; i < kMaxRanksPerLane; ++i)
            remaining[i] -= constexpr_min(remaining[i], shortest);
    }
}

template <bool kHangFix>
__global__ __launch_bounds__(4 * kWarpSize, 1)
void mega_moe_w4a8_kernel_bm64_generic(
    hip_bfloat16* y,
    const uint8_t* l1_weights,
    const uint8_t* l2_weights,
    const float* l1_weights_scale,
    const float* l2_weights_scale,
    uint8_t* sym_buffer,
    uint8_t* local_buffer,
    int** signal_buffers,
    int rank_idx,
    int num_experts_per_rank,
    int num_ranks,
    int num_tokens,
    int num_max_tokens_per_rank,
    float activation_clamp,
    bool fast_math,
    W4A8GemmTimeRec* gemm_time,
    uint32_t gemm_time_cap,
    W4A8BlockSpan* block_span,
    uint32_t* expert_tokens,
    int prepull_experts,
    int pull_ctas,
    uint32_t num_dispatch_ctas,
    bool use_cached_local_control,
    uint32_t hidden,
    uint32_t intermediate_hidden,
    uint32_t num_topk,
    uint32_t* hang_fix_control,
    W4A8HangFixMailbox* mailbox,
    uint64_t epoch) {
    constexpr uint32_t kBlockM = 64;
    constexpr uint32_t kBlockN = 512;
    constexpr uint32_t kNumWarps = 4;
    constexpr uint32_t kThreads = kNumWarps * kWarpSize;
    constexpr uint32_t kExpertsPerWave = kWarpSize * kW4A8ExpertsPerLaneCap;
    constexpr uint32_t kPackedNTileBytes = 32 * kBlockN;
    constexpr uint32_t kVectorBytes = 16;
    constexpr uint32_t kBf16PerVector = kVectorBytes / sizeof(hip_bfloat16);
    using Vector = __attribute__((__vector_size__(kVectorBytes))) int32_t;
#ifdef DG_W4A8_WATCHDOG
    constexpr bool kWatchdog = DG_W4A8_WATCHDOG != 0;
#else
    constexpr bool kWatchdog = true;
#endif

    const uint32_t grid = gridDim.x;
    const uint32_t tid = threadIdx.x;
    uint32_t cta = blockIdx.x;
    if constexpr (kHangFix) {
        // Reserve dispatch and pull roles for CTAs that have actually started.
        __shared__ uint32_t logical_id;
        if (tid == 0)
            logical_id = __hip_atomic_fetch_add(hang_fix_control + HangFixEntryId, 1u,
                                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __syncthreads();
        cta = __builtin_amdgcn_readfirstlane(logical_id);
    }
    const uint32_t wave = tid / kWarpSize;
    const uint32_t lane = tid % kWarpSize;
    const uint32_t expert_count = static_cast<uint32_t>(num_ranks) * num_experts_per_rank;
    const uint32_t l1_width = 2 * intermediate_hidden;
    const uint32_t l1_tiles = l1_width / kBlockN;
    const uint32_t l2_tiles = hidden / kBlockN;
    const bool measure = !kHangFix && gemm_time != nullptr;
    w4a8_stamp_span(block_span, measure, tid, cta, &W4A8BlockSpan::t_enter);

    uint8_t* workspace_base = get_workspace_base(sym_buffer, num_ranks);
    __shared__ __align__(256) char a_lds[8192];
    __shared__ uint64_t scatter_dest[kBlockM];
    __shared__ __align__(16) uint8_t workspace_storage[sizeof(HCUMegaMoeWorkspace)];
    __shared__ __align__(16) uint8_t slices_storage[sizeof(BufferSlices)];
    __shared__ int64_t peer_delta[kMaxRanks];
    __shared__ uint32_t wave_experts[kNumWarps * kExpertsPerWave];
    __shared__ uint32_t pool_blocks;
    __shared__ uint32_t prefix_blocks;
    __shared__ uint32_t cta_ticket;
    extern __shared__ __align__(1024) uint32_t shared_expert_counts[];

    auto& workspace = *reinterpret_cast<HCUMegaMoeWorkspace*>(workspace_storage);
    auto& slices = *reinterpret_cast<BufferSlices*>(slices_storage);
    if (tid == 0) {
        new (&workspace) HCUMegaMoeWorkspace(
            workspace_base, num_ranks, expert_count, num_max_tokens_per_rank, num_topk);
        slices = slice_sym_buffers(workspace_base, local_buffer, num_ranks, expert_count,
                                   num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden);
    }
    if (tid < static_cast<uint32_t>(num_ranks)) {
        auto** peers = get_peer_buffer_ptrs(sym_buffer);
        peer_delta[tid] = static_cast<int64_t>(reinterpret_cast<uintptr_t>(peers[tid])) -
                          static_cast<int64_t>(reinterpret_cast<uintptr_t>(peers[rank_idx]));
    }
    __syncthreads();
    auto peer = [&](void* ptr, uint32_t dst_rank) {
        return static_cast<uint8_t*>(ptr) + peer_delta[dst_rank];
    };

    const auto* l2_output_end = static_cast<const uint8_t*>(slices.l2_output_buffer.get_end_ptr());
    const uint64_t l2_output_end_offset = static_cast<uint64_t>(l2_output_end - local_buffer);
    auto* l2_tile = reinterpret_cast<hip_bfloat16*>(
        local_buffer + w4a8_bm64_l2_tile_offset(l2_output_end_offset) +
        static_cast<uint64_t>(cta) * w4a8_bm64_l2_tile_bytes());
    const bool cached = kHangFix || use_cached_local_control;
    const W4A8LocalControl local_control(
        local_buffer + w4a8_bm64_control_offset(l2_output_end_offset),
        workspace.num_max_pool_blocks);
    auto* l1_arrival = cached ?
        local_control.l1_arrival() : workspace.get_l1_arrival_count_ptr();
    auto* l2_mask = cached ?
        local_control.l2_mask() : workspace.get_l2_arrival_mask_ptr();
    auto* l1_ticket = cached ?
        local_control.l1_ticket() : workspace.get_l1_preempt_ticket_ptr();
    auto* l2_ticket = cached ?
        local_control.l2_ticket() : workspace.get_l2_preempt_ticket_ptr();
    uint32_t* watchdog = kWatchdog ? workspace.get_watchdog_ptr() : nullptr;
    watchdog_mark<kWatchdog>(watchdog, 1, kBlockM);

    // The reusable grid primitive synchronizes only CTA leaders.
    auto sync_dispatch = [&] {
        __syncthreads();
        grid_sync<0, kWatchdog>(workspace.get_grid_sync_count_ptr<kSplitDispatchGridSyncIndex>(),
                                num_dispatch_ctas, watchdog);
        __syncthreads();
    };
    auto sync_combine = [&] {
        __syncthreads();
        grid_sync<0, kWatchdog>(workspace.get_grid_sync_count_ptr<kSplitCombineGridSyncIndex>(),
                                grid, watchdog);
        __syncthreads();
    };

    if (cta < num_dispatch_ctas) {
        for (uint32_t e = tid; e < expert_count; e += kThreads)
            shared_expert_counts[e] = 0;
        __syncthreads();

        const auto* input_ids = slices.input_topk_idx_buffer.get_data_buffer<int64_t>(0);
        const uint64_t route_count = static_cast<uint64_t>(num_tokens) * num_topk;
        auto for_each_route = [&](auto&& visit) {
            for (uint64_t route = cta * kThreads + tid; route < route_count;
                 route += num_dispatch_ctas * kThreads) {
                const int64_t expert = input_ids[route];
                if (expert >= 0 && static_cast<uint64_t>(expert) < expert_count)
                    visit(static_cast<uint32_t>(route), static_cast<uint32_t>(expert));
            }
        };
        for_each_route([&](uint32_t, uint32_t expert) {
            __hip_atomic_fetch_add(shared_expert_counts + expert, 1u, __ATOMIC_RELAXED,
                                   __memory_scope_work_group);
        });
        __syncthreads();

        for (uint32_t e = tid; e < expert_count; e += kThreads) {
            const uint64_t count = (1ull << 32) | shared_expert_counts[e];
            shared_expert_counts[e] = static_cast<uint32_t>(atomicAdd_system(
                reinterpret_cast<unsigned long long*>(workspace.get_expert_send_count_ptr(e)),
                count));
        }
        __syncthreads();
        for_each_route([&](uint32_t route, uint32_t expert) {
            const uint32_t dst_rank = expert / num_experts_per_rank;
            const uint32_t dst_expert = expert % num_experts_per_rank;
            const uint32_t slot = __hip_atomic_fetch_add(
                shared_expert_counts + expert, 1u, __ATOMIC_RELAXED, __memory_scope_work_group);
            auto* dst = workspace.get_src_token_topk_idx_ptr(dst_expert, rank_idx, slot);
            *reinterpret_cast<uint32_t*>(peer(dst, dst_rank)) = route;
        });

        // Publish both send counts and remote route slots before the rank rendezvous.
        __threadfence_system();
        sync_dispatch();
        if (cta == 0)
            rank_barrier<0, kWatchdog>(signal_buffers, rank_idx, num_ranks,
                                       kSplitBeforePullBarrierTag, watchdog);
        sync_dispatch();

        watchdog_mark<kWatchdog>(watchdog, 4);
        for (uint32_t src = cta; src < static_cast<uint32_t>(num_ranks); src += num_dispatch_ctas) {
            const auto* send = reinterpret_cast<const uint64_t*>(peer(
                workspace.get_expert_send_count_ptr(rank_idx * num_experts_per_rank), src));
            for (uint32_t e = tid; e < static_cast<uint32_t>(num_experts_per_rank); e += kThreads) {
                uint64_t status;
                do {
                    status = __hip_atomic_load(send + e, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                    if (static_cast<uint32_t>(status >> 32) != 0) break;
                    __builtin_amdgcn_s_sleep(1);
                } while (true);
                const uint32_t count = static_cast<uint32_t>(status);
                __hip_atomic_store(workspace.get_expert_recv_count_ptr(src, e), uint64_t(count),
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                if constexpr (kHangFix) {
                    // Carry the receive row writes through the per-expert quorum.
                    __hip_atomic_fetch_add(workspace.get_expert_recv_count_sum_ptr(e),
                                           uint64_t((1ull << 32) | count), __ATOMIC_ACQ_REL,
                                           __HIP_MEMORY_SCOPE_SYSTEM);
                } else {
                    atomicAdd_system(
                        reinterpret_cast<unsigned long long*>(workspace.get_expert_recv_count_sum_ptr(e)),
                        (1ull << 32) | count);
                }
            }
        }
    }
    if constexpr (!kHangFix) {
        __syncthreads();
        grid_sync<0, kWatchdog>(workspace.get_grid_sync_count_ptr<kSplitCrossRoleGridSyncIndex>(),
                                grid, watchdog);
        __syncthreads();
        w4a8_stamp_span(block_span, measure, tid, cta, &W4A8BlockSpan::t_pull_go);
        watchdog_mark<kWatchdog>(watchdog, 10);
    }

    W4A8GenericScheduler scheduler(workspace, num_experts_per_rank, num_ranks,
                                  wave_experts + wave * kExpertsPerWave, grid, num_dispatch_ctas);
    scheduler.fetch_expert_recv_count();
    if constexpr (kHangFix) {
        // The receive quorum takes the place of the full-grid rendezvous.
        __syncthreads();
        watchdog_mark<kWatchdog>(watchdog, 10);
    }
    if (wave == 0) {
        const auto blocks = scheduler.get_pool_block_offset(num_experts_per_rank);
        if constexpr (kHangFix) {
            const auto prefix = pull_ctas == 0 ? blocks : scheduler.get_pool_block_offset(prepull_experts);
            if (lane == 0) prefix_blocks = prefix;
        }
        if (lane == 0) pool_blocks = blocks;
    }
    if (measure && cta == 0 && expert_tokens != nullptr) {
        for (uint32_t e = wave; e < static_cast<uint32_t>(num_experts_per_rank); e += kNumWarps) {
            const uint32_t count = scheduler.get_num_tokens(e);
            if (lane == 0) expert_tokens[e] = count;
        }
    }
    for (uint32_t e = tid; e < expert_count; e += kThreads) {
        const auto* count = workspace.get_expert_recv_count_ptr() + e;
        if constexpr (kHangFix) {
            shared_expert_counts[e] = static_cast<uint32_t>(
                __hip_atomic_load(count, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT));
        } else {
            shared_expert_counts[e] = static_cast<uint32_t>(*count);
        }
    }
    __syncthreads();

    auto pull_row = [&](uint32_t expert, uint32_t index, uint32_t row, uint32_t block,
                        const uint32_t (&recv_count)[kMaxRanksPerLane]) {
        const auto source = w4a8_generic_pull_source(recv_count, index);
        const uint32_t route = *workspace.get_src_token_topk_idx_ptr(
            expert, source.rank, source.index);
        const uint32_t token = route / num_topk;
        const uint32_t slot = route % num_topk;
        const auto* input = reinterpret_cast<const Vector*>(
            peer(slices.input_token_buffer.get_data_buffer(token), source.rank));
        auto* output = slices.l1_token_buffer.get_data_buffer<Vector>(row);
        for (uint32_t i = lane; i < hidden / kVectorBytes; i += kWarpSize)
            __builtin_nontemporal_store(__builtin_nontemporal_load(input + i), output + i);

        if (lane == 0) {
            const auto* sf = reinterpret_cast<const float*>(
                peer(slices.input_sf_buffer.get_data_buffer(token), source.rank));
            __builtin_nontemporal_store(
                __builtin_nontemporal_load(sf), slices.l1_sf_buffer.get_data_buffer<float>(row));
            if constexpr ((DG_W4A8_RUNTIME_OPT & 4) == 0) {
                const auto* weight = reinterpret_cast<const float*>(
                    peer(slices.input_topk_weights_buffer.get_data_buffer(token), source.rank));
                __builtin_nontemporal_store(__builtin_nontemporal_load(weight + slot),
                    slices.l1_topk_weights_buffer.get_data_buffer<float>(row));
            }
            *workspace.get_token_src_metadata_ptr(row) = {source.rank, token, slot};
        }
        // All lanes' payload stores must finish before publishing the row.
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        if (lane == 0)
            __hip_atomic_fetch_add(l1_arrival + block, 1u, __ATOMIC_RELEASE,
                                   __HIP_MEMORY_SCOPE_SYSTEM);
    };
    const bool is_pull_block = cta < static_cast<uint32_t>(pull_ctas);
    if constexpr (kHangFix) {
        // Each ticket identifies one M64 block in the same expert pool used by GEMM.
        // Reuse the scheduler's M-block lookup with one N unit per M block.
        auto pull_block = [&](uint32_t pool_block) {
            const auto tile = w4a8_generic_tile(scheduler, pool_block, 1);
            const uint32_t expert_row_base =
                (tile.pool_block - scheduler.get_current_pool_block_offset()) * kBlockM;
            uint32_t recv_count[kMaxRanksPerLane] = {};
            #pragma unroll
            for (uint32_t i = 0; i < kMaxRanksPerLane; ++i) {
                const uint32_t src = i * kWarpSize + lane;
                recv_count[i] = src < static_cast<uint32_t>(num_ranks) ?
                    shared_expert_counts[src * num_experts_per_rank + tile.expert] : 0;
            }

            for (uint32_t m = wave; m < tile.rows; m += kNumWarps) {
                const uint32_t row = tile.pool_block * kBlockM + m;
                pull_row(tile.expert, expert_row_base + m, row, tile.pool_block, recv_count);
            }
        };

        // Every admitted CTA can drain this queue, including the whole pull when P=0.
        // An outstanding prefix ticket is always owned by a CTA that can finish it.
        while (true) {
            if (tid == 0)
                cta_ticket = __hip_atomic_fetch_add(hang_fix_control + HangFixPrefixNext, 1u,
                                                     __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __syncthreads();
            if (cta_ticket >= prefix_blocks) break;
            pull_block(cta_ticket);
            __syncthreads();
        }
        __syncthreads();

        // The first P logical CTAs are part of the dispatch group and already admitted.
        if (is_pull_block) {
            for (uint32_t block = prefix_blocks + cta; block < pool_blocks; block += pull_ctas)
                pull_block(block);
        }
    } else {
        auto pull = [&](uint32_t begin, uint32_t end, uint32_t workers) {
            uint32_t cached_expert = ~0u;
            uint32_t recv_count[kMaxRanksPerLane] = {};
            scheduler.for_each_pulled_token(
                begin, end, cta * kNumWarps + wave, workers * kNumWarps,
                [&](uint32_t expert, uint32_t index, uint32_t row, uint32_t block) {
                    if (expert != cached_expert) {
                        cached_expert = expert;
                        #pragma unroll
                        for (uint32_t i = 0; i < kMaxRanksPerLane; ++i) {
                            const uint32_t src = i * kWarpSize + lane;
                            recv_count[i] = src < static_cast<uint32_t>(num_ranks) ?
                                shared_expert_counts[src * num_experts_per_rank + expert] : 0;
                        }
                    }
                    pull_row(expert, index, row, block, recv_count);
                });
        };
        const uint32_t prefix_end = pull_ctas == 0 ? num_experts_per_rank : prepull_experts;
        pull(0, prefix_end, grid);
        if (is_pull_block)
            pull(prefix_end, num_experts_per_rank, pull_ctas);
    }
    __syncthreads();

    auto run_tiles = [&](uint32_t* next, uint32_t n_tiles, auto&& run_tile) {
        const uint32_t total = pool_blocks * n_tiles;
        uint32_t completed = 0;
        while (true) {
            if (tid == 0)
                cta_ticket = __hip_atomic_fetch_add(next, 1u, __ATOMIC_RELAXED,
                                                    __HIP_MEMORY_SCOPE_SYSTEM);
            __syncthreads();
            if (cta_ticket >= total) break;
            const auto tile = w4a8_generic_tile(scheduler, cta_ticket, n_tiles);
            run_tile(tile);
            if constexpr (kHangFix) ++completed;
            __syncthreads();
        }
        // The next phase may reuse cta_ticket after every wave sees the end.
        __syncthreads();
        return completed;
    };
    uint32_t gemm_slot = 0;
    w4a8_stamp_span(block_span, measure, tid, cta, &W4A8BlockSpan::t_l1_enter);
    if (!is_pull_block) {
        run_tiles(l1_ticket, l1_tiles, [&](const W4A8GenericTile& tile) {
            const uint64_t start = measure ? clock64() : 0;
            if (tid == 0) {
                while (__hip_atomic_load(l1_arrival + tile.pool_block, __ATOMIC_ACQUIRE,
                                         __HIP_MEMORY_SCOPE_SYSTEM) != tile.rows)
                    __builtin_amdgcn_s_sleep(0);
            }
            __syncthreads();
            const uint64_t ready = measure ? clock64() : 0;

            const uint32_t row = tile.pool_block * kBlockM;
            const auto* b = reinterpret_cast<const int8_t*>(
                l1_weights + static_cast<uint64_t>(tile.expert) * l1_width * hidden / 2 +
                static_cast<uint64_t>(tile.n) * kPackedNTileBytes);
            const float* b_scale = l1_weights_scale + static_cast<uint64_t>(tile.expert) * l1_width +
                                   tile.n * kBlockN;
            gemm_w4a8_bm64_oneshot_silu_quant<kBlockM, kBlockN, 64, 32,
                                              kNumWarps, 2, kNumWarps, true>(
                slices.l1_token_buffer.get_data_buffer<int8_t>(row), b,
                slices.l1_sf_buffer.get_data_buffer<float>(row), b_scale, tile.rows,
                l1_width, hidden, slices.l2_token_buffer.get_data_buffer<int8_t>(row),
                slices.l2_sf_buffer.get_data_buffer<float>(row), tile.n * (kBlockN / 2),
                tile.n, intermediate_hidden, l1_tiles, a_lds, activation_clamp, fast_math);
            __syncthreads();
            if (tid == 0) {
                if (measure)
                    w4a8_store_gemm_time(gemm_time, gemm_time_cap, cta, gemm_slot, 1,
                                         tile.expert, tile.pool_block, tile.n, tile.rows,
                                         ready - start, clock64() - ready);
                __hip_atomic_fetch_or(l2_mask + tile.pool_block, 1ull << tile.n,
                                      __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            ++gemm_slot;
        });
    }
    w4a8_stamp_span(block_span, measure, tid, cta, &W4A8BlockSpan::t_l1_exit);

    const uint64_t ready_mask = l1_tiles == 64 ? ~0ull : (1ull << l1_tiles) - 1ull;
    const uint32_t l2_completed = run_tiles(l2_ticket, l2_tiles, [&](const W4A8GenericTile& tile) {
        const uint64_t start = measure ? clock64() : 0;
        if (tid == 0) {
            while (__hip_atomic_load(l2_mask + tile.pool_block, __ATOMIC_ACQUIRE,
                                     __HIP_MEMORY_SCOPE_SYSTEM) != ready_mask)
                __builtin_amdgcn_s_sleep(0);
        }
        __syncthreads();
        const uint64_t ready = measure ? clock64() : 0;

        const uint32_t row = tile.pool_block * kBlockM;
        if (tid < tile.rows) {
            const auto meta = *workspace.get_token_src_metadata_ptr(row + tid);
            scatter_dest[tid] = reinterpret_cast<uint64_t>(peer(
                slices.combine_token_buffer.get_data_buffer(meta.token_idx, meta.topk_idx),
                meta.rank_idx)) + tile.n * kBlockN * sizeof(hip_bfloat16);
        }
        const auto* b = reinterpret_cast<const int8_t*>(
            l2_weights + static_cast<uint64_t>(tile.expert) * hidden * intermediate_hidden / 2 +
            static_cast<uint64_t>(tile.n) * kPackedNTileBytes);
        const float* b_scale = l2_weights_scale + static_cast<uint64_t>(tile.expert) * hidden +
                               tile.n * kBlockN;
        gemm_w4a8_bm64_groupwise_tile_generic(
            slices.l2_token_buffer.get_data_buffer<int8_t>(row), b,
            slices.l2_sf_buffer.get_data_buffer<float>(row), b_scale,
            tile.rows, hidden, intermediate_hidden, l2_tile, a_lds);
        __syncthreads();
        if (measure && tid == 0)
            w4a8_store_gemm_time(gemm_time, gemm_time_cap, cta, gemm_slot, 2,
                                 tile.expert, tile.pool_block, tile.n, tile.rows,
                                 ready - start, clock64() - ready);
        ++gemm_slot;
        for (uint32_t m = wave; m < tile.rows; m += kNumWarps)
            reinterpret_cast<Vector*>(scatter_dest[m])[lane] =
                reinterpret_cast<const Vector*>(l2_tile + m * kBlockN)[lane];
    });
    w4a8_stamp_span(block_span, measure, tid, cta, &W4A8BlockSpan::t_l2_exit);

    if constexpr (kHangFix) {
        // Fence every scatter writer before publishing this CTA's completed tasks.
        __threadfence_system();
        __syncthreads();
        if (tid == 0 && l2_completed != 0)
            __hip_atomic_fetch_add(hang_fix_control + HangFixL2Completed, l2_completed,
                                   __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);

        // One CTA per rank waits for the actual L2 tasks, then releases combine.
        if (cta == 0) {
            if (tid == 0) {
                const uint32_t expected = pool_blocks * l2_tiles;
                while (__hip_atomic_load(hang_fix_control + HangFixL2Completed, __ATOMIC_ACQUIRE,
                                         __HIP_MEMORY_SCOPE_AGENT) != expected)
                    __builtin_amdgcn_s_sleep(1);
            }
            __syncthreads();
            rank_barrier<0, kWatchdog>(signal_buffers, rank_idx, num_ranks,
                                       kSplitAfterWorkspaceCleanBarrierTag, watchdog);
            __syncthreads();
            if (tid == 0)
                __hip_atomic_store(hang_fix_control + HangFixCombineReady, 1u, __ATOMIC_RELEASE,
                                   __HIP_MEMORY_SCOPE_AGENT);
        }
        if (tid == 0)
            while (__hip_atomic_load(hang_fix_control + HangFixCombineReady, __ATOMIC_ACQUIRE,
                                     __HIP_MEMORY_SCOPE_AGENT) != 1u)
                __builtin_amdgcn_s_sleep(1);
        __syncthreads();
    } else {
        // All scatter stores must reach peers before any rank combines its output.
        __threadfence_system();
        sync_combine();
        const uint32_t thread = cta * kThreads + tid;
        const uint32_t stride = grid * kThreads;
        for (uint32_t i = thread; i < expert_count; i += stride)
            workspace.get_expert_recv_count_ptr()[i] = 0;
        for (uint32_t e = thread; e < static_cast<uint32_t>(num_experts_per_rank); e += stride)
            *workspace.get_expert_recv_count_sum_ptr(e) = 0;
        for (uint32_t i = thread; i < pool_blocks; i += stride) {
            l1_arrival[i] = 0;
            l2_mask[i] = 0;
        }
        if (thread == 0) {
            *l1_ticket = 0;
            *l2_ticket = 0;
        }
        __threadfence_system();
        sync_combine();
        if (cta == 0)
            rank_barrier<0, kWatchdog>(signal_buffers, rank_idx, num_ranks,
                                       kSplitAfterWorkspaceCleanBarrierTag, watchdog);
        sync_combine();

        // Keep send counts visible until all remote readers crossed the barrier.
        for (uint32_t e = thread; e < expert_count; e += stride)
            *workspace.get_expert_send_count_ptr(e) = 0;
    }
    watchdog_mark<kWatchdog>(watchdog, 40);

    for (uint32_t token = cta * kNumWarps + wave; token < static_cast<uint32_t>(num_tokens);
         token += grid * kNumWarps) {
        const auto* ids = slices.input_topk_idx_buffer.get_data_buffer<int64_t>(token);
        const auto* weights = slices.input_topk_weights_buffer.get_data_buffer<float>(token);
        auto* output = reinterpret_cast<Vector*>(y + static_cast<uint64_t>(token) * hidden);
        for (uint32_t chunk = lane; chunk < hidden / kBf16PerVector; chunk += kWarpSize) {
            float values[kBf16PerVector] = {};
            for (uint32_t slot = 0; slot < num_topk; ++slot) {
                const int64_t expert = ids[slot];
                if (expert < 0 || static_cast<uint64_t>(expert) >= expert_count) continue;
                const Vector contribution =
                    slices.combine_token_buffer.get_data_buffer<Vector>(token, slot)[chunk];
                const auto* row = reinterpret_cast<const hip_bfloat16*>(&contribution);
                #pragma unroll
                for (uint32_t col = 0; col < kBf16PerVector; ++col)
                    values[col] += weights[slot] * static_cast<float>(row[col]);
            }
            Vector packed;
            auto* output_values = reinterpret_cast<hip_bfloat16*>(&packed);
            #pragma unroll
            for (uint32_t col = 0; col < kBf16PerVector; ++col)
                output_values[col] = hip_bfloat16(values[col]);
            output[chunk] = packed;
        }
    }
    watchdog_mark<kWatchdog>(watchdog, 50);
    if constexpr (kHangFix) {
        // Earlier CTAs can release their resources immediately. The last CTA
        // retires the slot for peer reuse after all scatter and combine accesses.
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            const uint32_t exited = __hip_atomic_fetch_add(hang_fix_control + HangFixExited, 1u,
                                                           __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (exited == grid - 1)
                __hip_atomic_store(&mailbox->retired_epoch, epoch, __ATOMIC_RELEASE,
                                   __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

} // namespace deep_gemm::mega::w4a8
