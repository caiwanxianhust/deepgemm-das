// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// BM64 WFP4A8 fused kernel. The scheduler uses physical M64 blocks for the
// workspace and may group their GEMM work in eight-wave CTAs.
#include <cstdint>
#include <type_traits>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp8.h>

#include "core/mega_moe_contract.h"
#include "buffer_layout_wfp4a8.cuh"
#include "comm_wfp4a8.cuh"
#include "kernel_traits_wfp4a8.cuh"
#include "scheduler_wfp4a8.cuh"
#include "prepare_wfp4a8.cuh"
#include "combine_wfp4a8.cuh"

namespace deep_gemm::mega::wfp4a8 {

// xprof identifies a failed acquire by its run of s_nop instructions.
// Two mark a Pull → L1 wait, four an L1 → L2 wait.
template <int kNops>
__device__ __forceinline__ void prof_snop_run() {
    static_assert(kNops == 2 || kNops == 4, "prof snop run");
    if constexpr (kNops == 2) {
        asm volatile("s_nop 0\n\ts_nop 0\n\t" ::: "memory");
    } else {
        asm volatile("s_nop 0\n\ts_nop 0\n\ts_nop 0\n\ts_nop 0\n\t" ::: "memory");
    }
}

// Write one clock64 stamp immediately. Keeping t_enter / t_pull_go /
// t_l1_enter in locals lets them cross both GEMMs and spill.
__device__ __forceinline__ void w4a8_stamp_span(
    W4A8BlockSpan* block_span, uint32_t thread_idx, uint32_t block_id,
    uint64_t W4A8BlockSpan::*field) {
    if (!block_span || thread_idx != 0) return;
    block_span[block_id].*field = clock64();
}

// The generic fallback may receive K8 input when fast math is disabled
// after preprocessing. Fixed tiles already know their dimensions.
struct GenericPrefillInput {
    Wfp4a8PrefillShape shape;
    bool matrix_input;
};

template <typename Problem>
using PrefillInput = std::conditional_t<Problem::kTopK == 0, GenericPrefillInput, bool>;

// As in Decode, Problem describes the model and Tile describes the specialization.
// The second launch bound is a compiler hint, independent of the runtime grid.
template <typename Problem, typename Tile, bool kCache = false>
__global__ __launch_bounds__(Tile::kNumThreads, Tile::kTotalWarps == 8 ? 4 : 1)
void mega_moe_wfp4a8_kernel_bm64(
    hip_bfloat16* y,
    const uint8_t* l1_weights,
    const uint8_t* l2_weights,
    const float* l1_weights_scale,
    const float* l2_weights_scale,
    uint8_t* sym_buffer,                // IPC sym_buffer base (uncached)
    uint8_t* local_buffer,              // Local buffer base (regular hipMalloc, with L2 cache)
    int** signal_buffers,
    int rank_idx,
    int num_experts_per_rank,
    int num_ranks,
    int num_tokens,
    int num_max_tokens_per_rank,
    float activation_clamp,
    bool fast_math,
    W4A8BlockSpan* block_span,
    int prepull_experts,   // E: experts pulled by all CTAs before the split
    int pull_ctas,        // P: CTAs that keep pulling after the split
    uint32_t num_dispatch_ctas,
    bool use_cached_local_control, PrefillInput<Problem> input)
{
    using Traits = KernelTraits<Problem, Tile, kCache>;
    using Layout = typename Traits::Layout;
    using Lds = GemmLdsLayout<Problem, Tile, Traits>;
    constexpr bool kDynamic = Traits::kDynamic;
    constexpr bool kPairM = Traits::kPairM;
    constexpr bool kMatrix = Traits::kMatrix;
    constexpr bool kFoldRows = Traits::kFoldRows;
    constexpr bool kFastM144 = Traits::kFastM144;
    constexpr bool kUseCache = Traits::kUseCache;
    constexpr bool kStoreReturnRow = Traits::kStoreReturnRow;
    constexpr bool kWatchdog = DG_W4A8_WATCHDOG != 0;

    Wfp4a8PrefillShape shape{Problem::kTopK, Problem::kHidden, Problem::kIH};
    bool matrix_input = false;
    if constexpr (kDynamic) {
        shape = input.shape;
        matrix_input = input.matrix_input;
    } else {
        matrix_input = input;
    }
    const uint32_t kNumTopk = shape.topk;
    const uint32_t kHidden = shape.hidden;
    const uint32_t kIntermediateHidden = shape.ih;
    // Only fixed shapes buffer all route weights in registers. Dynamic
    // Combine streams one route at a time with constant register usage.
    constexpr uint32_t kRouteRegisters = kDynamic ? 1 : Problem::kTopK;
    constexpr uint32_t kNumTotalWarps     = Tile::kTotalWarps;
    constexpr uint32_t kNumThreads        = Tile::kNumThreads;
    constexpr uint32_t kL1NGroup          = Tile::kL1NGroup;
    constexpr PrefillVariant kVariant     = Tile::kVariant;
    constexpr auto kCombine               = Tile::kCombineType;
    constexpr bool kFastFp4Activation     = Tile::kFastFp4Activation;

    const uint32_t num_ctas   = gridDim.x;
    const uint32_t block_id   = blockIdx.x;  // Physical grid index, independent of CTA admission order.
    const uint32_t thread_idx = threadIdx.x;
    w4a8_stamp_span(block_span, thread_idx, block_id, &W4A8BlockSpan::t_enter);
    const uint32_t warp_idx   = thread_idx / kWarpSize;
    const uint32_t lane       = thread_idx % kWarpSize;

    // Preserve a distinct capture for epilogue work. Using warp_idx directly
    // changes register allocation in the gfx938 Matrix FP8 instantiations.
    const uint32_t epilogue_warp_idx = warp_idx;

    // GEMM tile constants
    constexpr uint32_t BLOCK_M = Tile::kBM;
    constexpr uint32_t BLOCK_N = Tile::kL1BN;
    constexpr uint32_t BLOCK_K = Tile::kBK;
    const uint32_t L1_SHAPE_N = 2 * kIntermediateHidden;
    const uint32_t L1_SHAPE_K = kHidden;
    const uint32_t L2_SHAPE_N = kHidden;
    const uint32_t L2_SHAPE_K = kIntermediateHidden;
    const uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
    const uint32_t kNumL2BlockNs = L2_SHAPE_N / BLOCK_N;
    // Each L1 group produces one L2 quantization group.
    const uint32_t kNumL1Groups = kNumL1BlockNs / kL1NGroup;
    constexpr uint32_t kGroupK = Lds::kGroupK;

    // =====================================================================
    // Bind both workspaces to the epoch selected by Prepare.
    // =====================================================================
    // Token topology
    const uint32_t kNumTokensPerWarp = kWarpSize / kNumTopk;
    const uint32_t kNumActivateLanes = kNumTokensPerWarp * kNumTopk;

    uint8_t* workspace_base = get_workspace_base(sym_buffer, num_ranks);
    auto* mailbox = reinterpret_cast<Wfp4a8Mailbox*>(workspace_base);
    uint32_t* watchdog = nullptr;
    if constexpr (kWatchdog) {
        HCUMegaMoeWorkspace wd_layout(workspace_base, num_ranks,
            num_experts_per_rank * num_ranks, num_max_tokens_per_rank, kNumTopk, Problem::kNR);
        watchdog = wd_layout.get_watchdog_ptr();
    }
    watchdog_mark<kWatchdog>(watchdog, 1, BLOCK_M);

    __shared__ __align__(16) uint8_t smem_workspace_storage[sizeof(HCUMegaMoeWorkspace)];
    HCUMegaMoeWorkspace& workspace = *reinterpret_cast<HCUMegaMoeWorkspace*>(smem_workspace_storage);
    __shared__ __align__(16) struct {
        uint32_t num_experts;
        uint32_t logical_id;
        uint32_t experts_per_lane;
        uint32_t ranks_per_lane;
    } smem_uniform;
    if (thread_idx == 0) {
        new (&workspace) HCUMegaMoeWorkspace(workspace_base, num_ranks,
                                              static_cast<uint32_t>(num_experts_per_rank) * num_ranks,
                                              num_max_tokens_per_rank, kNumTopk, Problem::kNR);
        smem_uniform.num_experts = static_cast<uint32_t>(num_experts_per_rank) * static_cast<uint32_t>(num_ranks);
        workspace.slot = (mailbox->device_epoch - 1) & 1u;
        smem_uniform.experts_per_lane = (static_cast<uint32_t>(num_experts_per_rank) + 63) / 64;
        smem_uniform.ranks_per_lane = (static_cast<uint32_t>(num_ranks) + 63) / 64;
    }

    __shared__ __align__(16) uint8_t smem_slices_storage[sizeof(BufferSlices)];
    __shared__ __align__(16) uint8_t smem_sym_storage[sizeof(SymBuffer)];
    // L2 scatter can target a different rank per lane. Cache peer offsets
    // in LDS to avoid reading the uncached IPC header for every row.
    __shared__ __align__(8) int64_t smem_peer_delta[kMaxRanks];
    BufferSlices& slices = *reinterpret_cast<BufferSlices*>(smem_slices_storage);
    SymBuffer& sym = *reinterpret_cast<SymBuffer*>(smem_sym_storage);
    if (thread_idx == 0) {
        slices = slice_sym_buffers(workspace_base, local_buffer, num_ranks,
                                    static_cast<uint32_t>(num_experts_per_rank) * num_ranks,
                                    num_max_tokens_per_rank, kNumTopk,
                                    kHidden, kIntermediateHidden, workspace.slot, Problem::kNR);
        sym.peer_buffer_ptrs = get_peer_buffer_ptrs(sym_buffer);
        sym.rank_idx = rank_idx;
        sym.num_ranks = num_ranks;
    }
    __syncthreads();  // ensure workspace/slices/sym/smem_uniform init visible

    if (thread_idx < static_cast<uint32_t>(num_ranks)) {
        smem_peer_delta[thread_idx] =
            static_cast<int64_t>(reinterpret_cast<uintptr_t>(sym.peer_buffer_ptrs[thread_idx])) -
            static_cast<int64_t>(reinterpret_cast<uintptr_t>(sym.peer_buffer_ptrs[rank_idx]));
    }
    __syncthreads();
    // Same result as SymBuffer::map(), without touching the uncached header.
    auto sym_map = [&](void* local_ptr, uint32_t dst_rank) -> void* {
        return static_cast<uint8_t*>(local_ptr) + smem_peer_delta[dst_rank];
    };

    // Keep the reserved L2 scratch range so existing buffer offsets stay valid.
    const auto* l2_out_end = reinterpret_cast<const uint8_t*>(slices.l2_output_buffer.get_end_ptr());
    const uint64_t tile_off = w4a8_bm64_l2_tile_offset(
        static_cast<uint64_t>(l2_out_end - local_buffer));
    // Multi-tile L1 groups stage BF16 SwiGLU results in per-CTA scratch.
    const uint64_t l1_park_off = w4a8_bm64_l1_park_offset(
        tile_off + w4a8_bm64_l2_tiles_bytes());
    __hip_bfloat16* w4a8_l1_cta_park = reinterpret_cast<__hip_bfloat16*>(
        local_buffer + l1_park_off + static_cast<uint64_t>(block_id) * w4a8_bm64_l1_park_bytes());

    // =====================================================================
    // Shared memory layout
    //   dynamic: dispatch histogram, reused for source counts.
    //   static: scheduler tables, control state and GEMM storage.
    // =====================================================================
    extern __shared__ __align__(1024) uint8_t smem_buffer_bm64[];
    uint32_t* smem_expert_count = reinterpret_cast<uint32_t*>(smem_buffer_bm64);

#if DG_W4A8_SCHED_OPT && defined(__gfx938__)
    constexpr bool kShareSchedulerTables = kL1NGroup == 1 && (Traits::kV41Shape || kPairM);
#else
    constexpr bool kShareSchedulerTables = kPairM;
#endif
    constexpr uint32_t kSchedulerTableCopies = kShareSchedulerTables ? 1 : kNumTotalWarps;
    __shared__ uint32_t smem_expert_counts[kSchedulerTableCopies * kWarpSize * kW4A8ExpertsPerLaneCap];

    // Only local CTAs consume these fields. Progress always lives in
    // cached memory, even with IPC-backed arrival counts and tickets.
    struct ControlPointers {
        uint32_t* l1_arrival;
        uint64_t* l2_mask;
        uint32_t* l1_ticket;
        uint32_t* l2_ticket;
        Wfp4a8Progress* progress;
    };
    __shared__ ControlPointers control;
    if (thread_idx == 0) {
        const auto control_off = w4a8_bm64_control_offset(static_cast<uint64_t>(l2_out_end - local_buffer));
        W4A8LocalControl cached(local_buffer + control_off, workspace.num_max_pool_blocks);
        control.l1_arrival = use_cached_local_control ? cached.l1_arrival() : workspace.get_l1_arrival_count_ptr();
        control.l2_mask = use_cached_local_control ? cached.l2_mask() : workspace.get_l2_arrival_mask_ptr();
        control.l1_ticket = use_cached_local_control ? cached.l1_ticket() : workspace.get_l1_preempt_ticket_ptr();
        control.l2_ticket = use_cached_local_control ? cached.l2_ticket() : workspace.get_l2_preempt_ticket_ptr();
        control.progress = cached.progress();
        smem_uniform.logical_id = __hip_atomic_fetch_add(
            &control.progress->entry_id, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (block_span)
            block_span[block_id].logical_id = smem_uniform.logical_id;
    }
    __syncthreads();
    const uint32_t logical_id = __builtin_amdgcn_readfirstlane(smem_uniform.logical_id);

    __shared__ __align__(256) char smem_gemm[Lds::kBytes];
    char* smem_w4a8_a_lds = smem_gemm;
    float* smem_group_scale = reinterpret_cast<float*>(smem_gemm + Lds::kScaleOffset);
    uint64_t* smem_l2_desc = reinterpret_cast<uint64_t*>(smem_gemm + Lds::kDescOffset);

    // =====================================================================
    // All CTAs share one set of counters and masks. Only Prepare resets
    // the per-launch counters, before the first CTA is admitted.
    // =====================================================================
    using Scheduler = MegaMoEScheduler<
        BLOCK_M, BLOCK_N, BLOCK_K,
        2 * Problem::kIH, Problem::kHidden,
        Problem::kHidden, Problem::kIH,
        kW4A8ExpertsPerLaneCap, kL1NGroup, kShareSchedulerTables, Traits::kPairedMBlocks,
        /*kL2LargeMFirst=*/kPairM && !Traits::kUseM80 && !kMatrix,
        kFoldRows, kFastM144>;
    watchdog_mark<kWatchdog>(watchdog, 4);
    const uint32_t scheduler_table_idx = kShareSchedulerTables ? 0 : warp_idx;
    Scheduler scheduler(workspace, smem_expert_counts +
                        scheduler_table_idx * kWarpSize * kW4A8ExpertsPerLaneCap,
                        kNumL1Groups, kNumL2BlockNs);

    // =====================================================================
    // D is the number of virtual shards. No shard belongs to an unscheduled
    // CTA. The first logical CTA can finish dispatch and both rank barriers.
    // =====================================================================
    constexpr bool kPreparedDispatch = kDispatchInPrepare<Problem, Tile>;
    if (!kPreparedDispatch && logical_id < num_dispatch_ctas) {
        __shared__ uint32_t shard;
        uint32_t done = 0;
        while (true) {
            if (thread_idx == 0)
                shard = __hip_atomic_fetch_add(&control.progress->dispatch_next, 1u,
                                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __syncthreads();
            const uint32_t shard_id = __builtin_amdgcn_readfirstlane(shard);
            if (shard_id >= num_dispatch_ctas) break;
            for (uint32_t i = thread_idx; i < smem_uniform.num_experts; i += kNumThreads)
                smem_expert_count[i] = 0;
            __syncthreads();

            auto read_topk_idx = [&]<bool ClearEmpty>(auto process) {
                #pragma unroll
                for (uint32_t i = (shard_id * kNumTotalWarps + warp_idx) * kNumTokensPerWarp;
                     i < static_cast<uint32_t>(num_tokens);
                     i += num_dispatch_ctas * kNumTotalWarps * kNumTokensPerWarp) {
                    bool empty = false;
                    int expert_idx = -1;
                    if (i + (lane / kNumTopk) < static_cast<uint32_t>(num_tokens) && lane < kNumActivateLanes) {
                        const auto id = slices.input_topk_idx_buffer.get_data_buffer<int64_t>(i)[lane];
                        expert_idx = kDynamic && uint64_t(id) >= workspace.num_experts ? -1 : static_cast<int>(id);
                        if (expert_idx >= 0)
                            process(i * kNumTopk + lane, expert_idx);
                        else
                            empty = true;
                    }
                    if constexpr (ClearEmpty && !kDynamic && kCombine != CombineType::Bf16) {
                        // Negative routes have no remote producer. Clear only
                        // those local slots before dispatch_done is published.
                        // Zero the FP8 data too, as stale bytes may encode NaN.
                        uint64_t mask = __ballot(empty);
                        while (mask) {
                            const uint32_t bit = __ffsll(static_cast<unsigned long long>(mask)) - 1;
                            const uint64_t slot = uint64_t(i) * kNumTopk + bit;
                            using Word = vec<uint32_t, 4>;
                            static_assert(Layout::kRowBytes % sizeof(Word) == 0);
                            auto* row = reinterpret_cast<Word*>(
                                slices.combine_token_buffer.base + slot * Layout::kRowBytes);
                            #pragma unroll
                            for (uint32_t j = lane; j < Layout::kRowBytes / sizeof(Word); j += kWarpSize)
                                row[j] = Word{0u, 0u, 0u, 0u};
                            mask &= mask - 1;
                        }
                    }
                }
            };

            // ① Count tokens per expert
            read_topk_idx.template operator()<false>([&](uint32_t token_topk_idx, int expert_idx) {
                __hip_atomic_fetch_add(smem_expert_count + expert_idx, 1u,
                                       __ATOMIC_RELAXED, __memory_scope_work_group);
            });
            __syncthreads();

            // ② Stake out per-expert SM offsets
            for (uint32_t i = thread_idx; i < smem_uniform.num_experts; i += kNumThreads) {
                const uint64_t send_value = (1ull << 32) | static_cast<uint64_t>(smem_expert_count[i]);
                smem_expert_count[i] = static_cast<uint32_t>(
                    atomicAdd_system(reinterpret_cast<unsigned long long*>(
                        workspace.get_expert_send_count_ptr(i)), send_value));
            }
            __syncthreads();

            // ③ Write source token-topk indices to remote ranks
            read_topk_idx.template operator()<true>([&](uint32_t token_topk_idx, int expert_idx) {
                const auto dst_rank_idx = expert_idx / num_experts_per_rank;
                const auto dst_local_expert_idx = expert_idx % num_experts_per_rank;
                const auto dst_slot = __hip_atomic_fetch_add(smem_expert_count + expert_idx, 1u,
                                       __ATOMIC_RELAXED, __memory_scope_work_group);
                const auto dst_ptr = workspace.get_src_token_topk_idx_ptr(
                    dst_local_expert_idx, sym.rank_idx, dst_slot);
                *static_cast<uint32_t*>(sym_map(const_cast<uint32_t*>(dst_ptr), dst_rank_idx)) = token_topk_idx;
            });

            ++done;
            __syncthreads();  // all waves finished using the shard histogram
        }
        if (done) {
            __threadfence_system();
            __syncthreads();
            if (thread_idx == 0)
                __hip_atomic_fetch_add(&control.progress->dispatch_done, done,
                                       __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    if (logical_id == 0) {
        if constexpr (kPreparedDispatch) {
            prepare_dispatch::publish(workspace, control.l1_arrival, num_dispatch_ctas);
        } else {
            wait_for_work(&control.progress->dispatch_done, num_dispatch_ctas);
        }
        rank_barrier</*SpinTrap=*/0, kWatchdog>(signal_buffers, rank_idx, num_ranks,
                                           2 * workspace.slot, watchdog);
        __syncthreads();
        __threadfence_system();

        // Every source contributes exactly one row, including zero counts.
        // Cache in LDS before summing. Only this admitted CTA ever reads the
        // peers' send_count, and all reads finish before pull_ready.
        for (uint32_t i = thread_idx; i < smem_uniform.num_experts; i += kNumThreads) {
            const uint32_t src = i / num_experts_per_rank;
            const uint32_t e = i % num_experts_per_rank;
            auto* ptr = workspace.get_expert_send_count_ptr(rank_idx * num_experts_per_rank + e);
            auto* remote = reinterpret_cast<uint64_t*>(sym_map(ptr, src));
            const uint32_t n = __hip_atomic_load(remote, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            smem_expert_count[i] = n;
            workspace.get_expert_recv_count_ptr()[i] = n;
        }
        __syncthreads();
        if (thread_idx < static_cast<uint32_t>(num_experts_per_rank)) {
            uint32_t sum = 0;
            for (int src = 0; src < num_ranks; ++src)
                sum += smem_expert_count[src * num_experts_per_rank + thread_idx];
            __hip_atomic_store(workspace.get_expert_recv_count_sum_ptr(thread_idx),
                               (uint64_t(num_ranks) << 32) | sum,
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        __threadfence();
        __syncthreads();
        if (thread_idx == 0)
            __hip_atomic_store(&control.progress->pull_ready, 1u,
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    wait_for_work(&control.progress->pull_ready, 1);
    w4a8_stamp_span(block_span, thread_idx, block_id, &W4A8BlockSpan::t_pull_go);
    watchdog_mark<kWatchdog>(watchdog, 10);

    // Each wave claims chunks of real rows, excluding physical M64 padding.
    scheduler.fetch_expert_recv_count();

    // The dispatch histogram is dead after pull_ready. Reuse that LDS for
    // the local copy of the source counts.
    uint32_t* smem_recv_count = smem_expert_count;
    for (uint32_t i = thread_idx; i < smem_uniform.num_experts; i += kNumThreads)
        smem_recv_count[i] = static_cast<uint32_t>(workspace.get_expert_recv_count_ptr()[i]);
    __syncthreads();

    // SymBuffer::map loads peer_buffer_ptrs[] from the
    // sym_buffer header (uncached global) on every call, one round trip
    // per map. Lane j keeps peer[j] - peer[me] for rank j (and j + 64 in the
    // second slot). The callback takes it with readlane on a uniform rank.
    int64_t peer_delta[kMaxRanksPerLane];
    {
        const uint8_t* self_base = sym.peer_buffer_ptrs[sym.rank_idx];
        #pragma unroll
        for (uint32_t i = 0; i < kMaxRanksPerLane; ++i) {
            const uint32_t j = i * 64 + lane;
            peer_delta[i] = (i < smem_uniform.ranks_per_lane &&
                             j < static_cast<uint32_t>(num_ranks))
                ? static_cast<int64_t>(reinterpret_cast<uintptr_t>(sym.peer_buffer_ptrs[j]) -
                                       reinterpret_cast<uintptr_t>(self_base))
                : 0;
        }
    }
    auto peer_delta_of = [&](uint32_t rank) -> int64_t {
        const uint32_t r = __builtin_amdgcn_readfirstlane(rank);
        uint64_t sel = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kMaxRanksPerLane; ++i)
            if (r / 64 == i) sel = static_cast<uint64_t>(peer_delta[i]);
        const uint32_t lo = __builtin_amdgcn_readlane(static_cast<uint32_t>(sel), r % 64);
        const uint32_t hi = __builtin_amdgcn_readlane(static_cast<uint32_t>(sel >> 32), r % 64);
        return static_cast<int64_t>((static_cast<uint64_t>(hi) << 32) | lo);
    };

    // A Combine row starts on an eight-byte boundary. Store its byte
    // offset and the three-bit EP8 source rank in one local word.
    // Pull publishes the route with the physical M64 arrival count.
    // L2 reads it after all L1 panels for the folded tile are ready.
    using ReturnRow = uint32_t;
    auto return_rows = [&]() {
        // Reuse the BF16 staging buffer (9216 bytes per pool row).
        // Skip the 48 FP32 expert peaks and padding. Index by physical
        // row so that Pull and L2 agree across per-expert padding.
        const auto raw = reinterpret_cast<uintptr_t>(slices.l1_output_buffer.base) + 256u;
        return reinterpret_cast<ReturnRow*>((raw + 7u) & ~uintptr_t(7));
    };
    auto store_return_row = [&](uint32_t pool, uint32_t rank, uint32_t token,
                                uint32_t kidx) {
        const uint32_t offset = (token * kNumTopk + kidx) * Layout::kRowBytes;
        return_rows()[pool] = offset | rank;
    };

    // The nontemporal P2P builtins require a native 16-byte vector.
    using vec4i = __attribute__((__vector_size__(16))) int32_t;
    constexpr uint32_t kNumInt4 = kDynamic ? kWarpSize : Problem::kHidden / 16;
    constexpr uint32_t kPullIters = kNumInt4 / kWarpSize;
    static_assert(kNumInt4 % kWarpSize == 0,
                  "token pull iters must cover kHidden");
    auto run_pull = [&](uint32_t expert_begin, uint32_t expert_end, uint32_t* pull_next) {
        // Pull uses the same workspace slot and metadata bases on every ticket.
        const uint32_t* idx_base = kMatrix ?
            w4a8_uniform_ptr(workspace.get_src_token_topk_idx_ptr()) : nullptr;
        auto* meta_base = kMatrix ? w4a8_uniform_ptr(workspace.get_token_src_metadata_ptr()) : nullptr;
        const uint32_t idx_stride = workspace.num_max_recv_tokens_per_expert;
        int      cached_expert_idx = -1;
        uint32_t stored_rank_count[kMaxRanksPerLane] = {};

        // The single-row path defers stores until the next index load
        // and flushes the last pending row at the end of each segment.
        bool     has_pending = false;
        constexpr bool matrix_pull = kPairM && wfp4a8::w8::kMatrixLayout<kVariant, false>;
        // V4.1 claims two rows per wave and copies both in K8 order.
        // The runtime flag can also pair copies without pairing claims.
        constexpr bool kPairClaim = kFastM144 && matrix_pull;
        constexpr bool kPullPairs = !kDynamic && ((DG_W4A8_RUNTIME_OPT & 2) != 0 || kPairClaim);
        bool pending_matrix = false;
        uint32_t pend_block = 0, pend_pool_token = 0;
        uint32_t pend_rank = 0, pend_src_token = 0, pend_topk = 0;
        float    pend_sf = 0.0f, pend_w = 0.0f;
        vec4i    pend_buf[kPullIters];
        vec4i*   pend_dst[kPullIters];

        // Resolve each route independently. The next row can belong
        // to a different expert with a different padded pool base.
        struct PullToken { uint32_t rank, src, topk, pool, block; };
        PullToken first_token{};
        bool has_first_token = false;
        auto pull_pair = [&](PullToken a, PullToken b, bool second) {
            if constexpr (kPullPairs) {
                // Issue both peer reads before waiting for payloads and scales.
                const int64_t da = peer_delta_of(a.rank), db = peer_delta_of(b.rank);
                const auto* pa = reinterpret_cast<const vec4i*>(
                    reinterpret_cast<const uint8_t*>(slices.input_token_buffer.get_data_buffer(a.src)) + da);
                const auto* pb = reinterpret_cast<const vec4i*>(
                    reinterpret_cast<const uint8_t*>(slices.input_token_buffer.get_data_buffer(b.src)) + db);
                vec4i va[kPullIters], vb[kPullIters];
                #pragma unroll
                for (uint32_t k = 0; k < kPullIters; ++k) {
                    const uint32_t j = lane + k * kWarpSize;
                    va[k] = __builtin_nontemporal_load(pa + j);
                    if (second) vb[k] = __builtin_nontemporal_load(pb + j);
                }
                float sa = 0, sb = 0, wa = 0, wb = 0;
                if (lane == 0) {
                    sa = __builtin_nontemporal_load(reinterpret_cast<const float*>(
                        reinterpret_cast<const uint8_t*>(slices.input_sf_buffer.get_data_buffer<float>(a.src)) + da));
                    if (second)
                        sb = __builtin_nontemporal_load(reinterpret_cast<const float*>(
                            reinterpret_cast<const uint8_t*>(slices.input_sf_buffer.get_data_buffer<float>(b.src)) + db));
                    if constexpr ((DG_W4A8_RUNTIME_OPT & 4) == 0) {
                        wa = __builtin_nontemporal_load(reinterpret_cast<const float*>(
                            reinterpret_cast<const uint8_t*>(
                                slices.input_topk_weights_buffer.get_data_buffer<float>(a.src) + a.topk) + da));
                        if (second)
                            wb = __builtin_nontemporal_load(reinterpret_cast<const float*>(
                                reinterpret_cast<const uint8_t*>(
                                    slices.input_topk_weights_buffer.get_data_buffer<float>(b.src) + b.topk) + db));
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                __builtin_amdgcn_sched_barrier(0);

                auto* qa = reinterpret_cast<vec4i*>(slices.l1_token_buffer.get_data_buffer<uint8_t>(a.pool));
                auto* qb = reinterpret_cast<vec4i*>(slices.l1_token_buffer.get_data_buffer<uint8_t>(b.pool));
                #pragma unroll
                for (uint32_t k = 0; k < kPullIters; ++k) {
                    const uint32_t j = lane + k * kWarpSize;
                    __builtin_nontemporal_store(va[k], qa + j);
                    if (second) __builtin_nontemporal_store(vb[k], qb + j);
                }
                if (lane == 0) {
                    __builtin_nontemporal_store(sa, slices.l1_sf_buffer.get_data_buffer<float>(a.pool));
                    if constexpr ((DG_W4A8_RUNTIME_OPT & 4) == 0)
                        __builtin_nontemporal_store(wa, slices.l1_topk_weights_buffer.get_data_buffer<float>(a.pool));
                    if constexpr (kStoreReturnRow) {
                        store_return_row(a.pool, a.rank, a.src, a.topk);
                    } else {
                        auto* ma = workspace.get_token_src_metadata_ptr(a.pool);
                        ma->rank_idx = a.rank;
                        ma->token_idx = a.src;
                        ma->topk_idx = a.topk;
                    }
                    if (second) {
                        __builtin_nontemporal_store(sb, slices.l1_sf_buffer.get_data_buffer<float>(b.pool));
                        if constexpr ((DG_W4A8_RUNTIME_OPT & 4) == 0)
                            __builtin_nontemporal_store(wb, slices.l1_topk_weights_buffer.get_data_buffer<float>(b.pool));
                        if constexpr (kStoreReturnRow) {
                            store_return_row(b.pool, b.rank, b.src, b.topk);
                        } else {
                            auto* mb = workspace.get_token_src_metadata_ptr(b.pool);
                            mb->rank_idx = b.rank;
                            mb->token_idx = b.src;
                            mb->topk_idx = b.topk;
                        }
                    }
                }

                // Drain all lanes' stores before lane 0 publishes either row.
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                __builtin_amdgcn_sched_barrier(0);
                if (lane == 0) {
                    // Combine releases only when both rows share one physical M64.
                    const bool together = kPairClaim && second && a.block == b.block;
                    __hip_atomic_fetch_add(control.l1_arrival + a.block, together ? 2u : 1u,
                                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    if (second && !together)
                        __hip_atomic_fetch_add(control.l1_arrival + b.block, 1u,
                                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
        };

        auto store_pending = [&]() {
            if (!has_pending) return;
            // Keep K8 order through Pull for FP8 matrix inputs. Short tails
            // gather the two halves in read_a. Other paths still convert
            // when the source and destination column layouts differ.
            const bool source_matrix = kCombine != CombineType::Bf16 ? matrix_pull : (kHidden == 5120 && matrix_input);
            if ((kCombine == CombineType::Bf16 || !matrix_pull) && pending_matrix != source_matrix) {
                using pair_t = __attribute__((__vector_size__(8))) int32_t;
                auto* row = reinterpret_cast<pair_t*>(
                    slices.l1_token_buffer.get_data_buffer<uint8_t>(pend_pool_token));
                #pragma unroll
                for (uint32_t k = 0; k < kPullIters; ++k) {
                    const uint32_t j = lane + k * kWarpSize;
                    const uint32_t dst = (j / 4) * 8 +
                        (source_matrix ? (((j & 1) << 2) + ((j & 2) >> 1)) : (j & 3));
                    const auto v = pend_buf[k];
                    __builtin_nontemporal_store(pair_t{v[0], v[1]}, row + dst);
                    __builtin_nontemporal_store(pair_t{v[2], v[3]}, row + dst + (source_matrix ? 2 : 4));
                }
            } else {
                #pragma unroll
                for (uint32_t k = 0; k < kPullIters; ++k)
                    __builtin_nontemporal_store(pend_buf[k], pend_dst[k]);
            }
            if (lane == 0) {
                __builtin_nontemporal_store(pend_sf, slices.l1_sf_buffer.get_data_buffer<float>(pend_pool_token));
                if constexpr ((DG_W4A8_RUNTIME_OPT & 4)==0)
                    __builtin_nontemporal_store(pend_w, slices.l1_topk_weights_buffer.get_data_buffer<float>(pend_pool_token));
                if constexpr (kStoreReturnRow) {
                    store_return_row(pend_pool_token, pend_rank, pend_src_token,
                                     pend_topk);
                } else {
                    auto* meta = (kMatrix ? meta_base + pend_pool_token : workspace.get_token_src_metadata_ptr(pend_pool_token));
                    meta->rank_idx = pend_rank;
                    meta->token_idx = pend_src_token;
                    meta->topk_idx = pend_topk;
                }
            }
        };
        auto release_pending = [&]() {
            if (!has_pending) return;
            // Retire every lane's payload and metadata stores before lane 0
            // publishes arrival, including the final row with no next load.
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
            if (lane == 0)
                __hip_atomic_fetch_add(
                    (control.l1_arrival + pend_block), 1,
                    __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            has_pending = false;
        };
        scheduler.template for_each_pulled_token<kPairClaim>(
            expert_begin, expert_end, pull_next,
            [&](uint32_t cur_expert, uint32_t token_idx_in_expert,
                uint32_t pool_token_idx, uint32_t pool_block_idx, uint32_t rows_in_expert) {
            const int current_expert_idx = static_cast<int>(cur_expert);
            if (cached_expert_idx != current_expert_idx) {
                cached_expert_idx = current_expert_idx;
                #pragma unroll
                for (uint32_t i = 0; i < kMaxRanksPerLane; ++i) {
                    if (i >= smem_uniform.ranks_per_lane) break;
                    const uint32_t j = i * 64 + lane;
                    stored_rank_count[i] = j < static_cast<uint32_t>(num_ranks) ?
                        smem_recv_count[j * static_cast<uint32_t>(num_experts_per_rank) +
                                        static_cast<uint32_t>(current_expert_idx)] : 0;
                }
            }

            // Round-robin rank selection
            uint32_t current_rank_in_expert_idx = 0;
            uint32_t remaining[kMaxRanksPerLane];
            #pragma unroll
            for (uint32_t i = 0; i < kMaxRanksPerLane; ++i)
                remaining[i] = stored_rank_count[i];
            uint32_t offset = 0;
            uint32_t slot_idx = token_idx_in_expert;
            uint32_t token_idx_in_rank = 0;

            // Rotate among the source ranks still holding rows for this expert.
            // Short ranks drop out once their last round is complete.
            const bool ep8_rr = kMatrix && num_ranks == 8;
            // For these rounds all eight ranks still have a token.
            if (ep8_rr && __ballot(stored_rank_count[0] > (token_idx_in_expert >> 3)) == 0xffull) {
                current_rank_in_expert_idx = token_idx_in_expert & 7u;
                token_idx_in_rank = token_idx_in_expert >> 3;
            } else if (ep8_rr) {
                // P(h) = sum_j min(c_j, h) tickets precede round h.
                // Rank i participates in the ticket's round iff ticket < P(c_i).
                const uint32_t c = stored_rank_count[0];
                uint32_t end_ticket = 0;
                #pragma unroll
                for (uint32_t j = 0; j < 8; ++j)
                    end_ticket += constexpr_min(c, static_cast<uint32_t>(
                        __builtin_amdgcn_readlane(c, j)));
                const bool active = token_idx_in_expert < end_ticket;
                const uint32_t mask = static_cast<uint32_t>(__ballot(active));
                const uint32_t width = __popc(mask);
                // Each inactive rank has contributed exactly c_j tickets.
                const uint32_t retired = active ? 0u : c;
                uint32_t used = 0;
                #pragma unroll
                for (uint32_t j = 0; j < 8; ++j)
                    used += static_cast<uint32_t>(__builtin_amdgcn_readlane(retired, j));
                const uint32_t rest = token_idx_in_expert - used;
                token_idx_in_rank = rest / width;
                const uint32_t wanted = rest - token_idx_in_rank * width;
                const uint32_t pos = __popc(mask & ((1u << (lane & 7u)) - 1u));
                const uint32_t chosen = static_cast<uint32_t>(__ballot(active && pos == wanted));
                current_rank_in_expert_idx = __ffs(chosen) - 1;
            } else {
                while (true) {
                    uint32_t num_actives_in_lane = 0;
                    uint32_t min_in_lane = 0xffffffff;
                    #pragma unroll
                    for (uint32_t i = 0; i < kMaxRanksPerLane; ++i) {
                        if (i >= smem_uniform.ranks_per_lane) break;
                        num_actives_in_lane += (remaining[i] > 0);
                        if (remaining[i] > 0)
                            min_in_lane = constexpr_min(min_in_lane, remaining[i]);
                    }
                    const uint32_t num_active_ranks = warp_reduce_sum(num_actives_in_lane);
                    const uint32_t length = warp_reduce_min(min_in_lane);
                    const uint32_t num_round_tokens = length * num_active_ranks;
                    if (slot_idx < num_round_tokens) {
                        const uint32_t slot_idx_in_round = slot_idx % num_active_ranks;
                        uint32_t num_seen = 0;
                        current_rank_in_expert_idx = 0;
                        #pragma unroll
                        for (uint32_t i = 0; i < kMaxRanksPerLane; ++i) {
                            if (i >= smem_uniform.ranks_per_lane) break;
                            // Each ballot already covers one independent group of 64 ranks.
                            unsigned long long mask = __ballot(remaining[i] > 0);
                            const uint32_t num_active_lanes = __popcll(mask);
                            if (slot_idx_in_round >= num_seen && slot_idx_in_round < num_seen + num_active_lanes) {
                                for (uint32_t s = 0; s < slot_idx_in_round - num_seen; ++s)
                                    mask &= mask - 1;
                                current_rank_in_expert_idx = i * 64 + (__ffsll(mask) - 1);
                            }
                            num_seen += num_active_lanes;
                        }
                        token_idx_in_rank = offset + (slot_idx / num_active_ranks);
                        break;
                    }
                    slot_idx -= num_round_tokens;
                    offset += length;
                    #pragma unroll
                    for (uint32_t i = 0; i < kMaxRanksPerLane; ++i) {
                        if (i >= smem_uniform.ranks_per_lane) break;
                        remaining[i] -= constexpr_min(remaining[i], length);
                    }
                }
            }

            const uint32_t src_token_topk_idx = kMatrix ?
                idx_base[static_cast<uint64_t>(cur_expert) * num_ranks * idx_stride +
                         current_rank_in_expert_idx * idx_stride + token_idx_in_rank] :
                *workspace.get_src_token_topk_idx_ptr(
                    current_expert_idx, current_rank_in_expert_idx, token_idx_in_rank);
            const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
            const uint32_t src_topk_idx  = src_token_topk_idx % kNumTopk;

            if constexpr (kDynamic) {
                // A 512-column tail occupies half a wave. Publish the row
                // only after all active lanes have completed their stores.
                const auto rank = current_rank_in_expert_idx;
                const int64_t delta = peer_delta_of(rank);
                const auto* src = slices.input_token_buffer.get_data_buffer<uint8_t>(src_token_idx) + delta;
                auto* dst = slices.l1_token_buffer.get_data_buffer<vec4i>(pool_token_idx);
                if (matrix_input) {
                    // Undo the producer's K8 permutation before the generic GEMM.
                    auto* linear = reinterpret_cast<uint2*>(dst);
                    for (uint32_t col = lane * 8; col < kHidden; col += kWarpSize * 8)
                        linear[col / 8] = *reinterpret_cast<const uint2*>(src + w8::matrix_column(col));
                } else {
                    for (uint32_t i = lane; i < kHidden / 16; i += kWarpSize)
                        dst[i] = __builtin_nontemporal_load(reinterpret_cast<const vec4i*>(src) + i);
                }
                if (lane == 0) {
                    const auto* sf = slices.input_sf_buffer.get_data_buffer<uint8_t>(src_token_idx) + delta;
                    *slices.l1_sf_buffer.get_data_buffer<float>(pool_token_idx) = *reinterpret_cast<const float*>(sf);
                    auto* meta = workspace.get_token_src_metadata_ptr(pool_token_idx);
                    meta->rank_idx = rank;
                    meta->token_idx = src_token_idx;
                    meta->topk_idx = src_topk_idx;
                }
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                if (lane == 0)
                    __hip_atomic_fetch_add(control.l1_arrival + pool_block_idx, 1u,
                                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                return;
            }

            if constexpr (kPullPairs) {
                PullToken current{current_rank_in_expert_idx, src_token_idx, src_topk_idx,
                                  pool_token_idx, pool_block_idx};
                if (!has_first_token) {
                    first_token = current;
                    has_first_token = true;
                } else {
                    pull_pair(first_token, current, true);
                    has_first_token = false;
                }
                return;
            }

            // KA-W4A8-PULL-DEFER: the previous token's stores issue behind this
            // token's index load.
            store_pending();

            // KA-W4A8-PULL-PEER-REG: same address as sym.map(ptr, rank), without
            // reloading peer_buffer_ptrs[]. The rank is wave-uniform.
            const int64_t src_delta = peer_delta_of(current_rank_in_expert_idx);
            auto remote_of = [&](const void* p) -> const uint8_t* {
                return static_cast<const uint8_t*>(p) + src_delta;
            };
            const uint8_t* remote_token_ptr =
                remote_of(slices.input_token_buffer.get_data_buffer(src_token_idx));
            uint8_t* local_l1_ptr = slices.l1_token_buffer.get_data_buffer<uint8_t>(pool_token_idx);
            // KA-W4A8-PULL-BURST: one tmp lets RA reuse one vec4 and emit
            // load/wait/store. Keep the token results and dst pointers live
            // across the barrier so the flat_loads issue before one vmcnt(0).
            // The SF and topk weight loads join the same burst (lane 0 loads,
            // lane 0 stores after the wait).
            vec4i buf[kPullIters];
            vec4i* dst[kPullIters];
            const float* remote_sf_ptr = reinterpret_cast<const float*>(
                remote_of(slices.input_sf_buffer.get_data_buffer<float>(src_token_idx)));
            const float* remote_weight_ptr = reinterpret_cast<const float*>(
                remote_of(slices.input_topk_weights_buffer.get_data_buffer<float>(0) + src_token_topk_idx));
            // Consume the index before the lane-0 arrival atomic so that a
            // compiler-generated index wait cannot also serialize the atomic.
            asm volatile("" :: "v"(src_token_topk_idx));
            release_pending();
            #pragma unroll
            for (uint32_t k = 0; k < kPullIters; ++k) {
                const uint32_t i = lane + k * kWarpSize;
                dst[k] = reinterpret_cast<vec4i*>(local_l1_ptr) + i;
                buf[k] = __builtin_nontemporal_load(
                    reinterpret_cast<const vec4i*>(remote_token_ptr) + i);
            }
            // Lane 0 only: an all-lane load of one uncached remote address
            // is not merged into one request.
            float sf_val = 0.0f;
            float w_val = 0.0f;
            if (lane == 0) {
                sf_val = __builtin_nontemporal_load(remote_sf_ptr);
                if constexpr ((DG_W4A8_RUNTIME_OPT & 4)==0)
                    w_val = __builtin_nontemporal_load(remote_weight_ptr);
            }
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
            // KA-W4A8-PULL-DEFER: hold this token; the next callback (or the
            // flush below) stores and releases it.
            #pragma unroll
            for (uint32_t k = 0; k < kPullIters; ++k) {
                pend_buf[k] = buf[k];
                pend_dst[k] = dst[k];
            }
            if constexpr (matrix_pull) {
                // M128 and M144 both take K8 order. A non-initial final
                // 1..16 rows belong to the preceding merged ticket.
                const uint32_t total = rows_in_expert;
                const uint32_t left = total - (token_idx_in_expert / 128) * 128;
                pending_matrix = left > 80 ||
                    (token_idx_in_expert >= 128 && left <= kW8MergedTailRows);
                if constexpr (kFoldRows) {
                    const uint32_t d = wfp4a8_fold_width(total);
                    if (d != 0u || wfp4a8_ten_count<kFastM144>(total) != 0u)
                        pending_matrix = true;
                }
            }
            pend_sf = sf_val;
            pend_w = w_val;
            pend_block = pool_block_idx;
            pend_pool_token = pool_token_idx;
            pend_rank = current_rank_in_expert_idx;
            pend_src_token = src_token_idx;
            pend_topk = src_topk_idx;
            has_pending = true;
            });
        if constexpr (kPullPairs) {
            // An odd final row has no partner in this segment.
            if (has_first_token) pull_pair(first_token, first_token, false);
        } else {
            store_pending();
            release_pending();
        }
    };

    // P=0 assigns the full range to the cooperative prefix.
    // Logical CTA 0 can drain the entire suffix even if no other CTA enters.
    const uint32_t epr_u = static_cast<uint32_t>(num_experts_per_rank);
    const uint32_t pull_ctas_u = static_cast<uint32_t>(pull_ctas);
    const uint32_t split = pull_ctas_u == 0 ? epr_u
        : constexpr_min(static_cast<uint32_t>(prepull_experts), epr_u);
    // With one prefix expert, let dedicated workers pull from row zero.
    // Other CTAs can claim L1 tickets while waiting for their input blocks.
    // Larger prefixes still use both queues.
    // In V4.1 Prefill, the second half of the grid gets a
    // priority boost during setup and epilogues. Reset priority before
    // inter-CTA waits. Correctness does not depend on block placement.
    const bool stream_pull = kFastM144 && split == 1 && pull_ctas_u != 0 &&
        num_ranks == 8 && num_tokens == num_max_tokens_per_rank &&
        (num_tokens == 4096 || num_tokens == 8192);
    if (!stream_pull)
        run_pull(0, split, &control.progress->pull_next[0]);
    // With two CTAs per CU, corresponding blocks in the two grid halves
    // usually share a CU. Use this placement only as a scheduling hint.
    // Logical CTA 0 is admitted and can drain both Pull and L1 by itself.
    const uint32_t half_grid = num_ctas / 2u;
    const bool front_worker = block_id < half_grid && (block_id & 1u) == 0;
    const bool split_roles = kMatrix && !kWatchdog && num_ranks == 8 &&
        num_tokens == num_max_tokens_per_rank &&
        (num_tokens == 2048 || num_tokens == 4096 || num_tokens == 8192) &&
        (num_ctas % 2u == 0) && pull_ctas_u != 0 && pull_ctas_u < half_grid;
    const bool suffix_pull = split_roles
        ? logical_id == 0 || (block_id >= half_grid && block_id - half_grid + 1u < pull_ctas_u)
        : logical_id < pull_ctas_u;
    const uint32_t suffix_begin = stream_pull ? 0u : split;
    if (suffix_pull && suffix_begin < epr_u)
        run_pull(suffix_begin, epr_u, &control.progress->pull_next[1]);

    // A suffix producer can enter L2 early if another CTA can advance L1.
    __shared__ uint32_t run_l1;
    if constexpr (kPairM) {
        if (thread_idx == 0) {
            if (split_roles) {
                run_l1 = !suffix_pull || logical_id == 0;
            } else {
                run_l1 = logical_id >= pull_ctas_u ||
                    (logical_id == 0 && __hip_atomic_load(&control.progress->entry_id,
                        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) <= pull_ctas_u);
            }
        }
    }

    // L1 waits for its own input rows via l1_arrival_count.
    __syncthreads();

    w4a8_stamp_span(block_span, thread_idx, block_id, &W4A8BlockSpan::t_l1_enter);
    // L1 tickets describe one expert, M block and group of N panels.
    auto run_l1_tile = [&](uint32_t expert_idx, uint32_t m_blk, uint32_t n_grp) {
        const uint32_t n_blk = n_grp * kL1NGroup;
        const auto folded = scheduler.resolve_m_tile(m_blk);
        const uint32_t valid_m = folded.valid;
        if constexpr (kPairM) {
            if (valid_m == 0) return;
        }
        // Physical data rows and logical L2 ready masks are different
        // coordinate spaces. Both GEMMs use the same contiguous data rows.
        const uint32_t pool_block_idx = scheduler.get_current_pool_block_offset() + m_blk;
        const uint32_t m_idx = pool_block_idx * BLOCK_M + folded.bias;

        watchdog_mark<kWatchdog>(watchdog, 20, expert_idx, m_blk, n_blk);
        if constexpr (kFastM144) {
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_setprio 0" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
        }
        // ============ L1 GEMM ============
        if constexpr (kFastM144) {
            // Up to three physical M64 counters cover one folded tile.
            // Each participating lane acquires a different counter.
            const uint32_t first = m_idx / BLOCK_M;
            const uint32_t count = (m_idx % BLOCK_M + valid_m + BLOCK_M - 1) / BLOCK_M;
            if (epilogue_warp_idx == 0 && lane < count && valid_m != 0) {
                const uint32_t block = first + lane;
                const uint32_t expected = constexpr_min(BLOCK_M, folded.expert_rows -
                    (block - scheduler.get_current_pool_block_offset()) * BLOCK_M);
                while (__hip_atomic_load(control.l1_arrival + block, __ATOMIC_ACQUIRE,
                                           __HIP_MEMORY_SCOPE_SYSTEM) != expected)
                    __builtin_amdgcn_s_sleep(0);
            }
        } else if (epilogue_warp_idx == 0 && lane == 0) {
            const uint32_t pull_block_idx = kFoldRows ? m_idx / BLOCK_M : pool_block_idx;
            volatile const uint32_t* vptr = (control.l1_arrival + pull_block_idx);
            const uint32_t expected = valid_m < BLOCK_M ? valid_m : BLOCK_M;
            watchdog_mark<kWatchdog>(watchdog, 5, expert_idx, m_blk, pool_block_idx, vptr, expected);
            while (__hip_atomic_load(vptr, __ATOMIC_ACQUIRE,
                                      __HIP_MEMORY_SCOPE_SYSTEM) != expected) {
                __builtin_amdgcn_s_sleep(0);
                prof_snop_run<2>();  // KA-PROF-SNOP L1wait
            }
            if constexpr (kPairM) {
                if (valid_m > BLOCK_M) {
                    const uint32_t expected_second = constexpr_min(valid_m - BLOCK_M, BLOCK_M);
                    watchdog_mark<kWatchdog>(watchdog, 5, expert_idx, m_blk,
                        pool_block_idx + 1, vptr + 1, expected_second);
                    while (__hip_atomic_load(vptr + 1, __ATOMIC_ACQUIRE,
                                             __HIP_MEMORY_SCOPE_SYSTEM) != expected_second) {
                        __builtin_amdgcn_s_sleep(0);
                    }
                }
                if (valid_m > 2 * BLOCK_M) {
                    // Pull counts the entire last physical block, which
                    // may also contain rows of the next folded tile.
                    const uint32_t expected_third = kFoldRows
                        ? constexpr_min(BLOCK_M, folded.expert_rows -
                            (m_blk + (folded.bias / BLOCK_M) + 2u) * BLOCK_M)
                        : valid_m - 2 * BLOCK_M;
                    watchdog_mark<kWatchdog>(watchdog, 5, expert_idx, m_blk,
                        pool_block_idx + 2, vptr + 2, expected_third);
                    while (__hip_atomic_load(vptr + 2, __ATOMIC_ACQUIRE,
                                             __HIP_MEMORY_SCOPE_SYSTEM) != expected_third) {
                        __builtin_amdgcn_s_sleep(0);
                    }
                }
            }
            watchdog_mark<kWatchdog>(watchdog, 20, expert_idx, m_blk, n_blk);
        }
        __syncthreads();

        if (valid_m == 0) {
            __syncthreads();
            return;
        }

        if constexpr (kFastM144) {
            __builtin_amdgcn_sched_barrier(0);
            if (blockIdx.x >= gridDim.x / 2u) asm volatile("s_setprio 1" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
        }
        // L1 GEMM setup
        const char* matrixA = reinterpret_cast<const char*>(
            slices.l1_token_buffer.get_data_buffer(m_idx));
        // HIPC N32 packed B: expert = N*K/2 bytes; n_blk = 32*BLOCK_N bytes.
        constexpr uint32_t kPackedBytesPerNBlockL1 = 32u * BLOCK_N;
        const char* matrixB = reinterpret_cast<const char*>(
            l1_weights
            + static_cast<uint64_t>(expert_idx) * (static_cast<uint64_t>(L1_SHAPE_N) * L1_SHAPE_K / 2)
            + static_cast<uint64_t>(n_blk) * kPackedBytesPerNBlockL1);
        if constexpr (kUseCache) {
            // Wave 4 starts at byte 0 of the cached tile. Assembly adds wave * 4096.
            if (valid_m >= wfp4a8::w8::kCacheMinRows && threadIdx.x >= 256)
                matrixB += uint64_t(Problem::kEPR) * L1_SHAPE_N * L1_SHAPE_K / 2 - 16384;
        }
        const float* matrixA_scale = slices.l1_sf_buffer.get_data_buffer<float>(m_idx);
        const float* matrixB_scale = l1_weights_scale + expert_idx * L1_SHAPE_N
            + n_blk * BLOCK_N;
        // Publish only after the complete FP8 group and its scale are visible.
        int8_t* y_i8 = slices.l2_token_buffer.get_data_buffer<int8_t>(m_idx);
        float* y_sf = slices.l2_sf_buffer.get_data_buffer<float>(m_idx);
        constexpr int32_t kOutColsPerNBlk = BLOCK_N / 2;
        // L1 writes one scale per L2 K group in every row.
        const int32_t kSfStride = static_cast<int32_t>(kNumL1Groups);

        if constexpr (kPairM) {
            wfp4a8::w8::l1<Problem, Tile, kFastM144, kUseCache>(
                reinterpret_cast<const int8_t*>(matrixA), reinterpret_cast<const int8_t*>(matrixB),
                matrixA_scale, matrixB_scale, valid_m, y_i8, y_sf, n_blk, smem_w4a8_a_lds,
                activation_clamp, fast_math);
        } else {
            if constexpr (kL1NGroup == 1) {
                gemm_wfp4a8_bm64_oneshot_silu_quant<BLOCK_M, BLOCK_N, BLOCK_K,
                                                    32, kNumTotalWarps, Tile::kPipeStage, kNumTotalWarps>(
                    reinterpret_cast<const int8_t*>(matrixA),
                    reinterpret_cast<const int8_t*>(matrixB),
                    matrixA_scale, matrixB_scale,
                    static_cast<int32_t>(valid_m),
                    static_cast<int>(L1_SHAPE_N),
                    static_cast<int>(L1_SHAPE_K),
                    y_i8, y_sf,
                    static_cast<int32_t>(n_blk) * kOutColsPerNBlk,
                    static_cast<int32_t>(n_blk),
                    static_cast<int32_t>(kIntermediateHidden),
                    kSfStride,
                    smem_w4a8_a_lds,
                    activation_clamp, kFastFp4Activation || fast_math);
            } else {
                gemm_wfp4a8_bm64_silu_quant_g768<BLOCK_M, BLOCK_N, BLOCK_K,
                                                 32, kNumTotalWarps, Tile::kPipeStage, kNumTotalWarps,
                                                 static_cast<int>(kL1NGroup)>(
                    reinterpret_cast<const int8_t*>(matrixA),
                    reinterpret_cast<const int8_t*>(matrixB),
                    matrixA_scale, matrixB_scale,
                    static_cast<int32_t>(valid_m),
                    static_cast<int>(L1_SHAPE_N),
                    static_cast<int>(L1_SHAPE_K),
                    y_i8, y_sf,
                    static_cast<int32_t>(n_grp) * (kOutColsPerNBlk * kL1NGroup),
                    static_cast<int32_t>(n_grp),
                    static_cast<int32_t>(kIntermediateHidden),
                    kSfStride,
                    smem_w4a8_a_lds,
                    w4a8_l1_cta_park,
                    activation_clamp, fast_math);
            }
        }

        // Signal L1 arrival (store-release, system scope)
        // asm volatile("s_setprio 1");
        __syncthreads();
        if (epilogue_warp_idx == 0 && lane == 0) {
            // One atomic publishes every N panel of this quantization group.
            constexpr uint64_t kMaskBits = (1ull << kL1NGroup) - 1ull;
            __hip_atomic_fetch_or(
                reinterpret_cast<uint64_t*>((control.l2_mask + pool_block_idx)),
                (kMaskBits << n_blk), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            if constexpr (kPairM && !kFoldRows) {
                if (valid_m > BLOCK_M)
                    __hip_atomic_fetch_or(control.l2_mask + pool_block_idx + 1,
                        (kMaskBits << n_blk), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                if (valid_m > 2 * BLOCK_M)
                    __hip_atomic_fetch_or(control.l2_mask + pool_block_idx + 2,
                        (kMaskBits << n_blk), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
    };
    if (!kPairM || run_l1) {
        if constexpr (kFastM144) {
            __builtin_amdgcn_sched_barrier(0);
            if (blockIdx.x >= gridDim.x / 2u) asm volatile("s_setprio 1" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
        }
        __shared__ uint32_t smem_l1_total;
        __shared__ uint32_t smem_l1_ticket;
        __shared__ uint32_t smem_l1_take;
        if (warp_idx == 0) {
            const uint32_t total = scheduler.l1_preempt_tile_count();
            if (lane == 0) smem_l1_total = total;
        }
        __syncthreads();
        // Give one quarter of the grid an early start on L2 without
        // changing the order or the release of any outstanding L1 work.
        const bool early_worker = kFastM144 ? (block_id >= half_grid && (block_id & 1u) == 0) : front_worker;
        const bool allow_early_l2 = split_roles && logical_id != 0 && early_worker;
        constexpr uint32_t kSwitchPercent = kFastM144 ? 86u : 65u;
        uint32_t* l1_ticket_ptr = control.l1_ticket;
        while (true) {
            if (warp_idx == 0 && lane == 0) {
                const uint32_t ticket = __hip_atomic_fetch_add(
                    l1_ticket_ptr, 1u, kFastM144 ? __ATOMIC_RELAXED : __ATOMIC_RELEASE,
                    kFastM144 ? __HIP_MEMORY_SCOPE_AGENT : __HIP_MEMORY_SCOPE_SYSTEM);
                smem_l1_ticket = ticket;
                smem_l1_take = ticket < smem_l1_total ? 1u : 0u;
            }
            __syncthreads();
            if (smem_l1_take == 0u) break;
            const bool enter_l2 = allow_early_l2 &&
                (kCombine != CombineType::Bf16 && kMatrix
                    ? smem_l1_ticket * 100u >= smem_l1_total * kSwitchPercent
                    : smem_l1_ticket >= smem_l1_total / 2u);
            uint32_t expert_idx = 0, m_blk = 0, n_grp = 0;
            const bool got = scheduler.claim_l1_preempt_tile(
                smem_l1_ticket, expert_idx, m_blk, n_grp);
            if (got) {
                if constexpr (kPairM)
                    run_l1_tile(__builtin_amdgcn_readfirstlane(expert_idx),
                        __builtin_amdgcn_readfirstlane(m_blk), __builtin_amdgcn_readfirstlane(n_grp));
                else
                    run_l1_tile(expert_idx, m_blk, n_grp);
            }
            // On a successful V4.1 ticket, the L1 store barrier already
            // separates this ticket's last read from the next claim.
            if (!kFastM144 || !got) __syncthreads();
            if (enter_l2) break;
        }
        if constexpr (kFastM144) {
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_setprio 0" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
        }
    }
    __syncthreads();
    w4a8_stamp_span(block_span, thread_idx, block_id, &W4A8BlockSpan::t_l1_exit);

    // Each L2 tile waits for its own L1 completion masks.
    // =====================================================================
    // MatrixOverlap divides the output into two N segments.
    // Each wave combines one 512-column panel at a time in the original
    // TopK order, with FP32 accumulation and a single BF16 conversion.
    constexpr bool kOverlap = kVariant == PrefillVariant::MatrixOverlap && (DG_W4A8_RUNTIME_OPT & 64) == 0;
    constexpr uint32_t kFrontN = kFastM144 ? 8 : 7;
    // Keep more CTAs on the final two L2 panels. Once their tickets
    // run out, they can drain any published front work before the barrier.
    const bool combine_worker = kFastM144 ? (front_worker && (block_id & 3u) == 0) : front_worker;
    constexpr uint32_t kCombineStride = 4;
    constexpr uint32_t kCombineBatch = kFastM144 ? 4 : 8;
    static_assert(!kOverlap || (kPairM && Problem::kHidden == 5120 && BLOCK_N == 512));

    // Quantized rows share the byte layout. Restore factors follow the payload.
    constexpr uint32_t kPitch = BLOCK_N * Layout::kElementBytes;
    auto wire_buffer = [&](uint32_t tok, uint32_t kidx, uint32_t j) -> uint8_t* {
        auto& buf = slices.combine_token_buffer;
        if constexpr (kDynamic || kCombine == CombineType::Bf16)
            return static_cast<uint8_t*>(buf.get_data_buffer(tok, kidx)) + j * kPitch;
        return buf.base + (uint64_t(tok) * kNumTopk + kidx) * Layout::kRowBytes + j * kPitch;
    };
    // BF16 and FP8 reuse one factor per route. INT8 reads a distinct
    // factor per G256 in wire_scale, so it needs no per-route preload.
    auto load_weights = [&](uint32_t token, float* weights) {
        if constexpr (kCombine != CombineType::Int8) {
            #pragma unroll
            for (uint32_t k = 0; k < kNumTopk; ++k) {
                if constexpr (kCombine == CombineType::Bf16) {
                    weights[k] = slices.input_topk_weights_buffer.get_data_buffer<float>(token)[k];
                } else {
                    const auto ptr = wire_buffer(token, k, 0) + Layout::kScaleOffset;
                    if constexpr (kFastM144) {
                        using Weight = float __attribute__((address_space(1)));
                        weights[k] = *reinterpret_cast<const Weight*>(reinterpret_cast<uintptr_t>(ptr));
                    } else {
                        weights[k] = *reinterpret_cast<const float*>(ptr);
                    }
                }
            }
        }
    };

    auto wire_scale = [&](uint32_t token, uint32_t k, uint32_t block, const float* weights) {
        if constexpr (kCombine == CombineType::Int8)
            return reinterpret_cast<const float*>(wire_buffer(token, k, 0) + Layout::kScaleOffset)[block];
        return weights[k];
    };
    using Pair = float __attribute__((ext_vector_type(2)));
    auto unpack = []<int Half>(uint32_t word) -> Pair {
        if constexpr (kCombine == CombineType::Int8) {
            const int16_t half = static_cast<int16_t>(word >> (16 * Half));
            return Pair{float(static_cast<int8_t>(half)), float(half >> 8)};
        } else {
            const auto v = __builtin_hcu_cvt_pk_f32_fp8(word, Half);
            return Pair{v[0], v[1]};
        }
    };
    auto combine_panel = [&](uint32_t token, const float* weights, int4* dst, uint32_t j, uint32_t lane) {
        constexpr uint32_t kValues = sizeof(int4) / sizeof(hip_bfloat16);
        const uint32_t offset = j * kWarpSize + lane;
        float acc[kValues] = {};
        #pragma unroll
        for (uint32_t k = 0; k < kNumTopk; ++k) {
            if constexpr (kCombine != CombineType::Bf16) {
                const auto* row = wire_buffer(token, k, j);
                const auto packed = reinterpret_cast<const uint2*>(row)[lane];
                const float mult = wire_scale(token, k, j * 2 + lane / 32, weights);
                #pragma unroll
                for (int i=0; i<2; ++i) {
                    const uint32_t word = i ? packed.y : packed.x;
                    auto a = unpack.template operator()<0>(word);
                    auto b = unpack.template operator()<1>(word);
                    acc[i*2]   += mult*a[0];
                    acc[i*2+1] += mult*a[1];
                    acc[i*2+4] += mult*b[0];
                    acc[i*2+5] += mult*b[1];
                }
            } else {
                const auto* src = reinterpret_cast<const int4*>(
                    slices.combine_token_buffer.get_data_buffer(token, k));
                int4 val = src[offset];
                const auto* values = reinterpret_cast<const hip_bfloat16*>(&val);
                #pragma unroll
                for (uint32_t i = 0; i < kValues; ++i)
                    acc[i] += weights[k] * static_cast<float>(values[i]);
            }
        }
        int4 out;
        auto* values = reinterpret_cast<hip_bfloat16*>(&out);
        #pragma unroll
        for (uint32_t i = 0; i < kValues; ++i)
            values[i] = hip_bfloat16(acc[i]);
        if constexpr (kCombine != CombineType::Bf16) {
            const uint32_t pos = j*128u + (lane>>3)*16u + (lane&7u);
            auto* p = reinterpret_cast<int2*>(dst);
            p[pos] = make_int2(out.x, out.y);
            p[pos+8] = make_int2(out.z, out.w);
        } else dst[offset] = out;
    };

    // A wave consumes two consecutive 512-element quantized panels.
    auto combine_pairs = [&](uint32_t token, const float* weights, int4* dst,
                             uint32_t begin, uint32_t end, uint32_t local_lane) {
        uint32_t j = begin;
        if constexpr (kCombine != CombineType::Bf16 && (kMatrix || Traits::kV42Shape)) {
            using Words = uint32_t __attribute__((ext_vector_type(4)));
            auto read_pair = [&](uint32_t k, uint32_t index) -> Words {
                if constexpr (kFastM144) {
                    using Packed = Words __attribute__((address_space(1)));
                    const uintptr_t ptr = reinterpret_cast<uintptr_t>(wire_buffer(token, k, index));
                    return reinterpret_cast<const Packed*>(ptr)[local_lane];
                }
                return reinterpret_cast<const Words*>(wire_buffer(token, k, index))[local_lane];
            };
            #pragma unroll 1
            for (; j + 1 < end; j += 2) {
                Pair acc[2][4] = {};
                #pragma unroll
                for (uint32_t k = 0; k < kNumTopk; ++k) {
                    const auto words = read_pair(k, j);
                    const float scale = wire_scale(token, k, j * 2 + local_lane / 16, weights);
                    const Pair factor = {scale, scale};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const auto a = unpack.template operator()<0>(words[i]);
                        const auto b = unpack.template operator()<1>(words[i]);
                        if constexpr (kCombine == CombineType::Int8) {
                            // Early and draining CTAs must fold experts in the same order.
                            #pragma unroll
                            for (int v = 0; v < 2; ++v) {
                                acc[0][i][v] = __fmaf_rn(scale, a[v], acc[0][i][v]);
                                acc[1][i][v] = __fmaf_rn(scale, b[v], acc[1][i][v]);
                            }
                        } else {
                            acc[0][i] += factor * a;
                            acc[1][i] += factor * b;
                        }
                    }
                }
                // Each lane writes two BF16 vectors four int4 slots apart.
                const auto pos = j * 64u + (local_lane >> 2) * 8u + (local_lane & 3u);
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    int4 out;
                    auto* y = reinterpret_cast<hip_bfloat16*>(&out);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i)
                        y[i] = hip_bfloat16(acc[r][i >> 1][i & 1]);
                    dst[pos + 4 * r] = out;
                }
            }
        }
        for (; j < end; ++j)
            combine_panel(token, weights, dst, j, local_lane);
    };

    // During L2 each eligible wave consumes at most one batch per back tile.
    // After the existing rank barrier all waves drain any unfinished rows.
    auto combine_front = [&]<bool Drain>() {
        const uint32_t local_lane = !kDynamic && kCombine != CombineType::Bf16 ? (wfp4a8::w8::local_thread<true>() & 63u) : lane;
        constexpr uint32_t batch = Drain ? 1 : kCombineBatch;
        while (true) {
            uint32_t start = 0;
            if (local_lane == 0)
                start = __hip_atomic_fetch_add(&control.progress->front_next, batch,
                                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            start = __builtin_amdgcn_readfirstlane(start);
            if (start >= static_cast<uint32_t>(num_tokens)) break;
            const uint32_t end = constexpr_min(start + batch, static_cast<uint32_t>(num_tokens));
            for (uint32_t token = start; token < end; ++token) {
                float weights[kRouteRegisters];
                load_weights(token, weights);
                auto* dst = reinterpret_cast<int4*>(y + token * kHidden);
                combine_pairs(token, weights, dst, 0, kFrontN, local_lane);
            }
            if constexpr (!Drain) break;
        }
    };

    // L2 tickets may run as soon as their own L1 groups are visible.
    // =====================================================================
    {
        auto run_l2_tile = [&](uint32_t expert_idx, uint32_t m_blk, uint32_t n_blk) {
            const auto folded = scheduler.resolve_m_tile(m_blk);
            const uint32_t valid_m = folded.valid;
            if constexpr (kPairM) {
                if (valid_m == 0) return;
            }
            // Physical data rows and logical L2 ready masks are different
            // coordinate spaces. Both GEMMs use the same contiguous data rows.
            const uint32_t pool_block_idx = scheduler.get_current_pool_block_offset() + m_blk;
            const uint32_t m_idx = pool_block_idx * BLOCK_M + folded.bias;

            watchdog_mark<kWatchdog>(watchdog, 30, expert_idx, m_blk, n_blk);
            if constexpr (kFastM144) {
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_setprio 0" ::: "memory");
                __builtin_amdgcn_sched_barrier(0);
            }
            // Wait until every L1 N tile of this M block has published its group.
            if (epilogue_warp_idx == 0 && lane == 0) {
                volatile const uint64_t* vptr = (control.l2_mask + pool_block_idx);
                const uint64_t expected = (kNumL1BlockNs >= 64) ?
                    ~0ull : ((1ull << kNumL1BlockNs) - 1ull);
                watchdog_mark<kWatchdog>(watchdog, 6, expert_idx, m_blk, pool_block_idx, vptr, expected);
                // Dynamic FP8 tiles count completed L2 panels in
                // the upper half. The low bits remain the L1 ready mask.
                constexpr uint64_t ready_bits = kDynamic && kCombine == CombineType::Fp8 ? kL1ReadyBits : ~0ull;
                while ((__hip_atomic_load(vptr, __ATOMIC_ACQUIRE,
                                          __HIP_MEMORY_SCOPE_SYSTEM) & ready_bits) != expected) {
                    __builtin_amdgcn_s_sleep(0);
                    prof_snop_run<4>();  // KA-PROF-SNOP L2wait
                }
                if constexpr (kPairM && !kFoldRows) {
                    if (valid_m > BLOCK_M) {
                        watchdog_mark<kWatchdog>(watchdog, 6, expert_idx, m_blk,
                            pool_block_idx + 1, vptr + 1, expected);
                        while (__hip_atomic_load(vptr + 1, __ATOMIC_ACQUIRE,
                                                 __HIP_MEMORY_SCOPE_SYSTEM) != expected) {
                            __builtin_amdgcn_s_sleep(0);
                        }
                    }
                    if (valid_m > 2 * BLOCK_M) {
                        watchdog_mark<kWatchdog>(watchdog, 6, expert_idx, m_blk,
                            pool_block_idx + 2, vptr + 2, expected);
                        while (__hip_atomic_load(vptr + 2, __ATOMIC_ACQUIRE,
                                                 __HIP_MEMORY_SCOPE_SYSTEM) != expected) {
                            __builtin_amdgcn_s_sleep(0);
                        }
                    }
                }
                watchdog_mark<kWatchdog>(watchdog, 30, expert_idx, m_blk, n_blk);
            }
            __syncthreads();

            if (valid_m == 0) {
                __syncthreads();
                return;
            }

            if constexpr (kFastM144) {
                __builtin_amdgcn_sched_barrier(0);
                if (blockIdx.x >= gridDim.x / 2u) asm volatile("s_setprio 2" ::: "memory");
                __builtin_amdgcn_sched_barrier(0);
            }
            // One lane per valid row decodes a local word or the original
            // 12-byte IPC metadata. Cache the complete destination, including
            // this N panel's offset, in LDS for scatter after the GEMM.
            uint32_t meta_row = thread_idx;
            // N0 also publishes restore factors. Distribute descriptor
            // reads for other panels over waves 3..5 instead of 0..2.
            if constexpr (kFastM144)
                meta_row -= n_blk == 0 ? 0u : 3u * kWarpSize;
            if constexpr (kMatrix)
                asm volatile("" : "+v"(meta_row) :: "memory");
            if (meta_row < valid_m) {
                if constexpr (kDynamic && kCombine != CombineType::Bf16) {
                    auto* row = slices.l2_output_buffer.get_data_buffer<hip_bfloat16>(m_idx + meta_row);
                    smem_l2_desc[meta_row] = reinterpret_cast<uint64_t>(row + n_blk * BLOCK_N);
                } else if constexpr (kStoreReturnRow) {
                    const uint32_t route = return_rows()[m_idx + meta_row];
                    const uint32_t offset = route & ~7u;
                    const auto* dst = sym_map(slices.combine_token_buffer.base + offset, route & 7u);
                    smem_l2_desc[meta_row] = reinterpret_cast<uint64_t>(dst) + n_blk * kPitch;
                } else {
                    const auto& meta = *workspace.get_token_src_metadata_ptr(m_idx + meta_row);
                    auto* row = static_cast<uint8_t*>(
                        sym_map(wire_buffer(meta.token_idx, meta.topk_idx, 0), meta.rank_idx));
                    smem_l2_desc[meta_row] = reinterpret_cast<uint64_t>(row + n_blk * kPitch);
                }
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

            // B and B scale are already this n_blk. tile_n stays 0 so the
            // device function does not add another 512-column offset onto
            // the per-CTA [64, 512] tile.
            constexpr uint32_t kPackedBytesPerNBlockL2 = 32u * BLOCK_N;
            const char* matrixA = reinterpret_cast<const char*>(
                slices.l2_token_buffer.get_data_buffer(m_idx));
            const char* matrixB = reinterpret_cast<const char*>(
                l2_weights
                + static_cast<uint64_t>(expert_idx) * (static_cast<uint64_t>(L2_SHAPE_N) * L2_SHAPE_K / 2)
                + static_cast<uint64_t>(n_blk) * kPackedBytesPerNBlockL2);
            if constexpr (kUseCache) {
                // Wave 4 starts at byte 0 of the cached tile. Assembly adds wave * 4096.
                if (valid_m >= wfp4a8::w8::kCacheMinRows && threadIdx.x >= 256)
                    matrixB += uint64_t(Problem::kEPR) * L2_SHAPE_N * L2_SHAPE_K / 2 - 16384;
            }
            const float* matrixA_scale = slices.l2_sf_buffer.get_data_buffer<float>(m_idx);
            const auto scale_offset = kDynamic ? uint64_t(expert_idx) * L2_SHAPE_N : expert_idx * L2_SHAPE_N;
            const float* matrixB_scale = l2_weights_scale + scale_offset
                + n_blk * BLOCK_N;
            if constexpr (kPairM) {
                wfp4a8::w8::l2<Problem, Tile, kFastM144, kUseCache>(
                    reinterpret_cast<const int8_t*>(matrixA), reinterpret_cast<const int8_t*>(matrixB),
                    matrixA_scale, matrixB_scale, valid_m, smem_w4a8_a_lds, smem_group_scale,
                    smem_l2_desc,
                    reinterpret_cast<const float*>(slices.l1_output_buffer.base) + expert_idx,
                    n_blk, slices.l1_topk_weights_buffer.get_data_buffer<float>(m_idx));
            } else {
                gemm_wfp4a8_bm64_groupwise_tile<Problem::kHidden, Problem::kIH,
                                                BLOCK_M, BLOCK_N, BLOCK_K,
                                                32, kNumTotalWarps, Tile::kPipeStage, kNumTotalWarps,
                                                static_cast<int>(kGroupK)>(
                    reinterpret_cast<const int8_t*>(matrixA),
                    reinterpret_cast<const int8_t*>(matrixB),
                    matrixA_scale, matrixB_scale,
                    /*tile_m=*/0, /*tile_n=*/0,
                    static_cast<int32_t>(valid_m),
                    smem_w4a8_a_lds, smem_group_scale, smem_l2_desc, L2_SHAPE_N, L2_SHAPE_K);

                if constexpr (kDynamic && kCombine != CombineType::Bf16) {
                    // Each INT8 panel owns two independent G256 scales.
                    // Only FP8 needs a complete row. Its last CTA scatters
                    // the row without waiting on an unissued panel ticket.
                    __syncthreads();
                    if constexpr (kCombine == CombineType::Fp8) {
                        if (thread_idx == 0) {
                            const auto old = __hip_atomic_fetch_add(control.l2_mask + pool_block_idx,
                                kL2PanelIncrement, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_SYSTEM);
                            smem_l2_desc[0] = (old >> kL2PanelShift) + 1 == kNumL2BlockNs;
                        }
                        __syncthreads();
                    }
                    if (kCombine == CombineType::Int8 || smem_l2_desc[0]) {
                        for (uint32_t r = warp_idx; r < valid_m; r += kNumTotalWarps) {
                            const auto& meta = *workspace.get_token_src_metadata_ptr(m_idx + r);
                            auto* dst = static_cast<uint8_t*>(
                                sym_map(wire_buffer(meta.token_idx, meta.topk_idx, 0), meta.rank_idx));
                            auto* sf = reinterpret_cast<float*>(dst + kHidden);
                            const auto* row = slices.l2_output_buffer.get_data_buffer<hip_bfloat16>(m_idx + r);
                            if constexpr (kCombine == CombineType::Fp8) {
                                quantize_return<kCombine>(row, dst, sf, kHidden);
                            } else {
                                #pragma unroll
                                for (uint32_t j = 0; j < BLOCK_N; j += 256) {
                                    const uint32_t c = n_blk * BLOCK_N + j;
                                    quantize_return<kCombine>(row + c, dst + c, sf + c / 256, 256);
                                }
                            }
                        }
                    }
                }
            }

            // For the overlap variant the ticket-loop barrier below already
            // protects LDS descriptors until all waves finish direct scatter.
            if constexpr (kVariant != PrefillVariant::MatrixOverlap)
                __syncthreads();
        };
        // CTAs claim all L2 tiles from the global ticket.
        if constexpr (kFastM144) {
            __builtin_amdgcn_sched_barrier(0);
            if (blockIdx.x >= gridDim.x / 2u) asm volatile("s_setprio 2" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
        }
        __shared__ uint32_t smem_tail_total;
        // Alternate LDS slots so the next ticket can be written while
        // another wave still reads this one. The next claim barrier
        // separates the last read from reuse two iterations later.
        constexpr bool kRotateDown = kFastM144 && kVariant == PrefillVariant::MatrixOverlap;
        __shared__ uint32_t smem_tickets[2];
        if (warp_idx == 0) {
            const uint32_t total = scheduler.l2_preempt_tile_count(0);
            if (lane == 0) smem_tail_total = total;
        }
        __syncthreads();
        const uint32_t l2_total = smem_tail_total;
        const uint32_t first_count = (l2_total / Scheduler::kNumL2BlockNs) * kFrontN;
        // Claiming a back ticket (including the first out-of-range ticket)
        // closes this CTA's front segment. Count completed tiles, never CTA
        // arrivals. The final publisher has observed all front scatter writes.
        uint32_t front_completed = 0;
        auto publish_front = [&] {
            __threadfence_system();
            __syncthreads();
            if (thread_idx == 0) {
                const uint32_t old = __hip_atomic_fetch_add(&control.progress->front_done,
                    front_completed, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                if (old + front_completed == first_count) {
                    const uint64_t tag = (mailbox->device_epoch << 4) | kFrontN;
                    __hip_atomic_store(&mailbox->front_tag, tag, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
            front_completed = 0;
        };

        // Probe once per eligible back tile. A lagging peer, mixed token
        // counts or different segment widths can only defer this work to
        // the final drain. Never wait for a front tag or an unadmitted CTA.
        auto try_combine_front = [&] {
            const uint32_t poll_lane = !kDynamic && kCombine != CombineType::Bf16 ? (wfp4a8::w8::local_thread<true>() & 63u) : lane;
            bool ready = false;
            if (warp_idx == 0) {
                const uint32_t observed = __hip_atomic_load(&control.progress->front_ready,
                    __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                if (!__builtin_amdgcn_readfirstlane(observed)) {
                    bool match = true;
                    if (poll_lane < static_cast<uint32_t>(num_ranks)) {
                        const uint64_t epoch = mailbox->device_epoch;
                        const uint64_t expected = (epoch << 4) | kFrontN;
                        auto* ptr = reinterpret_cast<uint64_t*>(sym_map(&mailbox->front_tag, poll_lane));
                        match = (epoch >> 60) == 0 &&
                            __hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) == expected;
                    }
                    ready = __ballot(!match) == 0;
                }
            }
            __syncthreads();
            if (thread_idx == 0 && ready)
                __hip_atomic_exchange(&control.progress->front_ready, 1u,
                                      __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);

            // Each lane must acquire the publication before reading its data.
            const uint32_t go = __hip_atomic_load(&control.progress->front_ready,
                __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            if (__ballot(go == 0u) == 0)
                combine_front.template operator()<false>();
        };

        if constexpr (kOverlap) {
            // Ranks that receive no tiles still publish their empty segment.
            if (first_count == 0 && logical_id == 0) publish_front();
        }
        uint32_t* ticket_ptr = kMatrix ? nullptr : control.l2_ticket;
        uint32_t completed = 0;
        uint32_t bank = 0;
        while (true) {
            // One ticket per CTA; only warp 0 lane 0 may atomicAdd.
            if (warp_idx == 0 && lane == 0) {
                // Reload the pointer from LDS at claim time on the high-register path.
                if constexpr (kMatrix)
                    ticket_ptr = static_cast<const volatile ControlPointers&>(control).l2_ticket;
                const uint32_t ticket = __hip_atomic_fetch_add(
                    ticket_ptr, 1u, kFastM144 ? __ATOMIC_RELAXED : __ATOMIC_RELEASE,
                    kFastM144 ? __HIP_MEMORY_SCOPE_AGENT : __HIP_MEMORY_SCOPE_SYSTEM);
                smem_tickets[bank] = ticket;
            }
            __syncthreads();
            const uint32_t smem_ticket = __builtin_amdgcn_readfirstlane(smem_tickets[bank]);
            if constexpr (kOverlap) {
                if (front_completed && smem_ticket >= first_count)
                    publish_front();
            }
            if (smem_ticket >= l2_total) break;
            uint32_t expert_idx = 0, m_blk = 0, n_blk = 0;
            const bool got = [&] {
                if constexpr (kOverlap)
                    return scheduler.template claim_l2_segmented_tile<kFrontN>(
                        smem_ticket, first_count, expert_idx, m_blk, n_blk);
                else
                    return scheduler.claim_l2_preempt_tile(smem_ticket, 0, expert_idx, m_blk, n_blk);
            }();
            if (got) {
                if constexpr (kPairM)
                    run_l2_tile(__builtin_amdgcn_readfirstlane(expert_idx),
                        __builtin_amdgcn_readfirstlane(m_blk), __builtin_amdgcn_readfirstlane(n_blk));
                else
                    run_l2_tile(expert_idx, m_blk, n_blk);
                if constexpr (kOverlap) {
                    if (smem_ticket < first_count)
                        ++front_completed;
                    else if (split_roles ? combine_worker : logical_id % kCombineStride == 0)
                        try_combine_front();
                }
                ++completed;
            }
            if constexpr (kRotateDown) bank ^= 1u;
            else __syncthreads();
        }

        if constexpr (kFastM144) {
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_setprio 0" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
        }
        // Count completed logical tiles after all scatter writes are
        // system-visible. One M80/M144 ticket can span multiple M64s.
        if (completed) {
            __threadfence_system();
            __syncthreads();
            if (thread_idx == 0)
                __hip_atomic_fetch_add(&control.progress->l2_done, completed,
                                       __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
        w4a8_stamp_span(block_span, thread_idx, block_id, &W4A8BlockSpan::t_l2_exit);
        if (logical_id == 0) {
            wait_for_work(&control.progress->l2_done, l2_total);
            rank_barrier</*SpinTrap=*/0, kWatchdog>(signal_buffers, rank_idx, num_ranks,
                                               2 * workspace.slot + 1, watchdog);
            __syncthreads();
            __threadfence_system();
            if (thread_idx == 0)
                __hip_atomic_store(&control.progress->combine_ready, 1u,
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
        // The publisher enters the rank barrier immediately. Other
        // CTAs may help with an already published front while waiting.
        if constexpr (kFastM144 && kOverlap) {
            if (logical_id != 0) {
                const uint32_t ready = __hip_atomic_load(&control.progress->front_ready,
                    __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                if (__ballot(ready == 0u) == 0)
                    combine_front.template operator()<true>();
            }
        }
        wait_for_work(&control.progress->combine_ready, 1);
    }
    watchdog_mark<kWatchdog>(watchdog, 40);

    if constexpr (kOverlap)
        combine_front.template operator()<true>();

    // Final Combine drains the remaining rows in TopK order.
    {
        const uint32_t combine_lane = !kDynamic && kCombine != CombineType::Bf16 ? (wfp4a8::w8::local_thread<true>() & 63u) : lane;
        constexpr uint32_t kNumHiddenBytes = Problem::kHidden * sizeof(hip_bfloat16);
        constexpr uint32_t kNumChunkUint4 = kNumHiddenBytes / 16;
        constexpr uint32_t kNumUint4PerLane = kNumChunkUint4 / kWarpSize;
        constexpr uint32_t kNumBF16PerUint4 = 16 / sizeof(hip_bfloat16);

        while (true) {
            uint32_t token_idx = 0;
            if (combine_lane == 0)
                token_idx = __hip_atomic_fetch_add(&control.progress->combine_next, 1u,
                                                   __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            token_idx = __builtin_amdgcn_readfirstlane(token_idx);
            if (token_idx >= static_cast<uint32_t>(num_tokens)) break;
            if constexpr (kDynamic) {
                combine_dynamic<kCombine>(y + token_idx * kHidden, slices.combine_token_buffer,
                    slices.input_topk_idx_buffer.get_data_buffer<int64_t>(token_idx),
                    slices.input_topk_weights_buffer.get_data_buffer<float>(token_idx),
                    token_idx, workspace.num_experts, shape);
                continue;
            }

            float weights[kRouteRegisters];
            load_weights(token_idx, weights);

            auto* dst_base = reinterpret_cast<int4*>(y + token_idx * kHidden);

            if constexpr (kCombine == CombineType::Bf16 && (DG_W4A8_RUNTIME_OPT & 64)!=0) {
                static_assert(kNumUint4PerLane%2==0,"topk2 expects an even chunk count");
                for (uint32_t j=0;j<kNumUint4PerLane;j+=2) {
                    vec4i rows0[kRouteRegisters],rows1[kRouteRegisters];
                    #pragma unroll
                    for (uint32_t k=0;k<kNumTopk;++k) {
                        const auto* src=reinterpret_cast<const vec4i*>(slices.combine_token_buffer.get_data_buffer(token_idx,k));
                        rows0[k]=src[j*kWarpSize+lane];
                        rows1[k]=src[(j+1)*kWarpSize+lane];
                    }
                    #pragma unroll
                    for (uint32_t k=0;k<kNumTopk;++k)
                        asm volatile("" : "+v"(rows0[k]),"+v"(rows1[k]) : : "memory");
                    auto consume = [&]<bool Second>() {
                        auto* rows=Second?rows1:rows0;
                        float acc[kNumBF16PerUint4]={};
                        #pragma unroll
                        for (uint32_t k=0;k<kNumTopk;++k) {
                            auto* vals=reinterpret_cast<const hip_bfloat16*>(&rows[k]);
                            #pragma unroll
                            for (uint32_t l=0;l<kNumBF16PerUint4;++l)
                                acc[l]+=weights[k]*static_cast<float>(vals[l]);
                        }
                        int4 out;
                        auto* out_bf16=reinterpret_cast<hip_bfloat16*>(&out);
                        #pragma unroll
                        for (uint32_t l=0;l<kNumBF16PerUint4;++l) out_bf16[l]=hip_bfloat16(acc[l]);
                        dst_base[(j+uint32_t(Second))*kWarpSize+lane]=out;
                    };
                    consume.template operator()<false>();consume.template operator()<true>();
                }
            } else {
                combine_pairs(token_idx, weights, dst_base, kOverlap ? kFrontN : 0,
                              kNumUint4PerLane, combine_lane);
            }
        }
    }
    // No CTA waits for another exit. Late entrants see exhausted queues
    // until the next ordered prepare; only the last exit releases the slot.
    __threadfence_system();
    __syncthreads();
    if (thread_idx == 0) {
        const uint32_t prev = __hip_atomic_fetch_add(&control.progress->exited, 1u,
                                                      __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev == num_ctas - 1)
            __hip_atomic_store(&mailbox->retired_epoch, mailbox->device_epoch,
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    watchdog_mark<kWatchdog>(watchdog, 50);
}

} // namespace deep_gemm::mega::wfp4a8
