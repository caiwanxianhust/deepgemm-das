// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// BM64 WFP4A8 fused kernel. The scheduler uses physical M64 blocks for the
// workspace and may group their GEMM work in eight-wave CTAs.
#include <cstdint>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp8.h>

#include "buffer_layout_wfp4a8.cuh"
#include "comm_wfp4a8.cuh"
#include "gemm_device_wfp4a8_w8.cuh"
#include "scheduler_wfp4a8.cuh"

namespace deep_gemm::mega::wfp4a8 {

// KA-PROF-SNOP: one failed global acquire poll emits a fixed run of s_nop 0.
// xprof counts retired s_nop. The run length identifies the waiter and the
// work that follows a successful poll:
//   2 → L1wait,  then L1 GEMM
//   4 → L2wait,  then SiLU CAS (mask means all L1 N tiles of this M block)
//   8 → SiLUwait, then L2 GEMM (loser of the SiLU CAS)
// A poll that already sees the expected value does not execute these.
template <int kNops>
__device__ __forceinline__ void prof_snop_run() {
    static_assert(kNops == 2 || kNops == 4 || kNops == 8, "prof snop run");
    if constexpr (kNops == 2) {
        asm volatile("s_nop 0\n\ts_nop 0\n\t" ::: "memory");
    } else if constexpr (kNops == 4) {
        asm volatile(
            "s_nop 0\n\ts_nop 0\n\ts_nop 0\n\ts_nop 0\n\t" ::: "memory");
    } else {
        asm volatile(
            "s_nop 0\n\ts_nop 0\n\ts_nop 0\n\ts_nop 0\n\t"
            "s_nop 0\n\ts_nop 0\n\ts_nop 0\n\ts_nop 0\n\t" ::: "memory");
    }
}

// CTA 0 prepares control state. FP8 return adds one CTA per local expert.
// Only peer-written indices and Combine rows rotate.
// Input and send_count are read before L2 completion on every peer, so the
// second rank barrier protects their reuse on the next ordered invocation.
template <bool Fp8Return>
__global__ void wfp4a8_prepare_kernel(uint8_t* sym, uint8_t* local_control,
                                     uint32_t ranks, uint32_t experts, uint32_t capacity,
                                     uint32_t topk, bool use_cached, const float* l2sf, float* peak, int hidden) {
    if (Fp8Return && blockIdx.x) {
        // One extra CTA per local expert. FP4 magnitudes are at most
        // six. Use 1552 instead of 6 * 256 to allow for FP32 rounding.
        const uint32_t expert = blockIdx.x - 1;
        const uint32_t lane = threadIdx.x;
        float high = 0.f;
        #pragma unroll
        for (int col = 0; col < hidden; col += 256)
            high = fmaxf(high, fabsf(l2sf[expert * hidden + col + lane]));
        #pragma unroll
        for (int i = 32; i; i /= 2)
            high = fmaxf(high, __shfl_xor(high, i));
        __shared__ float vals[4];
        if ((lane & 63u) == 0) vals[lane >> 6] = high;
        __syncthreads();
        if (lane == 0) peak[expert] = fmaxf(1.e-24f,
            fmaxf(fmaxf(vals[0], vals[1]), fmaxf(vals[2], vals[3])) * 1552.f);
        return;
    }
    const uint32_t tid = threadIdx.x;
    auto* base = get_workspace_base(sym, ranks);
    auto* mailbox = reinterpret_cast<Wfp4a8Mailbox*>(base);
    const uint64_t epoch = mailbox->device_epoch + 1;
    if (epoch > 2 && tid < ranks) {
        auto* peer_base = get_workspace_base(get_peer_buffer_ptrs(sym)[tid], ranks);
        auto* peer = reinterpret_cast<Wfp4a8Mailbox*>(peer_base);
        while (__hip_atomic_load(&peer->retired_epoch, __ATOMIC_ACQUIRE,
                                 __HIP_MEMORY_SCOPE_SYSTEM) < epoch - 2)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();

    // Never clear peer-written data here: a faster rank may already be
    // scattering into this slot. Each owner overwrites its valid rows.
    HCUMegaMoeWorkspace ws(base, ranks, experts, capacity, topk);
    W4A8LocalControl cached(local_control, ws.num_max_pool_blocks);
    auto* arrivals = use_cached ? cached.l1_arrival() : ws.get_l1_arrival_count_ptr();
    auto* masks = use_cached ? cached.l2_mask() : ws.get_l2_arrival_mask_ptr();
    const uint32_t blocks = ceil_div_u32(ws.num_max_pool_blocks * kMinCandidateBlockM, 64);
    for (uint32_t i = tid; i < blocks; i += blockDim.x) {
        arrivals[i] = 0;
        masks[i] = 0;
    }
    for (uint32_t i = tid; i < experts; i += blockDim.x)
        *ws.get_expert_send_count_ptr(i) = 0;
    if (tid == 0) {
        *(use_cached ? cached.l1_ticket() : ws.get_l1_preempt_ticket_ptr()) = 0;
        *(use_cached ? cached.l2_ticket() : ws.get_l2_preempt_ticket_ptr()) = 0;
        *cached.progress() = {};
        mailbox->device_epoch = epoch;
    }
}

static inline void launch_wfp4a8_prepare(
    uint8_t* sym, uint8_t* local, int ranks, int experts, int capacity,
    int topk, int hidden, int ih, bool cached, hipStream_t stream, const float* l2sf) {
    const auto bytes = get_local_buffer_total_bytes(ranks, experts, capacity, topk, hidden, ih);
    HCUMegaMoeWorkspace ws(nullptr, ranks, experts, capacity, topk);
    auto* control = local + (bytes - W4A8LocalControl::num_bytes(ws.num_max_pool_blocks));
    if (!l2sf) {
        wfp4a8_prepare_kernel<false><<<1, 256, 0, stream>>>(
            sym, control, ranks, experts, capacity, topk, cached, nullptr, nullptr, hidden);
        return;
    }
    const auto slices = slice_sym_buffers(get_workspace_base(sym, ranks), local, ranks, experts, capacity, topk, hidden, ih);
    // Fused W8 does not use the materialized BF16 L1 tensor.
    auto* peak = reinterpret_cast<float*>(slices.l1_output_buffer.base);
    wfp4a8_prepare_kernel<true><<<1 + experts / ranks, 256, 0, stream>>>(sym, control, ranks, experts, capacity, topk, cached, l2sf, peak, hidden);
}

// Write one clock64 stamp immediately. Keeping t_enter / t_pull_go /
// t_l1_enter in locals lets them cross both GEMMs and spill.
// KA-W4A8-BM64-SPILL23
__device__ __forceinline__ void w4a8_stamp_span(
    W4A8BlockSpan* block_span, uint32_t thread_idx, uint32_t sm_idx,
    uint64_t W4A8BlockSpan::*field) {
    if (!block_span || thread_idx != 0) return;
    block_span[sm_idx].*field = clock64();
}

#ifndef DG_W4A8_WATCHDOG
#define DG_W4A8_WATCHDOG 1
#endif

// As in Decode, Problem describes the model and Tile describes the specialization.
// The second launch bound is a compiler hint, independent of the runtime grid.
template <typename Problem, typename Tile>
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
    bool use_cached_local_control, bool matrix_input)
{
    constexpr uint32_t kNumTopk            = Problem::kTopK;
    constexpr uint32_t kHidden             = Problem::kHidden;
    constexpr uint32_t kIntermediateHidden = Problem::kIH;
    constexpr uint32_t kNumTotalWarps      = Tile::kTotalWarps;
    constexpr uint32_t kNumThreads         = Tile::kNumThreads;
    constexpr uint32_t kWarpSizeLocal      = kWarpSize;
    constexpr uint32_t kL1NGroup           = Tile::kL1NGroup;
    constexpr uint32_t kCapacityBucket     = Tile::kInputBucket;
    constexpr bool kBf8Weights             = Tile::kBf8Weights;
    constexpr bool kFastFp4Activation      = Tile::kFastFp4Activation;
    constexpr bool kFp8Return              = Tile::kFp8Return;
    constexpr bool kWatchdog               = DG_W4A8_WATCHDOG != 0;

    // All waves participate in both GEMMs. Eight waves pair physical M64 tiles.
    constexpr bool kPairM = kNumTotalWarps == 8;
    static_assert(Tile::kBM == 64 && Tile::kBK == 64 && Tile::kL1BN == 512 &&
                  Tile::kL2BN == 512 && Tile::kPipeStage == 2);
    static_assert(kNumTotalWarps == 4 || kPairM, "BM64 requires four or eight waves");
    constexpr bool kV41Shape = (kNumTopk == 6 || kNumTopk == 3) &&
        kHidden == 5120 && kIntermediateHidden == 2304;
    constexpr bool kV42Shape = kNumTopk == 8 && kHidden == 6144 && kIntermediateHidden == 2048;
    static_assert(!kPairM || (DG_W4A8_SCHED_OPT && kBf8Weights &&
                  (kV41Shape || kV42Shape) && kL1NGroup == 1),
                  "Eight-wave pairing requires a supported Packed8 NG1 shape");

    const uint32_t num_ctas   = gridDim.x;
    const uint32_t sm_idx     = blockIdx.x;
    const uint32_t thread_idx = threadIdx.x;
    w4a8_stamp_span(block_span, thread_idx, sm_idx, &W4A8BlockSpan::t_enter);
    const uint32_t warp_idx   = thread_idx / kWarpSizeLocal;
    const uint32_t lane       = thread_idx % kWarpSizeLocal;

    const uint32_t epilogue_warp_idx = warp_idx;

    // GEMM tile constants
    constexpr uint32_t BLOCK_M = Tile::kBM;
    constexpr uint32_t BLOCK_N = Tile::kL1BN;
    constexpr uint32_t BLOCK_K = Tile::kBK;
    constexpr uint32_t L1_SHAPE_N = 2 * kIntermediateHidden;
    constexpr uint32_t L1_SHAPE_K = kHidden;
    constexpr uint32_t L2_SHAPE_N = kHidden;
    constexpr uint32_t L2_SHAPE_K = kIntermediateHidden;
    constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
    constexpr uint32_t kNumL2BlockNs = L2_SHAPE_N / BLOCK_N;
    // KA-W4A8-L1-NGROUP: kL1NGroup == 1 是现状（每 256 列一个 FP8 组）；
    // == 3 时一个 CTA 连做同一 (专家, m) 的 3 个 n_blk，合成一个 768 列的组，
    // L2 的 GROUP_SIZE 同步变成 768。kL1GroupOutCols 是每组输出的列数。
    constexpr uint32_t kNumL1Groups = kNumL1BlockNs / kL1NGroup;
    constexpr uint32_t kL1GroupOutCols = (BLOCK_N / 2) * kL1NGroup;
    static_assert(kNumL1BlockNs % kL1NGroup == 0,
                  "KA-W4A8-L1-NGROUP: L1 N tiles must split into whole groups");
    static_assert(kL1NGroup >= 1 && kL1NGroup <= 4,
                  "KA-W4A8-L1-NGROUP: the L1 quant group is 1, 2, 3 or 4 n_blk");

    // Token topology
    constexpr uint32_t kNumTokensPerWarp = BLOCK_M / kNumTopk;
    constexpr uint32_t kNumActivateLanes = kNumTokensPerWarp * kNumTopk;

    // =====================================================================
    // Workspace & sym buffer (same pattern as original kernel)
    // =====================================================================
    uint8_t* workspace_base = get_workspace_base(sym_buffer, num_ranks);
    auto* mailbox = reinterpret_cast<Wfp4a8Mailbox*>(workspace_base);
    uint32_t* watchdog = nullptr;
    if constexpr (kWatchdog) {
        HCUMegaMoeWorkspace wd_layout(workspace_base, num_ranks,
            num_experts_per_rank * num_ranks, num_max_tokens_per_rank, kNumTopk);
        watchdog = wd_layout.get_watchdog_ptr();
    }
    watchdog_mark<kWatchdog>(watchdog, 1, BLOCK_M);

    __shared__ __align__(16) uint8_t smem_workspace_storage[sizeof(HCUMegaMoeWorkspace)];
    HCUMegaMoeWorkspace& workspace = *reinterpret_cast<HCUMegaMoeWorkspace*>(smem_workspace_storage);
    __shared__ __align__(16) struct {
        uint32_t num_experts;
        uint32_t logical_id;
        uint32_t kNumExpertsPerLane;
        uint32_t kNumRanksPerLane;
    } smem_uniform;
    if (thread_idx == 0) {
        new (&workspace) HCUMegaMoeWorkspace(workspace_base, num_ranks,
                                              static_cast<uint32_t>(num_experts_per_rank) * num_ranks,
                                              num_max_tokens_per_rank, kNumTopk);
        smem_uniform.num_experts = static_cast<uint32_t>(num_experts_per_rank) * static_cast<uint32_t>(num_ranks);
        workspace.slot = (mailbox->device_epoch - 1) & 1u;
        smem_uniform.kNumExpertsPerLane = (static_cast<uint32_t>(num_experts_per_rank) + 63) / 64;
        smem_uniform.kNumRanksPerLane = (static_cast<uint32_t>(num_ranks) + 63) / 64;
    }

    __shared__ __align__(16) uint8_t smem_slices_storage[sizeof(BufferSlices)];
    __shared__ __align__(16) uint8_t smem_sym_storage[sizeof(SymBuffer)];
    // KA-W4A8-PEER-DELTA-LDS: peer_buffer_ptrs[] lives in the uncached IPC
    // header, and SymBuffer::map() dereferences it twice per call (self base +
    // dst rank). The L2 scatter calls map() once per 16-byte row, so those two
    // dereferences are two full uncached round trips per row (SQTT: 837 + 672
    // clk/row at buffer_layout_w4a8.cuh:61 / :398). Both are kernel constants;
    // keep the deltas in LDS and turn map() into a single ds_read_b64.
    __shared__ __align__(8) int64_t smem_peer_delta[kMaxRanks];
    BufferSlices& slices = *reinterpret_cast<BufferSlices*>(smem_slices_storage);
    SymBuffer& sym = *reinterpret_cast<SymBuffer*>(smem_sym_storage);
    if (thread_idx == 0) {
        slices = slice_sym_buffers(workspace_base, local_buffer, num_ranks,
                                    static_cast<uint32_t>(num_experts_per_rank) * num_ranks,
                                    num_max_tokens_per_rank, kNumTopk,
                                    kHidden, kIntermediateHidden, workspace.slot);
        sym.peer_buffer_ptrs = get_peer_buffer_ptrs(sym_buffer);
        sym.rank_idx = rank_idx;
        sym.num_ranks = num_ranks;
    }
    __syncthreads();  // ensure workspace/slices/sym/smem_uniform init visible

    // KA-W4A8-PEER-DELTA-LDS: pay one uncached round trip per rank here
    // instead of two per scattered row. dst_rank is per-lane at the scatter,
    // so an LDS gather is the right shape (the pull's readlane trick only
    // works when the rank is wave-uniform).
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

    // KA-W4A8-BM64-L2TILE / KA-W4A8-BM64-W4-GRID: CTA sm_idx owns one [64, 512]
    // bf16 tile. Reused across n_blk; scatter runs before the next GEMM
    // overwrites it.
    const auto* l2_out_end = reinterpret_cast<const uint8_t*>(slices.l2_output_buffer.get_end_ptr());
    const uint64_t tile_off = w4a8_bm64_l2_tile_offset(
        static_cast<uint64_t>(l2_out_end - local_buffer));
    hip_bfloat16* w4a8_l2_cta_tile = reinterpret_cast<hip_bfloat16*>(
        local_buffer + tile_off + static_cast<uint64_t>(sm_idx) * w4a8_bm64_l2_tile_bytes());

    // KA-W4A8-G768-PARK: 本 CTA 的 L1 中转区（前两个 sub-tile 的 bf16 SwiGLU）。
    // 只有 kL1NGroup == 3 的实例会读写它；256 列路径不使用这块内存。
    const uint64_t l1_park_off = w4a8_bm64_l1_park_offset(
        tile_off + w4a8_bm64_l2_tiles_bytes());
    // 注意：g768 epilogue 的 tmp 形参是 __hip_bfloat16*，与 hip_bfloat16 不是同一
    // 类型（HIP 里前者是 clang 内建、后者是 hip_bfloat16.h 的结构体），必须显式取
    // __hip_bfloat16*。
    __hip_bfloat16* w4a8_l1_cta_park = reinterpret_cast<__hip_bfloat16*>(
        local_buffer + l1_park_off + static_cast<uint64_t>(sm_idx) * w4a8_bm64_l1_park_bytes());

    // =====================================================================
    // Shared memory layout
    //   dynamic: expert_count only. L2 C is the global per-CTA tile.
    //   static: one align(256) object. A LDS occupies the first 8192 bytes.
    //           The groupwise ratio table sits immediately after it.
    // =====================================================================
    extern __shared__ __align__(1024) uint8_t smem_buffer_bm64[];
    uint32_t* smem_expert_count = reinterpret_cast<uint32_t*>(smem_buffer_bm64);

#if DG_W4A8_SCHED_OPT && defined(__gfx938__)
    constexpr bool kShareSchedulerTables = kL1NGroup == 1 && (kV41Shape || kPairM);
#else
    constexpr bool kShareSchedulerTables = kPairM;
#endif
    constexpr uint32_t kSchedulerTableCopies = kShareSchedulerTables ? 1 : kNumTotalWarps;
    __shared__ uint32_t smem_expert_counts[kSchedulerTableCopies * kWarpSizeLocal * kW4A8ExpertsPerLaneCap];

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
    if (thread_idx==0) {
        const auto control_off=w4a8_bm64_control_offset(static_cast<uint64_t>(l2_out_end-local_buffer));
        W4A8LocalControl cached(local_buffer+control_off,workspace.num_max_pool_blocks);
        control.l1_arrival=use_cached_local_control?cached.l1_arrival():workspace.get_l1_arrival_count_ptr();
        control.l2_mask=use_cached_local_control?cached.l2_mask():workspace.get_l2_arrival_mask_ptr();
        control.l1_ticket=use_cached_local_control?cached.l1_ticket():workspace.get_l1_preempt_ticket_ptr();
        control.l2_ticket=use_cached_local_control?cached.l2_ticket():workspace.get_l2_preempt_ticket_ptr();
        control.progress = cached.progress();
        smem_uniform.logical_id = __hip_atomic_fetch_add(
            &control.progress->entry_id, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (block_span)
            block_span[sm_idx].logical_id = smem_uniform.logical_id;
    }
    __syncthreads();
    const uint32_t logical_id = __builtin_amdgcn_readfirstlane(smem_uniform.logical_id);

    // KA-W4A8-BM64-FUSED-PHASE: A LDS and the 64*13 ratio table share one
    // align(256) object so A stays at LDS offset 0. The ratio table is live
    // during the L2 K-group loop, so it cannot overlay the 8192-byte A LDS.
    constexpr uint32_t kPairedTailRows = kW8MergedTailRows;
    constexpr bool kUseM80 = kPairM && kCapacityBucket == 512;
    constexpr uint32_t kPairedMBlocks = !kPairM ? 0 : (kUseM80 ? 1 : 2);
    // The large EP8 paths keep the optional ninth M16 in both A banks.
    constexpr bool kPrefill = kPairM && wfp4a8::w8::kPrefill<kCapacityBucket>;
    static_assert(!kFp8Return || ((kPrefill || kUseM80) && (kV41Shape || kV42Shape)));
    constexpr bool kFoldMask = kPrefill && !kWatchdog &&
        wfp4a8::w8::kMatrixLayout<kCapacityBucket,false> &&
        wfp4a8::w8::kMatrixLayout<kCapacityBucket,true>;
    static_assert(!kFoldMask || (kPairedMBlocks == 2 && BLOCK_M == 64 &&
                  kL1NGroup == 1 && kPairedTailRows == 16 && kNumL1BlockNs == 9));
    constexpr bool kFoldRows = kFoldMask;
    constexpr uint32_t kMathRows = kFoldRows ? 160u :
        (kPairM ? kPairedMBlocks * BLOCK_M + kPairedTailRows : BLOCK_M);
    constexpr bool kStageNinth = kPrefill;
    constexpr uint32_t kAStageRows = (kUseM80 || kStageNinth) ? kMathRows
        : (kPairM ? 2 * BLOCK_M : BLOCK_M);
    constexpr uint32_t kALdsBytes = kAStageRows * BLOCK_K * (kUseM80 ? 4 : 2);
    static_assert(!kPairM || kMathRows * kNumTotalWarps * sizeof(float) <= kALdsBytes,
                  "the L1 epilogue's row maxima overlay the released A banks");
    // KA-W4A8-L1-NGROUP: 组宽必须等于 L1 一个组产出的列数，否则 L2 读 A scale 的行距错。
    constexpr uint32_t kGroupK = kL1GroupOutCols;
    constexpr uint32_t kScaleStride = (L2_SHAPE_K / kGroupK) + 1;
    constexpr uint32_t kScaleBytes = kPairM
        ? ((kMathRows * (L2_SHAPE_K / kGroupK) * sizeof(float) + 255u) / 256u) * 256u
        : BLOCK_M * kScaleStride * sizeof(float);
    static_assert(L2_SHAPE_K % kGroupK == 0, "L2 K must split into equal quant groups");
    static_assert((kPairM || kScaleBytes <= 3328) && kScaleBytes % 256 == 0,
                  "ratio table must not exceed the 256-column layout, 256-aligned");
    // KA-W4A8-SCATTER-DESC-LDS: one 64-bit destination address per math row.
    // Written before the L2 GEMM, consumed after it,
    // so the GEMM K loop hides the metadata fetch that the scatter used to pay
    // per row (SQTT: 1046 + 859 clk/row at the two vmcnt(0) drains).
    constexpr uint32_t kL2DescRows = kMathRows;
    constexpr uint32_t kL2DescBytes = kL2DescRows * sizeof(uint64_t);
    static_assert(!kFoldRows || (kALdsBytes == 20480u && kScaleBytes == 5888u &&
                  kL2DescBytes == 1280u));
    __shared__ __align__(256) char smem_gemm[kALdsBytes + kScaleBytes + kL2DescBytes];
    char* smem_w4a8_a_lds = smem_gemm;
    float* smem_group_scale = reinterpret_cast<float*>(smem_gemm + kALdsBytes);
    uint64_t* smem_l2_desc = reinterpret_cast<uint64_t*>(smem_gemm + kALdsBytes + kScaleBytes);
    static_assert((kALdsBytes + kScaleBytes) % 8 == 0,
                  "scatter descriptor area must stay 8-byte aligned");

    // =====================================================================
    // Counts and masks are immutable to late entrants. Only prepare resets
    // the per-launch counters, before the first CTA is admitted.
    // =====================================================================
    using Scheduler = MegaMoEScheduler<
        BLOCK_M, BLOCK_N, BLOCK_K,
        L1_SHAPE_N, L1_SHAPE_K,
        L2_SHAPE_N, L2_SHAPE_K,
        kW4A8ExpertsPerLaneCap, kL1NGroup, kShareSchedulerTables, kPairedMBlocks,
        /*kL2LargeMFirst=*/kPairM && !kUseM80 && kBf8Weights && !kPrefill, kFoldRows>;
    watchdog_mark<kWatchdog>(watchdog, 4);
    const uint32_t scheduler_table_idx = kShareSchedulerTables ? 0 : warp_idx;
    Scheduler scheduler(workspace, smem_expert_counts +
                        scheduler_table_idx * kWarpSizeLocal * kW4A8ExpertsPerLaneCap);

    // =====================================================================
    // D is the number of virtual shards. No shard belongs to an unscheduled
    // CTA. The first logical CTA can finish dispatch and both rank barriers.
    // =====================================================================
    constexpr uint32_t kWireRowBytes = (kHidden + sizeof(float) + 63u) & ~63u;
    static_assert(!kFp8Return || kWireRowBytes <= kHidden * sizeof(hip_bfloat16));
    if (logical_id < num_dispatch_ctas) {
        __shared__ uint32_t shard;
        uint32_t done = 0;
        while (true) {
            if (thread_idx == 0)
                shard = __hip_atomic_fetch_add(&control.progress->dispatch_next, 1u,
                                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __syncthreads();
            const uint32_t dispatch_sm_idx = __builtin_amdgcn_readfirstlane(shard);
            if (dispatch_sm_idx >= num_dispatch_ctas) break;
            for (uint32_t i = thread_idx; i < smem_uniform.num_experts; i += kNumThreads)
                smem_expert_count[i] = 0;
            __syncthreads();

            auto read_topk_idx = [&]<bool ClearEmpty>(auto process) {
                #pragma unroll
                for (uint32_t i = (dispatch_sm_idx * kNumTotalWarps + warp_idx) * kNumTokensPerWarp;
                     i < static_cast<uint32_t>(num_tokens);
                     i += num_dispatch_ctas * kNumTotalWarps * kNumTokensPerWarp) {
                    bool empty = false;
                    int expert_idx = -1;
                    if (i + (lane / kNumTopk) < static_cast<uint32_t>(num_tokens) && lane < kNumActivateLanes) {
                        expert_idx = static_cast<int>(
                            *(slices.input_topk_idx_buffer.get_data_buffer<int64_t>(i) + lane));
                        if (expert_idx >= 0)
                            process(i * kNumTopk + lane, expert_idx);
                        else
                            empty = true;
                    }
                    if constexpr (ClearEmpty && kFp8Return) {
                        // Negative routes have no remote producer. Clear only
                        // those local slots before dispatch_done is published.
                        // Zero the FP8 data too, as stale bytes may encode NaN.
                        uint64_t mask = __ballot(empty);
                        while (mask) {
                            const uint32_t bit = __ffsll(static_cast<unsigned long long>(mask)) - 1;
                            const uint64_t slot = uint64_t(i) * kNumTopk + bit;
                            using Word = vec<uint32_t, 4>;
                            static_assert(kWireRowBytes % sizeof(Word) == 0);
                            auto* row = reinterpret_cast<Word*>(
                                slices.combine_token_buffer.base + slot * kWireRowBytes);
                            #pragma unroll
                            for (uint32_t j = lane; j < kWireRowBytes / sizeof(Word); j += kWarpSizeLocal)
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
        wait_for_work(&control.progress->dispatch_done, num_dispatch_ctas);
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
    w4a8_stamp_span(block_span, thread_idx, sm_idx, &W4A8BlockSpan::t_pull_go);
    watchdog_mark<kWatchdog>(watchdog, 10);

    // Each wave claims chunks of real rows, excluding physical M64 padding.
    scheduler.fetch_expert_recv_count();

    // The dispatch histogram is dead after pull_ready. Reuse that LDS for
    // the local copy of the source counts.
    uint32_t* smem_recv_count = smem_expert_count;
    for (uint32_t i = thread_idx; i < smem_uniform.num_experts; i += kNumThreads)
        smem_recv_count[i] = static_cast<uint32_t>(workspace.get_expert_recv_count_ptr()[i]);
    __syncthreads();

    // KA-W4A8-PULL-PEER-REG: SymBuffer::map loads peer_buffer_ptrs[] from the
    // sym_buffer header (uncached global) on every call, one round trip
    // per map. Lane j keeps peer[j] - peer[me] for rank j (and j + 64 in the
    // second slot). The callback takes it with readlane on a uniform rank.
    int64_t peer_delta[kMaxRanksPerLane];
    {
        const uint8_t* self_base = sym.peer_buffer_ptrs[sym.rank_idx];
        #pragma unroll
        for (uint32_t i = 0; i < kMaxRanksPerLane; ++i) {
            const uint32_t j = i * 64 + lane;
            peer_delta[i] = (i < smem_uniform.kNumRanksPerLane &&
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

    // Keep round-robin source selection and per-expert LDS counts independent
    // of which wave claims a chunk of the flattened receive sequence.
    // P2P copy: nontemporal load/store to bypass L1 cache
    // Use vec<int32_t, 4> (GCC vector type) instead of int4 (HIP_vector_type)
    // because __builtin_nontemporal_load/store only supports integer/float/vector types.
    using vec4i = __attribute__((__vector_size__(16))) int32_t;
    constexpr uint32_t kNumInt4 = kHidden / 16;
    constexpr uint32_t kPullIters = kNumInt4 / kWarpSizeLocal;
    static_assert(kNumInt4 % kWarpSizeLocal == 0,
                  "token pull iters must cover kHidden");
    auto run_pull = [&](uint32_t expert_begin, uint32_t expert_end, uint32_t* pull_next) {
        // Pull uses the same workspace slot and metadata bases on every ticket.
        const uint32_t* idx_base = kPrefill ?
            w4a8_uniform_ptr(workspace.get_src_token_topk_idx_ptr()) : nullptr;
        auto* meta_base = kPrefill ? w4a8_uniform_ptr(workspace.get_token_src_metadata_ptr()) : nullptr;
        const uint32_t idx_stride = workspace.num_max_recv_tokens_per_expert;
        int      cached_expert_idx = -1;
        uint32_t stored_rank_count[kMaxRanksPerLane] = {};
        // KA-W4A8-PULL-DEFER: token i's stores and its l1_arrival_count
        // release move into token i+1's callback. Its payload stays in
        // registers until token i+1's src index load is issued. The stores
        // then drain with that index load, and the release atomic drains
        // under token i+1's payload wait. Keep pending data across dynamic
        // chunk boundaries, flushing once at the end of each segment.
        bool     has_pending = false;
        constexpr bool matrix_pull = kPairM && wfp4a8::w8::kMatrixLayout<kCapacityBucket, false>;
        bool pending_matrix = false;
        uint32_t pend_block = 0, pend_pool_token = 0;
        uint32_t pend_rank = 0, pend_src_token = 0, pend_topk = 0;
        float    pend_sf = 0.0f, pend_w = 0.0f;
        vec4i    pend_buf[kPullIters];
        vec4i*   pend_dst[kPullIters];
        struct PullToken { uint32_t rank, src, topk, pool, block; };
        PullToken first_token{};
        bool has_first_token=false;
        auto pull_pair = [&](PullToken a,PullToken b,bool second) {
            if constexpr ((DG_W4A8_RUNTIME_OPT & 2)!=0) {
                const int64_t da=peer_delta_of(a.rank), db=peer_delta_of(b.rank);
                const auto* pa=reinterpret_cast<const vec4i*>(
                    reinterpret_cast<const uint8_t*>(slices.input_token_buffer.get_data_buffer(a.src))+da);
                const auto* pb=reinterpret_cast<const vec4i*>(
                    reinterpret_cast<const uint8_t*>(slices.input_token_buffer.get_data_buffer(b.src))+db);
                vec4i va[kPullIters],vb[kPullIters];
                #pragma unroll
                for (uint32_t k=0;k<kPullIters;++k) {
                    const uint32_t j=lane+k*kWarpSizeLocal;
                    va[k]=__builtin_nontemporal_load(pa+j);
                    if (second) vb[k]=__builtin_nontemporal_load(pb+j);
                }
                float sa=0,sb=0,wa=0,wb=0;
                if (lane==0) {
                    sa=__builtin_nontemporal_load(reinterpret_cast<const float*>(
                        reinterpret_cast<const uint8_t*>(slices.input_sf_buffer.get_data_buffer<float>(a.src))+da));
                    if (second) sb=__builtin_nontemporal_load(reinterpret_cast<const float*>(
                        reinterpret_cast<const uint8_t*>(slices.input_sf_buffer.get_data_buffer<float>(b.src))+db));
                    if constexpr ((DG_W4A8_RUNTIME_OPT & 4)==0) {
                        wa=__builtin_nontemporal_load(reinterpret_cast<const float*>(
                            reinterpret_cast<const uint8_t*>(slices.input_topk_weights_buffer.get_data_buffer<float>(a.src*kNumTopk+a.topk))+da));
                        if (second) wb=__builtin_nontemporal_load(reinterpret_cast<const float*>(
                            reinterpret_cast<const uint8_t*>(slices.input_topk_weights_buffer.get_data_buffer<float>(b.src*kNumTopk+b.topk))+db));
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                __builtin_amdgcn_sched_barrier(0);
                auto* qa=reinterpret_cast<vec4i*>(slices.l1_token_buffer.get_data_buffer<uint8_t>(a.pool));
                auto* qb=reinterpret_cast<vec4i*>(slices.l1_token_buffer.get_data_buffer<uint8_t>(b.pool));
                #pragma unroll
                for (uint32_t k=0;k<kPullIters;++k) {
                    const uint32_t j=lane+k*kWarpSizeLocal;
                    __builtin_nontemporal_store(va[k],qa+j);
                    if (second) __builtin_nontemporal_store(vb[k],qb+j);
                }
                if (lane==0) {
                    __builtin_nontemporal_store(sa,slices.l1_sf_buffer.get_data_buffer<float>(a.pool));
                    if constexpr ((DG_W4A8_RUNTIME_OPT & 4)==0)
                        __builtin_nontemporal_store(wa,slices.l1_topk_weights_buffer.get_data_buffer<float>(a.pool));
                    auto* ma=workspace.get_token_src_metadata_ptr(a.pool);
                    ma->rank_idx=a.rank;ma->token_idx=a.src;ma->topk_idx=a.topk;
                    if (second) {
                        __builtin_nontemporal_store(sb,slices.l1_sf_buffer.get_data_buffer<float>(b.pool));
                        if constexpr ((DG_W4A8_RUNTIME_OPT & 4)==0)
                            __builtin_nontemporal_store(wb,slices.l1_topk_weights_buffer.get_data_buffer<float>(b.pool));
                        auto* mb=workspace.get_token_src_metadata_ptr(b.pool);
                        mb->rank_idx=b.rank;mb->token_idx=b.src;mb->topk_idx=b.topk;
                    }
                }
                // All lanes finish their stores before either ready release.
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                __builtin_amdgcn_sched_barrier(0);
                if (lane==0) {
                    __hip_atomic_fetch_add((control.l1_arrival + a.block),1,
                                           __ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
                    if (second) __hip_atomic_fetch_add((control.l1_arrival + b.block),1,
                                           __ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
        };
        auto store_pending = [&]() {
            if (!has_pending) return;
            // Keep K8 order through Pull for FP8 matrix inputs. Short tails
            // gather the two halves in read_a. Other paths still convert
            // when the source and destination column layouts differ.
            const bool source_matrix = kFp8Return ? matrix_pull : (kHidden == 5120 && matrix_input);
            if ((kFp8Return && matrix_pull) ? false : pending_matrix != source_matrix) {
                using pair_t = __attribute__((__vector_size__(8))) int32_t;
                auto* row = reinterpret_cast<pair_t*>(
                    slices.l1_token_buffer.get_data_buffer<uint8_t>(pend_pool_token));
                #pragma unroll
                for (uint32_t k = 0; k < kPullIters; ++k) {
                    const uint32_t j = lane + k * kWarpSizeLocal;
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
                auto* meta = (kPrefill ? meta_base + pend_pool_token : workspace.get_token_src_metadata_ptr(pend_pool_token));
                meta->rank_idx = pend_rank;
                meta->token_idx = pend_src_token;
                meta->topk_idx = pend_topk;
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
        scheduler.for_each_pulled_token(
            expert_begin, expert_end, pull_next,
            [&](uint32_t cur_expert, uint32_t token_idx_in_expert,
                uint32_t pool_token_idx, uint32_t pool_block_idx, uint32_t rows_in_expert) {
            const int current_expert_idx = static_cast<int>(cur_expert);
            if (cached_expert_idx != current_expert_idx) {
                cached_expert_idx = current_expert_idx;
                #pragma unroll
                for (uint32_t i = 0; i < kMaxRanksPerLane; ++i) {
                    if (i >= smem_uniform.kNumRanksPerLane) break;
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
            const bool ep8_rr = kPrefill && num_ranks == 8;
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
                        if (i >= smem_uniform.kNumRanksPerLane) break;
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
                            if (i >= smem_uniform.kNumRanksPerLane) break;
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
                        if (i >= smem_uniform.kNumRanksPerLane) break;
                        remaining[i] -= constexpr_min(remaining[i], length);
                    }
                }
            }

            const uint32_t src_token_topk_idx = kPrefill ?
                idx_base[static_cast<uint64_t>(cur_expert) * num_ranks * idx_stride +
                         current_rank_in_expert_idx * idx_stride + token_idx_in_rank] :
                *workspace.get_src_token_topk_idx_ptr(
                    current_expert_idx, current_rank_in_expert_idx, token_idx_in_rank);
            const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
            const uint32_t src_topk_idx  = src_token_topk_idx % kNumTopk;

            if constexpr ((DG_W4A8_RUNTIME_OPT & 2)!=0) {
                PullToken current{current_rank_in_expert_idx,src_token_idx,src_topk_idx,pool_token_idx,pool_block_idx};
                if (!has_first_token) { first_token=current;has_first_token=true; }
                else { pull_pair(first_token,current,true);has_first_token=false; }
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
                const uint32_t i = lane + k * kWarpSizeLocal;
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
                    (token_idx_in_expert >= 128 && left <= kPairedTailRows);
                if constexpr (kFoldRows) {
                    const uint32_t d = wfp4a8_fold_width(total);
                    if (d != 0u || wfp4a8_ten_count(total) != 0u)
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
        if constexpr ((DG_W4A8_RUNTIME_OPT & 2)!=0) {
            if (has_first_token) pull_pair(first_token,first_token,false);
        } else {
            store_pending();
            release_pending();
        }
    };

    // Every admitted CTA helps with the prefix (the full range for P=0).
    // Logical CTA 0 can drain the entire suffix even if no other CTA enters.
    const uint32_t epr_u = static_cast<uint32_t>(num_experts_per_rank);
    const uint32_t pull_ctas_u = static_cast<uint32_t>(pull_ctas);
    const uint32_t split = pull_ctas_u == 0 ? epr_u
        : constexpr_min(static_cast<uint32_t>(prepull_experts), epr_u);
    run_pull(0, split, &control.progress->pull_next[0]);
    // With two CTAs per CU, corresponding blocks in the two grid halves
    // usually share a CU. Use this placement only as a scheduling hint.
    // Logical CTA 0 is admitted and can drain both Pull and L1 by itself.
    const uint32_t half_grid = num_ctas / 2u;
    const bool front_worker = sm_idx < half_grid && (sm_idx & 1u) == 0;
    const bool split_roles = kPrefill && !kWatchdog && num_ranks == 8 &&
        num_tokens == num_max_tokens_per_rank &&
        (num_tokens == 2048 || num_tokens == 4096 || num_tokens == 8192) &&
        (num_ctas % 2u == 0) && pull_ctas_u != 0 && pull_ctas_u < half_grid;
    const bool suffix_pull = split_roles
        ? logical_id == 0 || (sm_idx >= half_grid && sm_idx - half_grid + 1u < pull_ctas_u)
        : logical_id < pull_ctas_u;
    if (suffix_pull && split < epr_u)
        run_pull(split, epr_u, &control.progress->pull_next[1]);

    // The rest of the suffix producers can move directly to L2.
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

    w4a8_stamp_span(block_span, thread_idx, sm_idx, &W4A8BlockSpan::t_l1_enter);
    // KA-W4A8-FULL-PREEMPT: L1 work units are claimed from a global ticket
    // (not a static `block_idx += kL1Stride` walk); the same applies to L2.
    auto run_l1_tile = [&](uint32_t expert_idx,
                           uint32_t num_k_blocks,
                           uint32_t m_blk, uint32_t n_grp) {
            (void)num_k_blocks;
            // KA-W4A8-L1-NGROUP: n_grp 是 L1 工作单元号（kL1NGroup 个 n_blk）。
            // kL1NGroup == 1 时它就是 n_blk，路径与改前逐条相同。
            const uint32_t n_blk = n_grp * kL1NGroup;
            const uint32_t default_m = [&] {
                if constexpr (kPairM)
                    return __builtin_amdgcn_readfirstlane(
                        scheduler.template get_valid_paired_m<kPairedTailRows>());
                else
                    return scheduler.get_valid_m();
            }();
            const uint32_t expert_rows = kFoldRows
                ? __builtin_amdgcn_readfirstlane(scheduler.current_num_tokens) : 0u;
            const Wfp4a8FoldTile folded = kFoldRows
                ? wfp4a8_fold_tile(expert_rows, m_blk, default_m)
                : Wfp4a8FoldTile{default_m, 0u};
            const uint32_t valid_m = folded.valid;
            if constexpr (kPairM) {
                if (valid_m == 0) return;
            }
            // Physical data rows and logical L2 ready masks are different
            // coordinate spaces. Both GEMMs use the same contiguous data rows.
            const uint32_t pool_block_idx = scheduler.get_current_pool_block_offset() + m_blk;
            const uint32_t m_idx = pool_block_idx * BLOCK_M + folded.bias;

            watchdog_mark<kWatchdog>(watchdog, 20, expert_idx, m_blk, n_blk);
            // ============ L1 GEMM ============
            if (epilogue_warp_idx == 0 && lane == 0) {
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
                            ? constexpr_min(BLOCK_M, expert_rows -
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

            // L1 GEMM setup
            const char* matrixA = reinterpret_cast<const char*>(
                slices.l1_token_buffer.get_data_buffer(m_idx));
            // HIPC N32 packed B: expert = N*K/2 bytes; n_blk = 32*BLOCK_N bytes.
            constexpr uint32_t kPackedBytesPerNBlockL1 = 32u * BLOCK_N;
            const char* matrixB = reinterpret_cast<const char*>(
                l1_weights
                + static_cast<uint64_t>(expert_idx) * (static_cast<uint64_t>(L1_SHAPE_N) * L1_SHAPE_K / 2)
                + static_cast<uint64_t>(n_blk) * kPackedBytesPerNBlockL1);
            const float* matrixA_scale = slices.l1_sf_buffer.get_data_buffer<float>(m_idx);
            const float* matrixB_scale = l1_weights_scale + expert_idx * L1_SHAPE_N
                + n_blk * BLOCK_N;
            // KA-W4A8-BM64-FUSED-PHASE: SiLU and the 256-column group quant
            // run on C_reg. The arrival bit means this tile's FP8 and scale
            // are visible, not that l1_output bf16 was stored.
            int8_t* y_i8 = slices.l2_token_buffer.get_data_buffer<int8_t>(m_idx);
            float* y_sf = slices.l2_sf_buffer.get_data_buffer<float>(m_idx);
            constexpr int32_t kOutColsPerNBlk = BLOCK_N / 2;
            // KA-W4A8-L1-NGROUP: sf 每行 kNumL1Groups 个（每 768 列一个），必须等于
            // L2 groupwise 的 K_GROUPS，否则 L2 读 A scale 的行距错。256 路径下
            // kNumL1Groups == kIntermediateHidden / (BLOCK_N/2)，与改前同值。
            constexpr int32_t kSfStride = static_cast<int32_t>(kNumL1Groups);
            // asm volatile("s_setprio 3");

            if constexpr (kPairM) {
                wfp4a8::w8::l1<kFastFp4Activation, kCapacityBucket, kFp8Return, kHidden, kIntermediateHidden>(
                    reinterpret_cast<const int8_t*>(matrixA), reinterpret_cast<const int8_t*>(matrixB),
                    matrixA_scale, matrixB_scale, valid_m, y_i8, y_sf, n_blk, smem_w4a8_a_lds,
                    activation_clamp, fast_math);
            } else {
                if constexpr (kL1NGroup == 1) {
                    gemm_wfp4a8_bm64_oneshot_silu_quant<BLOCK_M, BLOCK_N, BLOCK_K,
                                                        32, kNumTotalWarps, Tile::kPipeStage, kNumTotalWarps,
                                                        kBf8Weights>(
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
                                                     static_cast<int>(kL1NGroup), kBf8Weights>(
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
                // KA-W4A8-L1-NGROUP: 一次 OR 上本组覆盖的 kL1NGroup 位，读方永远
                // 看不到「组内只写了一半」的中间态，所以 L2 的「等 kNumL1BlockNs 位
                // 全齐」条件不用改。
                // kL1NGroup consecutive n_blk bits are published in one
                // atomic_or; the group always covers N bits (8/NG groups x NG
                // bits = 8 bits), so the L2 wait condition is unchanged.
                constexpr uint64_t kMaskBits = (1ull << kL1NGroup) - 1ull;
                __hip_atomic_fetch_or(
                    reinterpret_cast<uint64_t*>((control.l2_mask + pool_block_idx)),
                    (kMaskBits << n_blk), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                if constexpr (kPairM && !kFoldMask) {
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
        const bool allow_early_l2 = split_roles && logical_id != 0 && front_worker;
        uint32_t* l1_ticket_ptr = control.l1_ticket;
        while (true) {
            if (warp_idx == 0 && lane == 0) {
                const uint32_t ticket = __hip_atomic_fetch_add(
                    l1_ticket_ptr, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                smem_l1_ticket = ticket;
                smem_l1_take = ticket < smem_l1_total ? 1u : 0u;
            }
            __syncthreads();
            if (smem_l1_take == 0u) break;
            uint32_t expert_idx = 0, m_blk = 0, n_grp = 0;
            const bool got = scheduler.claim_l1_preempt_tile(
                smem_l1_ticket, expert_idx, m_blk, n_grp);
            if (got) {
                if constexpr (kPairM)
                    run_l1_tile(__builtin_amdgcn_readfirstlane(expert_idx), 0u,
                        __builtin_amdgcn_readfirstlane(m_blk), __builtin_amdgcn_readfirstlane(n_grp));
                else
                    run_l1_tile(expert_idx, 0u, m_blk, n_grp);
            }
            // Finish the claimed tile before switching queues. All waves
            // read the same ticket before the next claim can overwrite it.
            const bool enter_l2 = allow_early_l2 &&
                (kFp8Return && kPrefill
                    ? smem_l1_ticket * 100u >= smem_l1_total * 65u
                    : smem_l1_ticket >= smem_l1_total / 2u);
            __syncthreads();
            if (enter_l2) break;
        }
    }
    __syncthreads();
    w4a8_stamp_span(block_span, thread_idx, sm_idx, &W4A8BlockSpan::t_l1_exit);

    // Each L2 tile waits for its own L1 completion masks.
    // =====================================================================
    // Only the automatic large EP8 W8 specialization uses two N segments.
    // Each wave combines one 512-column panel at a time in the original
    // TopK order, with FP32 accumulation and a single BF16 conversion.
    constexpr bool kOverlap = kCapacityBucket == 8192 && (DG_W4A8_RUNTIME_OPT & 64) == 0;
    constexpr uint32_t kFrontN = 7;
    constexpr uint32_t kCombineStride = 4;
    constexpr uint32_t kCombineBatch = 8;
    static_assert(!kOverlap || (kPairM && kHidden == 5120 && BLOCK_N == 512));

    // One FP8 byte per column and a single FP32 restore factor at
    // byte 5120. Keep all rows aligned to 64 B in the existing IPC buffer.
    constexpr uint32_t kPitch = kFp8Return ? BLOCK_N : BLOCK_N * 2u;
    auto wire_buffer = [&](uint32_t tok, uint32_t kidx, uint32_t j) -> uint8_t* {
        auto& buf = slices.combine_token_buffer;
        if constexpr (!kFp8Return)
            return static_cast<uint8_t*>(buf.get_data_buffer(tok, kidx)) + j * kPitch;
        return buf.base + (uint64_t(tok) * kNumTopk + kidx) * kWireRowBytes + j * kPitch;
    };
    auto combine_weight = [&](uint32_t token, uint32_t k) {
        if constexpr (kFp8Return)
            return *reinterpret_cast<const float*>(wire_buffer(token, k, 0) + kHidden);
        return slices.input_topk_weights_buffer.get_data_buffer<float>(token)[k];
    };

    auto combine_panel = [&](uint32_t token, const float* weights, int4* dst, uint32_t j, uint32_t lane) {
        constexpr uint32_t kValues = sizeof(int4) / sizeof(hip_bfloat16);
        const uint32_t offset = j * kWarpSizeLocal + lane;
        float acc[kValues] = {};
        #pragma unroll
        for (uint32_t k = 0; k < kNumTopk; ++k) {
            if constexpr (kFp8Return) {
                const auto* row = wire_buffer(token, k, j);
                const auto packed = reinterpret_cast<const uint2*>(row)[lane];
                const float mult = weights[k];
                #pragma unroll
                for (int i=0; i<2; ++i) {
                    const uint32_t word = i ? packed.y : packed.x;
                    auto a = __builtin_hcu_cvt_pk_f32_fp8(word,0);
                    auto b = __builtin_hcu_cvt_pk_f32_fp8(word,1);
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
        if constexpr (kFp8Return) {
            const uint32_t pos = j*128u + (lane>>3)*16u + (lane&7u);
            auto* p = reinterpret_cast<int2*>(dst);
            p[pos] = make_int2(out.x, out.y);
            p[pos+8] = make_int2(out.z, out.w);
        } else dst[offset] = out;
    };

    // A wave consumes two consecutive 512-element FP8 panels.
    auto combine_pairs = [&](uint32_t token, const float* weights, int4* dst,
                             uint32_t begin, uint32_t end, uint32_t local_lane) {
        uint32_t j = begin;
        if constexpr (kFp8Return && (kPrefill || kV42Shape)) {
            using Pair = float __attribute__((ext_vector_type(2)));
            using Words = uint32_t __attribute__((ext_vector_type(4)));
            #pragma unroll 1
            for (; j + 1 < end; j += 2) {
                Pair acc[2][4] = {};
                #pragma unroll
                for (uint32_t k = 0; k < kNumTopk; ++k) {
                    const auto words = reinterpret_cast<const Words*>(wire_buffer(token, k, j))[local_lane];
                    const Pair factor = {weights[k], weights[k]};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const auto a = __builtin_hcu_cvt_pk_f32_fp8(words[i], 0);
                        const auto b = __builtin_hcu_cvt_pk_f32_fp8(words[i], 1);
                        acc[0][i] += factor * Pair{a[0], a[1]};
                        acc[1][i] += factor * Pair{b[0], b[1]};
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
        const uint32_t local_lane = kFp8Return ? (wfp4a8::w8::local_thread<true>() & 63u) : lane;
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
                float weights[kNumTopk];
                #pragma unroll
                for (uint32_t k = 0; k < kNumTopk; ++k)
                    weights[k] = combine_weight(token, k);
                auto* dst = reinterpret_cast<int4*>(y + token * kHidden);
                combine_pairs(token, weights, dst, 0, kFrontN, local_lane);
            }
            if constexpr (!Drain) break;
        }
    };

    // ALL BLOCKS: L2 GEMM. Every L2 tile comes from the global L2 ticket.
    // =====================================================================
    {
        // KA-W4A8-L2-PREEMPT: the legacy static walk and the "static head +
        // preemptive tail" split are replaced by one ticket walk covering
        // all experts (preempt_from = 0).
        auto run_l2_tile = [&](uint32_t expert_idx,
                               uint32_t num_k_blocks,
                               uint32_t m_blk, uint32_t n_blk) {
            const uint32_t default_m = [&] {
                if constexpr (kPairM)
                    return __builtin_amdgcn_readfirstlane(
                        scheduler.template get_valid_paired_m<kPairedTailRows>());
                else
                    return scheduler.get_valid_m();
            }();
            const uint32_t expert_rows = kFoldRows
                ? __builtin_amdgcn_readfirstlane(scheduler.current_num_tokens) : 0u;
            const Wfp4a8FoldTile folded = kFoldRows
                ? wfp4a8_fold_tile(expert_rows, m_blk, default_m)
                : Wfp4a8FoldTile{default_m, 0u};
            const uint32_t valid_m = folded.valid;
            if constexpr (kPairM) {
                if (valid_m == 0) return;
            }
            // Physical data rows and logical L2 ready masks are different
            // coordinate spaces. Both GEMMs use the same contiguous data rows.
            const uint32_t pool_block_idx = scheduler.get_current_pool_block_offset() + m_blk;
            const uint32_t m_idx = pool_block_idx * BLOCK_M + folded.bias;
            (void)num_k_blocks;

            watchdog_mark<kWatchdog>(watchdog, 30, expert_idx, m_blk, n_blk);
            // Wait until every L1 N tile of this M block has published its group.
            if (epilogue_warp_idx == 0 && lane == 0) {
                volatile const uint64_t* vptr = (control.l2_mask + pool_block_idx);
                const uint64_t expected = (kNumL1BlockNs >= 64) ?
                    ~0ull : ((1ull << kNumL1BlockNs) - 1ull);
                watchdog_mark<kWatchdog>(watchdog, 6, expert_idx, m_blk, pool_block_idx, vptr, expected);
                while (__hip_atomic_load(vptr, __ATOMIC_ACQUIRE,
                                          __HIP_MEMORY_SCOPE_SYSTEM) != expected) {
                    __builtin_amdgcn_s_sleep(0);
                    prof_snop_run<4>();  // KA-PROF-SNOP L2wait
                }
                if constexpr (kPairM && !kFoldMask) {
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

            // KA-W4A8-SCATTER-DESC-LDS: resolve the per-row scatter target now,
            // one lane per row (one coalesced 12 B metadata load per row), and
            // park the 64-bit destination in LDS. The GEMM below runs for the
            // whole K loop (~thousands of cycles), which covers the uncached
            // metadata latency; the scatter afterwards is a pure LDS read plus
            // the 16 B P2P store. Descriptors carry the n_blk segment offset so
            // the scatter loop needs no per-row address math at all.
            uint32_t meta_row = thread_idx;
            if constexpr (kPrefill)
                asm volatile("" : "+v"(meta_row) :: "memory");
            if (meta_row < valid_m) {
                const auto& meta = *workspace.get_token_src_metadata_ptr(m_idx + meta_row);
                auto* row = static_cast<uint8_t*>(
                    sym_map(wire_buffer(meta.token_idx, meta.topk_idx, 0), meta.rank_idx));
                smem_l2_desc[meta_row] = reinterpret_cast<uint64_t>(row + n_blk * kPitch);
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
            const float* matrixA_scale = slices.l2_sf_buffer.get_data_buffer<float>(m_idx);
            const float* matrixB_scale = l2_weights_scale + expert_idx * L2_SHAPE_N
                + n_blk * BLOCK_N;
            hip_bfloat16* l2_tile = w4a8_l2_cta_tile;
            constexpr bool kScatterToCombine = kBf8Weights;
            // asm volatile("s_setprio 3");

            // KA-W4A8-L1-NGROUP: GROUP_SIZE 必须等于 L1 的量化组宽 kGroupK。
            if constexpr (kPairM) {
                wfp4a8::w8::l2<kCapacityBucket, kFp8Return, kHidden, kIntermediateHidden>(
                    reinterpret_cast<const int8_t*>(matrixA), reinterpret_cast<const int8_t*>(matrixB),
                    matrixA_scale, matrixB_scale, valid_m, smem_w4a8_a_lds, smem_group_scale,
                    smem_l2_desc,
                    reinterpret_cast<const float*>(slices.l1_output_buffer.base) + expert_idx,
                    n_blk == 0, slices.l1_topk_weights_buffer.get_data_buffer<float>(m_idx));
            } else {
                gemm_wfp4a8_bm64_groupwise_tile<L2_SHAPE_N, L2_SHAPE_K,
                                                BLOCK_M, BLOCK_N, BLOCK_K,
                                                32, kNumTotalWarps, Tile::kPipeStage, kNumTotalWarps,
                                                static_cast<int>(kGroupK), /*UseSlcStore=*/false,
                                                kScatterToCombine, kBf8Weights>(
                    reinterpret_cast<const int8_t*>(matrixA),
                    reinterpret_cast<const int8_t*>(matrixB),
                    matrixA_scale, matrixB_scale,
                    /*tile_m=*/0, /*tile_n=*/0,
                    static_cast<int32_t>(valid_m), l2_tile,
                    static_cast<int32_t>(BLOCK_N),
                    smem_w4a8_a_lds, smem_group_scale, smem_l2_desc);
            }

            // For the large W8 bucket the ticket-loop barrier below already
            // protects LDS descriptors until all waves finish direct scatter.
            if constexpr (kCapacityBucket == 8192) {
                static_assert(kPairM && kScatterToCombine);
            } else {
                __syncthreads();
            }
            if constexpr (kScatterToCombine)
                return;

            // KA-W4A8-BN512-SCATTER / KA-W4A8-BM64-W4-GRID: one int4 is 8 bf16.
            // BN=512: 64 lanes × 1 int4, dst index n_blk*64+lane.
            // L1 has 12 n_blk, L2 has 14. 14 × 64 = 896 int4 = 7168 columns.
            // Combine still walks the full H=7168 row as j*64+lane.
            constexpr uint32_t kBf16PerInt4 = 8;
            constexpr uint32_t kInt4PerRow = BLOCK_N / kBf16PerInt4;
            static_assert(kInt4PerRow % kWarpSizeLocal == 0,
                          "scatter int4 count must be a multiple of the lanes");
            constexpr uint32_t kScatterPasses = kInt4PerRow / kWarpSizeLocal;

            if constexpr ((DG_W4A8_RUNTIME_OPT & 1) != 0) {
                static_assert(kScatterPasses==1,"scatter experiment expects BN512");
                for (uint32_t r=epilogue_warp_idx;r<valid_m;r+=2*kNumTotalWarps) {
                    const uint32_t r1=r+kNumTotalWarps;
                    vec4i v0=*reinterpret_cast<const vec4i*>(l2_tile+r*BLOCK_N+lane*8);
                    vec4i v1={};
                    if (r1<valid_m) v1=*reinterpret_cast<const vec4i*>(l2_tile+r1*BLOCK_N+lane*8);
                    // Keep both row loads live before either store; otherwise
                    // RA can turn an unrolled loop back into load/wait/store.
                    asm volatile("" : "+v"(v0),"+v"(v1) : : "memory");
                    *reinterpret_cast<vec4i*>(smem_l2_desc[r]+lane*16)=v0;
                    if (r1<valid_m) *reinterpret_cast<vec4i*>(smem_l2_desc[r1]+lane*16)=v1;
                }
            } else {
            for (uint32_t row_in_block = epilogue_warp_idx;
                 row_in_block < valid_m;
                 row_in_block += kNumTotalWarps) {
                // KA-W4A8-SCATTER-DESC-LDS: warp-uniform 8 B LDS read, the
                // destination already carries the n_blk segment offset.
                auto* dst = reinterpret_cast<int4*>(smem_l2_desc[row_in_block]);
                const auto* row_ptr = reinterpret_cast<const int4*>(
                    l2_tile + row_in_block * BLOCK_N);
                #pragma unroll
                for (uint32_t pass = 0; pass < kScatterPasses; ++pass) {
                    const uint32_t vec = pass * kWarpSizeLocal + lane;
                    dst[vec] = row_ptr[vec];
                }
            }
            }
            // __syncwarp();  -- redundant, __syncthreads below covers
        };
        // CTAs claim all L2 tiles from the global ticket.
        __shared__ uint32_t smem_tail_total;
        __shared__ uint32_t smem_ticket;
        __shared__ uint32_t smem_take;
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
            const uint32_t poll_lane = kFp8Return ? (wfp4a8::w8::local_thread<true>() & 63u) : lane;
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
        uint32_t* ticket_ptr = kPrefill ? nullptr : control.l2_ticket;
        uint32_t completed = 0;
        while (true) {
            // One ticket per CTA; only warp 0 lane 0 may atomicAdd.
            if (warp_idx == 0 && lane == 0) {
                // Reload the pointer from LDS at claim time on the high-register path.
                if constexpr (kPrefill)
                    ticket_ptr = static_cast<const volatile ControlPointers&>(control).l2_ticket;
                const uint32_t ticket = __hip_atomic_fetch_add(
                    ticket_ptr, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                smem_ticket = ticket;
                smem_take = ticket < l2_total ? 1u : 0u;
            }
            __syncthreads();
            if constexpr (kOverlap) {
                if (front_completed && smem_ticket >= first_count)
                    publish_front();
            }
            if (smem_take == 0u) break;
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
                    run_l2_tile(__builtin_amdgcn_readfirstlane(expert_idx), 0u,
                        __builtin_amdgcn_readfirstlane(m_blk), __builtin_amdgcn_readfirstlane(n_blk));
                else
                    run_l2_tile(expert_idx, 0u, m_blk, n_blk);
                if constexpr (kOverlap) {
                    if (smem_ticket < first_count)
                        ++front_completed;
                    else if (split_roles ? front_worker : logical_id % kCombineStride == 0)
                        try_combine_front();
                }
                ++completed;
            }
            __syncthreads();
        }

        // Count logical GEMM tiles only after all direct BF16 or staged
        // HIPC scatter writes are system-visible. A claimed ticket is not a
        // completion, and an M80/M144 ticket can cover several physical M64s.
        if (completed) {
            __threadfence_system();
            __syncthreads();
            if (thread_idx == 0)
                __hip_atomic_fetch_add(&control.progress->l2_done, completed,
                                       __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
        w4a8_stamp_span(block_span, thread_idx, sm_idx, &W4A8BlockSpan::t_l2_exit);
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
        wait_for_work(&control.progress->combine_ready, 1);
    }
    watchdog_mark<kWatchdog>(watchdog, 40);

    if constexpr (kOverlap)
        combine_front.template operator()<true>();

    // Combine: y[token] = sum_k(topk_weights[k] * combine[k, token, :])
    {
        const uint32_t combine_lane = kFp8Return ? (wfp4a8::w8::local_thread<true>() & 63u) : lane;
        constexpr uint32_t kNumHiddenBytes = kHidden * sizeof(hip_bfloat16);
        constexpr uint32_t kNumChunkUint4 = kNumHiddenBytes / 16;
        constexpr uint32_t kNumUint4PerLane = kNumChunkUint4 / kWarpSizeLocal;
        constexpr uint32_t kNumBF16PerUint4 = 16 / sizeof(hip_bfloat16);

        while (true) {
            uint32_t token_idx = 0;
            if (combine_lane == 0)
                token_idx = __hip_atomic_fetch_add(&control.progress->combine_next, 1u,
                                                   __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            token_idx = __builtin_amdgcn_readfirstlane(token_idx);
            if (token_idx >= static_cast<uint32_t>(num_tokens)) break;

            float weights[kNumTopk];
            #pragma unroll
            for (uint32_t k = 0; k < kNumTopk; ++k) {
                weights[k] = combine_weight(token_idx, k);
            }

            auto* dst_base = reinterpret_cast<int4*>(y + token_idx * kHidden);

            if constexpr (!kFp8Return && (DG_W4A8_RUNTIME_OPT & 64)!=0) {
                static_assert(kNumUint4PerLane%2==0,"topk2 expects an even chunk count");
                for (uint32_t j=0;j<kNumUint4PerLane;j+=2) {
                    vec4i rows0[kNumTopk],rows1[kNumTopk];
                    #pragma unroll
                    for (uint32_t k=0;k<kNumTopk;++k) {
                        const auto* src=reinterpret_cast<const vec4i*>(slices.combine_token_buffer.get_data_buffer(token_idx,k));
                        rows0[k]=src[j*kWarpSizeLocal+lane];
                        rows1[k]=src[(j+1)*kWarpSizeLocal+lane];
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
                        dst_base[(j+uint32_t(Second))*kWarpSizeLocal+lane]=out;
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
