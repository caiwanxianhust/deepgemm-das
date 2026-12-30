// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "buffer_layout_wfp4a8.cuh"
#include "comm_wfp4a8.cuh"
#include "kernel_traits_wfp4a8.cuh"

namespace deep_gemm::mega::wfp4a8 {

inline constexpr uint32_t kPrepareThreads = 256;

namespace prepare_dispatch {

using Problem = ProblemSpec<6, 5120, 2304, 48, 8>;
constexpr uint32_t kExperts = Problem::kNR * Problem::kEPR;
constexpr uint32_t kFirstShard = 1 + Problem::kEPR;  // Control, then per-expert peaks.
constexpr uint32_t kBatch = 8;  // Routes per thread before reserving global offsets.
static_assert(kPrepareThreads % kWarpSize == 0 && Problem::kNR <= kPrepareThreads);
static_assert(Problem::kTopK <= Problem::kNR, "all routes to one expert must fit its source slice");

struct Args {
    uint32_t src_rank;
    uint32_t tokens;
    uint32_t shards;
    const int64_t* ids;
    uint8_t* combine_base;
    uint64_t combine_slot_bytes;
};

// Control allocates one arrival counter per eight pool rows. Prefill
// consumes only one per 64. The final bins are independent of the BF16
// outputs, peak scales, ReturnRow and all arrival counters, even with no
// tokens. The smallest possible pool already includes per-expert padding.
__device__ __forceinline__ uint32_t* local_bins(const HCUMegaMoeWorkspace& ws,
                                               uint32_t* arrivals) {
    constexpr uint32_t min_rows = Problem::kEPR * (kMaxCandidateBlockM - 1);
    static_assert(min_rows / kMinCandidateBlockM >= (min_rows + 63) / 64 + kExperts);
    return arrivals + ws.num_max_pool_blocks - kExperts;
}

// SymmBuffer zeros both control regions before exposing any input
// slices. Publish consumes every bin and clears it for the next ordered
// launch or graph replay. BF16 fallback touches only the BM64 prefix,
// and Decode has a separate allocation. No public tensor aliases the bins.
__device__ __forceinline__ void publish(const HCUMegaMoeWorkspace& ws, uint32_t* arrivals,
                                        uint32_t shards) {
    auto* pending = local_bins(ws, arrivals);
    for (uint32_t i = threadIdx.x; i < kExperts; i += blockDim.x) {
        const uint32_t n = pending[i];
        pending[i] = 0;
        *ws.get_expert_send_count_ptr(i) = (uint64_t(shards) << 32) | n;
    }
    __threadfence_system();
    __syncthreads();
}

// An invalid route has no producer. Clear the payload too, because its old
// FP8 bytes can encode NaNs even with zero weight.
__device__ __forceinline__ void clear_missing(uint8_t* base, uint32_t pos, bool missing) {
    constexpr uint32_t kRowBytes = CombineLayout<CombineType::Fp8, Problem::kHidden>::kRowBytes;
    static_assert(kRowBytes % sizeof(uint4) == 0);
    const uint32_t lane = threadIdx.x % kWarpSize;
    uint64_t mask = __ballot(missing);
    while (mask) {
        const uint32_t bit = __ffsll(static_cast<unsigned long long>(mask)) - 1;
        auto* row = reinterpret_cast<uint4*>(base + uint64_t(pos - lane + bit) * kRowBytes);
        #pragma unroll
        for (uint32_t j = lane; j < kRowBytes / sizeof(uint4); j += kWarpSize)
            row[j] = make_uint4(0u, 0u, 0u, 0u);
        mask &= mask - 1;
    }
}

// One CTA owns one virtual shard. The local retired epoch is stable until
// the following fused kernel retires. Never wait for CTA 0 of this launch.
__device__ __forceinline__ void run_shard(uint8_t* sym, uint32_t capacity, const Args& args,
                                          uint32_t* arrivals) {
    const uint32_t tid = threadIdx.x;
    const uint32_t shard = blockIdx.x - kFirstShard;
    auto* base = get_workspace_base(sym, Problem::kNR);
    HCUMegaMoeWorkspace ws(base, Problem::kNR, kExperts, capacity, Problem::kTopK);
    auto* pending = local_bins(ws, arrivals ? arrivals : ws.get_l1_arrival_count_ptr());
    const uint64_t expert_stride = uint64_t(ws.num_ranks) * ws.num_max_recv_tokens_per_expert;
    __shared__ uint32_t histogram[kExperts];
    __shared__ uint32_t* index_rows[Problem::kNR];
    __shared__ uint8_t* combine;
    if (tid < Problem::kNR) {
        auto* local = reinterpret_cast<Wfp4a8Mailbox*>(base);
        const uint64_t prev = __hip_atomic_load(&local->retired_epoch, __ATOMIC_ACQUIRE,
                                                 __HIP_MEMORY_SCOPE_SYSTEM);
        auto* remote = get_workspace_base(get_peer_buffer_ptrs(sym)[tid], Problem::kNR);
        auto* peer = reinterpret_cast<Wfp4a8Mailbox*>(remote);
        if (prev >= 2) {
            while (__hip_atomic_load(&peer->retired_epoch, __ATOMIC_ACQUIRE,
                                     __HIP_MEMORY_SCOPE_SYSTEM) < prev - 1)
                __builtin_amdgcn_s_sleep(1);
        }
        HCUMegaMoeWorkspace dst(remote, Problem::kNR, kExperts, capacity, Problem::kTopK);
        dst.slot = prev & 1u;
        index_rows[tid] = dst.get_src_token_topk_idx_ptr(0, args.src_rank);
        if (tid == 0)
            combine = args.combine_base + dst.slot * args.combine_slot_bytes;
    }

    const uint32_t routes = args.tokens * Problem::kTopK;
    const uint32_t stride = args.shards * kPrepareThreads;
    for (uint32_t head = shard * kPrepareThreads; head < routes; head += kBatch * stride) {
        for (uint32_t i = tid; i < kExperts; i += kPrepareThreads)
            histogram[i] = 0;
        int expert[kBatch];
        #pragma unroll
        for (uint32_t q = 0; q < kBatch; ++q) {
            const uint32_t pos = head + tid + q * stride;
            // Validate the full ID before narrowing it to an LDS or peer index.
            const int64_t id = pos < routes ? args.ids[pos] : -1;
            expert[q] = static_cast<uint64_t>(id) < kExperts ? static_cast<int>(id) : -1;
        }
        __syncthreads();

        // Allocate a CTA-local ordinal for each route, including duplicates.
        uint32_t ordinal[kBatch];
        #pragma unroll
        for (uint32_t q = 0; q < kBatch; ++q) {
            if (expert[q] >= 0)
                ordinal[q] = __hip_atomic_fetch_add(histogram + expert[q], 1u,
                    __ATOMIC_RELAXED, __memory_scope_work_group);
        }
        __syncthreads();

        // Replace each nonempty bin with the base of its contiguous range.
        for (uint32_t i = tid; i < kExperts; i += kPrepareThreads) {
            const uint32_t n = histogram[i];
            if (n)
                histogram[i] = __hip_atomic_fetch_add(pending + i, n,
                    __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t q = 0; q < kBatch; ++q) {
            const uint32_t pos = head + tid + q * stride;
            if (expert[q] >= 0) {
                const uint32_t e = expert[q];
                const uint32_t row = histogram[e] + ordinal[q];
                const uint64_t offset = (e % Problem::kEPR) * expert_stride;
                index_rows[e / Problem::kEPR][offset + row] = pos;
            }
            clear_missing(combine, pos, expert[q] < 0 && pos < routes);
        }
        __syncthreads();  // All waves are done reading the current histogram.
    }
    __threadfence_system();
}

}  // namespace prepare_dispatch

template <typename P, typename T>
inline constexpr bool kDispatchInPrepare =
    !DG_W4A8_WATCHDOG && T::kCombineType == CombineType::Fp8 && uses_matrix(T::kVariant) &&
    std::is_same_v<P, prepare_dispatch::Problem>;

// CTA 0 prepares control state. FP8 return adds one CTA per local expert.
// Only peer-written indices and Combine rows rotate.
// Input and send_count are read before L2 completion on every peer, so the
// second rank barrier protects their reuse on the next ordered invocation.
template <CombineType C>
__global__ void wfp4a8_prepare_kernel(uint8_t* sym, uint8_t* local_control,
                                     uint32_t ranks, uint32_t experts, uint32_t capacity,
                                     uint32_t topk, bool use_cached, const float* l2sf, float* peak, int hidden,
                                     prepare_dispatch::Args dispatch) {
    if (C == CombineType::Fp8 && dispatch.shards && blockIdx.x >= prepare_dispatch::kFirstShard) {
        prepare_dispatch::run_shard(sym, capacity, dispatch,
                                    use_cached ? reinterpret_cast<uint32_t*>(local_control) : nullptr);
        return;
    }
    if (C == CombineType::Fp8 && blockIdx.x) {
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
    // Prepared dispatch overwrites every send count, including empty experts.
    if (!dispatch.shards) {
        for (uint32_t i = tid; i < experts; i += blockDim.x)
            *ws.get_expert_send_count_ptr(i) = 0;
    }
    if (tid == 0) {
        *(use_cached ? cached.l1_ticket() : ws.get_l1_preempt_ticket_ptr()) = 0;
        *(use_cached ? cached.l2_ticket() : ws.get_l2_preempt_ticket_ptr()) = 0;
        *cached.progress() = {};
        mailbox->device_epoch = epoch;
    }
}

template <CombineType C>
static inline void launch_wfp4a8_prepare(
    uint8_t* sym, uint8_t* local, int ranks, int experts, int capacity,
    int topk, int hidden, int ih, bool cached, hipStream_t stream, const float* l2sf,
    uint32_t src_rank, uint32_t tokens, uint32_t shards) {
    const auto bytes = get_local_buffer_total_bytes(ranks, experts, capacity, topk, hidden, ih);
    HCUMegaMoeWorkspace ws(nullptr, ranks, experts, capacity, topk);
    auto* control = local + (bytes - W4A8LocalControl::num_bytes(ws.num_max_pool_blocks));
    if constexpr (C != CombineType::Fp8) {
        wfp4a8_prepare_kernel<C><<<1, kPrepareThreads, 0, stream>>>(
            sym, control, ranks, experts, capacity, topk, cached, nullptr, nullptr, hidden,
            prepare_dispatch::Args{});
        return;
    }
    const auto slices = slice_sym_buffers(get_workspace_base(sym, ranks), local, ranks, experts, capacity, topk, hidden, ih);
    // Fused W8 does not use the materialized BF16 L1 tensor.
    auto* peak = reinterpret_cast<float*>(slices.l1_output_buffer.base);
    const prepare_dispatch::Args dispatch{
        src_rank, tokens, shards, reinterpret_cast<const int64_t*>(slices.input_topk_idx_buffer.base),
        slices.combine_token_buffer.base, slices.combine_token_buffer.get_num_bytes()};
    wfp4a8_prepare_kernel<C><<<1 + experts / ranks + shards, kPrepareThreads, 0, stream>>>(
        sym, control, ranks, experts, capacity, topk, cached, l2sf, peak, hidden, dispatch);
}

}  // namespace deep_gemm::mega::wfp4a8
