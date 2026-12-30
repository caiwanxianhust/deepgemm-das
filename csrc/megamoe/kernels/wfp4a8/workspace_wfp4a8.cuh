// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Workspace metadata layout for HCU MegaMoE.
// Ported from SM90 layout/mega_moe.cuh:SM90Workspace (lines 210-318).
//
// Rank barriers use a separate uncached IPC signal buffer. A persistent
// mailbox occupies the original 24-byte grid counter reservation.

#include <cstdint>
#include <hip/hip_runtime.h>
#include "params_wfp4a8.h"
#include "watchdog_wfp4a8.cuh"

namespace deep_gemm::mega::wfp4a8 {

struct Wfp4a8Mailbox {
    uint64_t retired_epoch;  // published to all peers by the last CTA to exit
    uint64_t device_epoch;   // advanced once per execution, including graph replay
    uint64_t front_tag;      // (epoch << 4) | N512 count, single writer per epoch
};
static_assert(sizeof(Wfp4a8Mailbox) == 24);

struct HCUMegaMoeWorkspace {
    void* base;
    uint32_t num_ranks, num_experts;
    uint32_t num_experts_per_rank;
    uint32_t num_max_tokens_per_rank;
    uint32_t num_max_recv_tokens_per_expert;
    uint32_t num_max_pool_blocks;
    uint32_t slot = 0;

    __host__ __device__
    HCUMegaMoeWorkspace(void* base,
                        const uint32_t num_ranks,
                        const uint32_t num_experts,
                        const uint32_t num_max_tokens_per_rank,
                        const uint32_t num_topk, const uint32_t fixed_ranks = 0)
        : base(base),
          num_ranks(num_ranks), num_experts(num_experts),
          num_max_tokens_per_rank(num_max_tokens_per_rank) {
        num_experts_per_rank = num_experts / num_ranks;
        // Each (expert, source rank) can receive all TopK routes, including
        // duplicates. Preserve the existing stride when TopK fits in EP.
        // Known EP8 tiles can fold the test without assuming anything
        // about rank-dependent addressing elsewhere in the kernel.
        const bool widen = num_topk > fixed_ranks && num_topk > num_ranks;
        num_max_recv_tokens_per_expert = (widen ? num_topk : num_ranks) * num_max_tokens_per_rank;
        const uint32_t num_max_pool_tokens = get_num_max_pool_tokens(
            num_ranks, num_max_tokens_per_rank, num_topk, num_experts_per_rank);
        num_max_pool_blocks = num_max_pool_tokens / kMinCandidateBlockM;
    }

    __host__ __device__
    uint64_t get_num_bytes() const {
        const uint32_t num_max_pool_tokens = num_max_pool_blocks * kMinCandidateBlockM;
        uint64_t n = 0;
        n += sizeof(Wfp4a8Mailbox);
        n += static_cast<uint64_t>(num_experts) * sizeof(uint64_t) * 2;        // expert send/recv count
        n += static_cast<uint64_t>(num_experts_per_rank) * sizeof(uint64_t);   // expert recv count sum
        n += align_u64(align_u32(num_max_pool_blocks, 2u), 4) * sizeof(uint32_t); // l1_arrival_count (aligned)
        n += static_cast<uint64_t>(num_max_pool_blocks) * sizeof(uint64_t);    // l2_arrival_mask
        n += static_cast<uint64_t>(num_max_pool_blocks) * sizeof(int32_t);     // l2_quant_done
        n += 2 * index_slot_elements() * sizeof(uint32_t);                      // peer-written indices
        n += static_cast<uint64_t>(num_max_pool_tokens) * sizeof(TokenSrcMetadata); // token_src_metadata
        n = align_u64(n, 16);
        n += kWatchdogBytes; // host-readable progress records
        n += 16;  // L2 preempt ticket (uint32) + pad. KA-W4A8-L2-PREEMPT
        return n;
    }

    __host__ __device__
    void* get_end_ptr() const {
        return static_cast<uint8_t*>(base) + get_num_bytes();
    }

    __host__ __device__ uint64_t index_slot_elements() const {
        return static_cast<uint64_t>(num_experts) * num_max_recv_tokens_per_expert;
    }

    // Expert send count: [num_experts] uint64_t
    __device__ uint64_t* get_expert_send_count_ptr(const uint32_t expert_idx = 0) const {
        return reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(base) + sizeof(Wfp4a8Mailbox)) + expert_idx;
    }

    // Expert recv count: [num_ranks, num_experts_per_rank] uint64_t
    __device__ uint64_t* get_expert_recv_count_ptr(
        const uint32_t rank_idx = 0, const uint32_t expert_idx = 0) const {
        return get_expert_send_count_ptr(num_experts) + rank_idx * num_experts_per_rank + expert_idx;
    }

    // Expert recv count sum: [num_experts_per_rank] uint64_t
    __device__ uint64_t* get_expert_recv_count_sum_ptr(const uint32_t expert_idx = 0) const {
        return get_expert_send_count_ptr(num_experts * 2) + expert_idx;
    }

    // L1 arrival count: [align(num_max_pool_blocks, 2)] uint32_t
    __device__ uint32_t* get_l1_arrival_count_ptr(const uint32_t pool_block_idx = 0) const {
        const auto base_ptr = get_expert_recv_count_sum_ptr(num_experts_per_rank);
        return reinterpret_cast<uint32_t*>(base_ptr) + pool_block_idx;
    }

    // L2 arrival mask: [num_max_pool_blocks] uint64_t
    __device__ uint64_t* get_l2_arrival_mask_ptr(const uint32_t pool_block_idx = 0) const {
        const auto base_ptr = get_l1_arrival_count_ptr(align_u32(num_max_pool_blocks, 2u));
        return reinterpret_cast<uint64_t*>(base_ptr) + pool_block_idx;
    }

    // L2 quant done flag: [num_max_pool_blocks] int32_t
    // Used to coordinate SwiGLU+quant: 0=not started, 1=in progress, 2=done
    __device__ int32_t* get_l2_quant_done_ptr(const uint32_t pool_block_idx = 0) const {
        const auto base_ptr = get_l2_arrival_mask_ptr(num_max_pool_blocks);
        return reinterpret_cast<int32_t*>(base_ptr) + pool_block_idx;
    }

    __device__ uint32_t* index_base() const {
        return reinterpret_cast<uint32_t*>(get_l2_quant_done_ptr(num_max_pool_blocks));
    }

    // [slot, local expert, source rank, token within source]
    __device__ uint32_t* get_src_token_topk_idx_ptr(
        const uint32_t expert_idx = 0, const uint32_t rank_idx = 0, const uint32_t token_idx = 0) const {
        return index_base() + slot * index_slot_elements() +
            static_cast<uint64_t>(expert_idx) * num_ranks * num_max_recv_tokens_per_expert +
            rank_idx * num_max_recv_tokens_per_expert + token_idx;
    }

    __host__ __device__ uint32_t* get_watchdog_ptr() const {
        return reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(base) +
                                           get_num_bytes() - 16 - kWatchdogBytes);
    }

    // Two independent uint32 ticket counters live in the last 16 bytes of the
    // workspace: [0] = L2 ticket, [2] = L1 ticket (the odd slots stay pad).
    // Prepare resets these before launching the fused kernel.
    __device__ uint32_t* get_l2_preempt_ticket_ptr() const {
        return reinterpret_cast<uint32_t*>(
            static_cast<uint8_t*>(base) + get_num_bytes() - 16);
    }

    // Separate L1 ticket: no cross-CTA reset is needed between the L1 and L2
    // ticket walks when each phase owns its own counter.
    __device__ uint32_t* get_l1_preempt_ticket_ptr() const {
        return get_l2_preempt_ticket_ptr() + 2;
    }

    // Token source metadata: [num_max_pool_tokens] TokenSrcMetadata
    __device__ TokenSrcMetadata* get_token_src_metadata_ptr(const uint32_t pool_token_idx = 0) const {
        const auto base_ptr = reinterpret_cast<TokenSrcMetadata*>(
            index_base() + 2 * index_slot_elements());
        return base_ptr + pool_token_idx;
    }
};

} // namespace deep_gemm::mega::wfp4a8
