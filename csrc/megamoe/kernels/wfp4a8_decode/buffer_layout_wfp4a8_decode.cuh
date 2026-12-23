// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Compact buffer layout dedicated to WFP4A8 Decode.
//
// Compared to the generic W8A8 buffer layout (buffer_layout.cuh):
//   1. Drops the unused HT l2_output_buffer scratch (CU * 128 * H * 2 = 90 MiB/GPU on 72 CU).
//   2. Sizes L1/L2 activation pools to the exact compact prefix-sum upper bound
//      align64(num_ranks * num_max_tokens_per_rank * min(topk, epr)) instead of
//      adding experts_per_rank * (kMaxCandidateBlockM - 1) padding.
//   3. Sizes l2_sf_buffer strictly to the decode sync metadata arrays
//      (l1_done_cnt, l2_group_ready, group_arrived, ready_groups, ready_tail, matched_jobs).
//
// Host sizing and device slicing share these exact helpers, with zero changes to
// the W8A8 or Prefill buffer layouts.

#include <cstdint>
#include "../buffer_layout.cuh"

namespace deep_gemm::mega::wfp4a8_decode {

__host__ __device__ static inline
uint32_t get_compact_pool_tokens(
    const uint32_t num_ranks,
    const uint32_t num_experts,
    const uint32_t num_max_tokens_per_rank,
    const uint32_t num_topk) {
    const uint32_t epr = (num_ranks > 0u) ? (num_experts / num_ranks) : num_experts;
    const uint32_t eff_topk = (num_topk < epr) ? num_topk : epr;
    const uint64_t max_routed =
        static_cast<uint64_t>(num_ranks) * num_max_tokens_per_rank * eff_topk;
    const uint64_t clamped = max_routed > 0u ? max_routed : 64u;
    return static_cast<uint32_t>(hcu::align_u64(clamped, 64u));
}

__host__ __device__ static inline
uint64_t get_compact_sync_bytes(
    const uint32_t num_ranks,
    const uint32_t num_experts,
    const uint32_t num_max_tokens_per_rank,
    const uint32_t num_topk) {
    const uint32_t epr = (num_ranks > 0u) ? (num_experts / num_ranks) : num_experts;
    const uint64_t max_total_src = static_cast<uint64_t>(num_ranks) * num_max_tokens_per_rank;
    const uint64_t max_groups =
        static_cast<uint64_t>(epr) + ((max_total_src * num_topk + 15u) / 16u);
    // l1_done_cnt + l2_group_ready + group_arrived + ready_groups + ready_tail + matched_jobs + guard
    const uint64_t words = 4u * max_groups + 1u + max_total_src + 16u;
    return hcu::align_u64(words * sizeof(uint32_t), 16u);
}

__host__ __device__ static inline
uint64_t get_wfp4a8_decode_local_buffer_total_bytes(
    const uint32_t num_ranks,
    const uint32_t num_experts,
    const uint32_t num_max_tokens_per_rank,
    const uint32_t num_topk,
    const uint32_t hidden,
    const uint32_t intermediate_hidden,
    const uint32_t num_sms = hcu::kNumSMs) {
    hcu::HCUMegaMoeWorkspace<> workspace(
        nullptr, nullptr, num_ranks, num_experts,
        num_max_tokens_per_rank, num_topk, num_sms, /*l1_ring_enabled=*/false);

    const uint32_t pool_tokens =
        get_compact_pool_tokens(num_ranks, num_experts, num_max_tokens_per_rank, num_topk);
    const uint64_t sync_bytes =
        get_compact_sync_bytes(num_ranks, num_experts, num_max_tokens_per_rank, num_topk);

    uint64_t offset = hcu::align_u64(workspace.get_local_num_bytes(), 16u);
    offset = hcu::align_u64(offset + static_cast<uint64_t>(pool_tokens) * hidden, 16u);
    offset = hcu::align_u64(offset + static_cast<uint64_t>(pool_tokens) * sizeof(float), 16u);
    offset = hcu::align_u64(offset + static_cast<uint64_t>(pool_tokens) * intermediate_hidden, 16u);
    offset = hcu::align_u64(offset + sync_bytes, 16u);
    offset = hcu::align_u64(
        offset + static_cast<uint64_t>(num_max_tokens_per_rank) * num_topk * sizeof(float), 16u);
    offset += hcu::get_decode_route_bytes(num_ranks, num_max_tokens_per_rank, num_topk, true);
    offset += hcu::get_decode_l1_activation_bytes(pool_tokens, intermediate_hidden, true);
    offset += hcu::get_decode_l2_sf_bytes(pool_tokens, true);
    return hcu::align_u64(offset, 16u);
}

__host__ __device__ static inline
hcu::BufferSlices slice_wfp4a8_decode_buffers(
    uint8_t* ipc_workspace_base,
    uint8_t* local_base,
    const uint32_t num_ranks,
    const uint32_t num_experts,
    const uint32_t num_max_tokens_per_rank,
    const uint32_t num_topk,
    const uint32_t hidden,
    const uint32_t intermediate_hidden,
    const uint32_t num_sms = hcu::kNumSMs) {
    hcu::HCUMegaMoeWorkspace<> workspace(
        ipc_workspace_base, local_base, num_ranks, num_experts,
        num_max_tokens_per_rank, num_topk, num_sms, /*l1_ring_enabled=*/false);

    const hcu::DataLayout fp8_token_layout(hidden);
    const hcu::DataLayout bf16_token_layout(hidden * 2u);
    const hcu::DataLayout fp8_intermediate_token_layout(intermediate_hidden);
    const hcu::DataLayout fp8_sf_layout(sizeof(float), false);
    const hcu::DataLayout input_topk_idx_layout(num_topk * sizeof(int64_t), false);
    const hcu::DataLayout input_topk_weights_layout(num_topk * sizeof(float), false);

    const uint32_t pool_tokens =
        get_compact_pool_tokens(num_ranks, num_experts, num_max_tokens_per_rank, num_topk);
    const uint64_t sync_bytes =
        get_compact_sync_bytes(num_ranks, num_experts, num_max_tokens_per_rank, num_topk);

    hcu::BufferSlices slices{};

    // --- IPC (P2P) region: identical to hcu::slice_sym_buffers ---
    uint64_t ipc_offset = workspace.get_num_bytes();

    slices.input_token_buffer = hcu::Buffer(
        fp8_token_layout, 1, num_max_tokens_per_rank, ipc_workspace_base + ipc_offset);
    ipc_offset += slices.input_token_buffer.get_num_bytes();

    slices.input_sf_buffer = hcu::Buffer(
        fp8_sf_layout, 1, num_max_tokens_per_rank, ipc_workspace_base + ipc_offset);
    ipc_offset += slices.input_sf_buffer.get_num_bytes();

    slices.input_topk_idx_buffer = hcu::Buffer(
        input_topk_idx_layout, 1, num_max_tokens_per_rank, ipc_workspace_base + ipc_offset);
    ipc_offset += slices.input_topk_idx_buffer.get_num_bytes();

    slices.combine_token_buffer = hcu::Buffer(
        bf16_token_layout, num_topk, num_max_tokens_per_rank, ipc_workspace_base + ipc_offset);

    // --- Local (L2-cached) compact region ---
    uint64_t local_offset = hcu::align_u64(workspace.get_local_num_bytes(), 16u);

    slices.l1_token_buffer = hcu::Buffer(
        fp8_token_layout, 1, pool_tokens, local_base + local_offset);
    local_offset = hcu::align_u64(local_offset + slices.l1_token_buffer.get_num_bytes(), 16u);

    slices.l1_sf_buffer = hcu::Buffer(
        fp8_sf_layout, 1, pool_tokens, local_base + local_offset);
    local_offset = hcu::align_u64(local_offset + slices.l1_sf_buffer.get_num_bytes(), 16u);

    slices.l2_token_buffer = hcu::Buffer(
        fp8_intermediate_token_layout, 1, pool_tokens, local_base + local_offset);
    local_offset = hcu::align_u64(local_offset + slices.l2_token_buffer.get_num_bytes(), 16u);

    slices.l2_sf_buffer = hcu::Buffer(
        hcu::DataLayout(static_cast<uint32_t>(sync_bytes), false), 1, 1, local_base + local_offset);
    local_offset = hcu::align_u64(local_offset + sync_bytes, 16u);

    // Unused in WFP4A8 decode (Direct PeerStore writes directly to combine_token_buffer).
    slices.l2_output_buffer = hcu::Buffer();

    slices.input_topk_weights_buffer = hcu::Buffer(
        input_topk_weights_layout, 1, num_max_tokens_per_rank, local_base + local_offset);
    local_offset = hcu::align_u64(local_offset + slices.input_topk_weights_buffer.get_num_bytes(), 16u);

    const uint64_t route_bytes =
        hcu::get_decode_route_bytes(num_ranks, num_max_tokens_per_rank, num_topk, true);
    slices.decode_route_buffer = hcu::Buffer(
        hcu::DataLayout(static_cast<uint32_t>(route_bytes), false), 1, 1, local_base + local_offset);
    local_offset += route_bytes;

    const uint64_t act_bytes =
        hcu::get_decode_l1_activation_bytes(pool_tokens, intermediate_hidden, true);
    slices.decode_l1_activation_buffer = hcu::Buffer(
        hcu::DataLayout(intermediate_hidden * static_cast<uint32_t>(sizeof(uint16_t)), false),
        1, pool_tokens, local_base + local_offset);
    local_offset += act_bytes;

    slices.decode_l2_sf_buffer = hcu::Buffer(
        hcu::DataLayout(sizeof(float), false), 1, pool_tokens, local_base + local_offset);

    return slices;
}

}  // namespace deep_gemm::mega::wfp4a8_decode
