// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Buffer layout and slicing for HCU MegaMoE.
// Ported from SM90 sm90_fp8_mega_moe.cuh:227-254 and layout/mega_moe.cuh:320-403.
//
// Key difference from SM90: SF layouts use per-token (1 float/token)
// instead of per-128-K (kHidden/32) or per-64-K (kIntermediateHidden/16).

#include <cstdint>
#include <hip/hip_runtime.h>
#include "params_wfp4a8.h"
#include "workspace_wfp4a8.cuh"
#include "local_control_wfp4a8.cuh"

namespace deep_gemm::mega::wfp4a8 {

// Data layout descriptor (simplified from SM90 layout::Data)
// require_alignment removed 鈥?never used in device code, saves 4 bytes/Buffer in registers
struct DataLayout {
    uint32_t num_bytes = 0;       // bytes per token

    __host__ __device__
    constexpr DataLayout() = default;
    __host__ __device__
    constexpr explicit DataLayout(const uint32_t bytes, const bool /*align*/ = true)
        : num_bytes(bytes) {}
};

// Buffer: a contiguous region of tokens with a per-token data layout
struct Buffer {
    DataLayout data_layout{};
    uint32_t num_ranks = 0;              // for input: 1; for combine: num_topk
    uint32_t num_max_tokens = 0;
    uint8_t* base = nullptr;             // device pointer

    __host__ __device__
    Buffer() = default;
    __host__ __device__
    Buffer(const DataLayout& layout, const uint32_t ranks,
           const uint32_t tokens, void* ptr = nullptr)
        : data_layout(layout), num_ranks(ranks),
          num_max_tokens(tokens), base(static_cast<uint8_t*>(ptr)) {}

    __host__ __device__
    uint64_t get_num_bytes_per_rank() const {
        return static_cast<uint64_t>(num_max_tokens) * data_layout.num_bytes;
    }

    __host__ __device__
    uint64_t get_num_bytes() const {
        return get_num_bytes_per_rank() * num_ranks;
    }

    __host__ __device__
    void* get_end_ptr() const {
        return base + get_num_bytes();
    }

    // Get pointer to a specific token's data within a rank
    __host__ __device__
    void* get_data_buffer(const uint32_t token_idx, const uint32_t rank_idx = 0) const {
        return base + (static_cast<uint64_t>(rank_idx) * num_max_tokens + token_idx) * data_layout.num_bytes;
    }

    template <typename T>
    __host__ __device__
    T* get_data_buffer(const uint32_t token_idx, const uint32_t rank_idx = 0) const {
        return static_cast<T*>(get_data_buffer(token_idx, rank_idx));
    }
};

// Compute the total sym_buffer size and create a slicing function.
// Mirrors SM90 get_symm_buffer_size_for_sm90_mega_moe (sm90_mega.hpp:33-138)
// but with per-token SF layouts.
//
// Buffer allocation is split into two regions:
//   - IPC buffer (fine-grained, no L2 cache): workspace + P2P areas
//     (input_token, input_sf, input_topk_idx, input_topk_weights, combine_token)
//   - Local buffer (regular hipMalloc, with L2 cache): non-P2P GEMM areas
//     (l1_token, l1_sf, l1_topk_weights, l1_output, l2_token, l2_sf, l2_output)
//     followed by BM64 tiles/park and local cached ticket/arrival/mask state.
// The local buffers are only accessed on the local GPU (no sym.map() calls),
// so they benefit from L2 cache for GEMM performance.
struct BufferSlices {
    Buffer input_token_buffer;
    Buffer input_sf_buffer;
    Buffer input_topk_idx_buffer;
    Buffer input_topk_weights_buffer;
    Buffer l1_token_buffer;
    Buffer l1_sf_buffer;
    Buffer l1_topk_weights_buffer;
    Buffer l1_output_buffer;       // BF16 temp: [num_max_pool_tokens, 2*ih]
    Buffer l2_token_buffer;
    Buffer l2_sf_buffer;
    Buffer l2_output_buffer;       // BF16 temp for HT L2 GEMM output: [num_max_pool_tokens, hidden]
    Buffer combine_token_buffer;
};

// Size of the IPC (P2P) portion: workspace + input areas + combine area
__host__ __device__ static inline
uint64_t get_ipc_buffer_total_bytes(
    const uint32_t num_ranks, const uint32_t num_experts,
    const uint32_t num_max_tokens_per_rank, const uint32_t num_topk,
    const uint32_t hidden, const uint32_t intermediate_hidden) {

    HCUMegaMoeWorkspace workspace(nullptr, num_ranks, num_experts,
                                   num_max_tokens_per_rank, num_topk);
    const uint64_t workspace_bytes = workspace.get_num_bytes();

    const DataLayout fp8_token_layout(hidden);
    const DataLayout bf16_token_layout(hidden * 2);  // sizeof(bf16) = 2
    const DataLayout fp8_sf_layout(sizeof(float), false);              // V1 per-token
    const DataLayout input_topk_idx_layout(num_topk * sizeof(int64_t), false);
    const DataLayout input_topk_weights_layout(num_topk * sizeof(float), false);

    uint64_t offset = workspace_bytes;

    // All remote reads of source-owned inputs finish before the second
    // rank barrier. This keeps the Python input views stable across replays.
    Buffer input_token_buffer(fp8_token_layout, 1, num_max_tokens_per_rank, nullptr);
    offset += input_token_buffer.get_num_bytes();
    Buffer input_sf_buffer(fp8_sf_layout, 1, num_max_tokens_per_rank, nullptr);
    offset += input_sf_buffer.get_num_bytes();
    Buffer input_topk_idx_buffer(input_topk_idx_layout, 1, num_max_tokens_per_rank, nullptr);
    offset += input_topk_idx_buffer.get_num_bytes();
    Buffer input_topk_weights_buffer(input_topk_weights_layout, 1, num_max_tokens_per_rank, nullptr);
    offset += input_topk_weights_buffer.get_num_bytes();

    // The two peer-written Combine slots share one input and local GEMM pool.
    Buffer combine_token_buffer(bf16_token_layout, num_topk, num_max_tokens_per_rank, nullptr);
    offset += 2 * combine_token_buffer.get_num_bytes();

    return align_u64(offset, 16);
}

// KA-W4A8-BM64-L2TILE / KA-W4A8-BM64-W4-GRID: BM=64 N tile is 512 columns
// (W4). Each tile is 64 × 512 bf16 = 64 KiB. The buffer holds the largest
// grid (240 CTAs on gfx936/80CU, 15 MiB; the gfx938 build used 216, 13.5 MiB).
// Smaller grids use the front of this region. BM=16/32 do not read it.
static constexpr uint32_t kW4A8Bm64L2TileCtas = 240;
static constexpr uint32_t kW4A8Bm64L2TileM = 64;
static constexpr uint32_t kW4A8Bm64L2TileN = 512;

__host__ __device__ static inline uint64_t w4a8_bm64_l2_tile_bytes() {
    return static_cast<uint64_t>(kW4A8Bm64L2TileM) * kW4A8Bm64L2TileN * 2u;
}

__host__ __device__ static inline uint64_t w4a8_bm64_l2_tiles_bytes() {
    return static_cast<uint64_t>(kW4A8Bm64L2TileCtas) * w4a8_bm64_l2_tile_bytes();
}

// Byte offset from local_buffer to CTA 0's tile. l2_output_end is the byte
// offset of l2_output_buffer's end (not yet aligned).
__host__ __device__ static inline uint64_t w4a8_bm64_l2_tile_offset(uint64_t l2_output_end) {
    return align_u64(l2_output_end, 256);
}

// KA-W4A8-L1-NGROUP / KA-W4A8-G768-PARK: a kL1NGroup=N L1 quant group parks
// the first N-1 sub-tiles' bf16 SwiGLU results in this CTA's transit area and
// keeps the last one in registers. NG2 parks 1, NG3 parks 2, NG4 parks 3, so
// the per-CTA area is sized for the largest group: 3 x [64][256] bf16 =
// 96 KiB, indexed by sm_idx, 240 CTAs = 22.5 MiB.
// Only this CTA touches it during L1; it dies before L2 starts and never
// aliases the L2 tile area.
static constexpr uint32_t kW4A8Bm64L1ParkSubs = 3;
static constexpr uint32_t kW4A8Bm64L1ParkM = 64;
static constexpr uint32_t kW4A8Bm64L1ParkN = 256;

__host__ __device__ static inline uint64_t w4a8_bm64_l1_park_bytes() {
    return static_cast<uint64_t>(kW4A8Bm64L1ParkSubs) * kW4A8Bm64L1ParkM * kW4A8Bm64L1ParkN * 2u;
}

__host__ __device__ static inline uint64_t w4a8_bm64_l1_parks_bytes() {
    return static_cast<uint64_t>(kW4A8Bm64L2TileCtas) * w4a8_bm64_l1_park_bytes();
}

// Byte offset from local_buffer to CTA 0's park area. l2_tiles_end is the byte
// offset just past the last L2 C tile.
__host__ __device__ static inline uint64_t w4a8_bm64_l1_park_offset(uint64_t l2_tiles_end) {
    return align_u64(l2_tiles_end, 256);
}

__host__ __device__ static inline
uint64_t w4a8_bm64_control_offset(uint64_t l2_output_end) {
    const auto tile_begin=w4a8_bm64_l2_tile_offset(l2_output_end);
    const auto park_begin=w4a8_bm64_l1_park_offset(tile_begin+w4a8_bm64_l2_tiles_bytes());
    return align_u64(park_begin+w4a8_bm64_l1_parks_bytes(),256);
}

// Size of the local (non-P2P) portion: L1/L2 GEMM staging areas
__host__ __device__ static inline
uint64_t get_local_buffer_total_bytes(
    const uint32_t num_ranks, const uint32_t num_experts,
    const uint32_t num_max_tokens_per_rank, const uint32_t num_topk,
    const uint32_t hidden, const uint32_t intermediate_hidden) {

    HCUMegaMoeWorkspace workspace(nullptr, num_ranks, num_experts,
                                   num_max_tokens_per_rank, num_topk);

    const DataLayout fp8_token_layout(hidden);
    const DataLayout fp8_intermediate_token_layout(intermediate_hidden);
    const DataLayout fp8_sf_layout(sizeof(float), false);
    const DataLayout fp8_intermediate_sf_layout(sizeof(float), false);
    const DataLayout l1_topk_weights_layout(sizeof(float), false);
    const DataLayout l1_output_layout(2 * intermediate_hidden * 2, false);  // BF16 [2*ih]
    const DataLayout l2_output_layout(hidden * 2, false);  // BF16 [hidden]

    const uint32_t num_max_pool_tokens = workspace.num_max_pool_blocks * kMinCandidateBlockM;

    uint64_t offset = 0;

    // L1 pool area (local — GEMM A matrix, no P2P access)
    Buffer l1_token_buffer(fp8_token_layout, 1, num_max_pool_tokens, nullptr);
    offset += l1_token_buffer.get_num_bytes();
    Buffer l1_sf_buffer(fp8_sf_layout, 1, num_max_pool_tokens, nullptr);
    offset += l1_sf_buffer.get_num_bytes();
    Buffer l1_topk_weights_buffer(l1_topk_weights_layout, 1, num_max_pool_tokens, nullptr);
    offset += l1_topk_weights_buffer.get_num_bytes();

    // L1 output temp area (BF16, for SwiGLU+quant — local GEMM output)
    Buffer l1_output_buffer(l1_output_layout, 1, num_max_pool_tokens, nullptr);
    offset += l1_output_buffer.get_num_bytes();

    // L2 pool area (local — GEMM A matrix, no P2P access)
    Buffer l2_token_buffer(fp8_intermediate_token_layout, 1, num_max_pool_tokens, nullptr);
    offset += l2_token_buffer.get_num_bytes();
    // L2 SF: blockwise (per 128 elements) → (intermediate_hidden / 128) floats per token
    const DataLayout fp8_intermediate_sf_blockwise_layout(sizeof(float) * (intermediate_hidden / 128), false);
    Buffer l2_sf_buffer(fp8_intermediate_sf_blockwise_layout, 1, num_max_pool_tokens, nullptr);
    offset += l2_sf_buffer.get_num_bytes();

    // L2 output staging (HT kernel: BF16 [hidden] per token — local GEMM output)
    Buffer l2_output_buffer(l2_output_layout, 1, num_max_pool_tokens, nullptr);
    offset += l2_output_buffer.get_num_bytes();

    // KA-W4A8-BM64-L2TILE / KA-W4A8-BM64-W4-GRID: BM=64 L2 cannot stage
    // [64, 512] bf16 beside the A LDS. One tile per CTA sits after l2_output.
    // BM=16/32 still use smem and do not read this region.
    offset = w4a8_bm64_l2_tile_offset(offset);
    offset += w4a8_bm64_l2_tiles_bytes();

    // KA-W4A8-L1-NGROUP / KA-W4A8-G768-PARK: per-CTA bf16 park area for the
    // 768-column L1 quant group. Allocated unconditionally; the 256-column
    // path (kL1NGroup = 1) never touches it, and it costs 13.5 MiB/rank.
    offset = w4a8_bm64_l1_park_offset(offset);
    offset += w4a8_bm64_l1_parks_bytes();

    // Append local-only control without moving existing tensor/IPC slices.
    offset = align_u64(offset,256);
    offset += W4A8LocalControl::num_bytes(workspace.num_max_pool_blocks);

    return align_u64(offset, 16);
}

// Slice the buffers into sub-buffers.
// ipc_workspace_base: device pointer to the start of the workspace region
//                     (after IPC header: peer ptrs + signal ptrs + runtime_num_tokens)
// local_base: device pointer to the start of the local (non-P2P) buffer
__host__ __device__ static inline
BufferSlices slice_sym_buffers(uint8_t* ipc_workspace_base,
                               uint8_t* local_base,
                               const uint32_t num_ranks,
                               const uint32_t num_experts,
                               const uint32_t num_max_tokens_per_rank,
                               const uint32_t num_topk,
                               const uint32_t hidden,
                               const uint32_t intermediate_hidden,
                               const uint32_t slot = 0,
                               const uint32_t fixed_ranks = 0) {
    HCUMegaMoeWorkspace workspace(ipc_workspace_base, num_ranks, num_experts,
                                   num_max_tokens_per_rank, num_topk, fixed_ranks);

    const DataLayout fp8_token_layout(hidden);
    const DataLayout bf16_token_layout(hidden * 2);
    const DataLayout fp8_intermediate_token_layout(intermediate_hidden);
    const DataLayout fp8_sf_layout(sizeof(float), false);
    const DataLayout input_topk_idx_layout(num_topk * sizeof(int64_t), false);
    const DataLayout input_topk_weights_layout(num_topk * sizeof(float), false);
    const DataLayout l1_topk_weights_layout(sizeof(float), false);
    const DataLayout l1_output_layout(2 * intermediate_hidden * 2, false);  // BF16 [2*ih] per token
    const DataLayout l2_output_layout(hidden * 2, false);  // BF16 [hidden] per token (HT L2 GEMM staging)
    const DataLayout fp8_intermediate_sf_blockwise_layout(sizeof(float) * (intermediate_hidden / 128), false);  // L2 blockwise SF

    const uint32_t num_max_pool_tokens = workspace.num_max_pool_blocks * kMinCandidateBlockM;

    // --- IPC (P2P) region: slice from ipc_workspace_base ---
    uint8_t* ipc_ptr = static_cast<uint8_t*>(workspace.get_end_ptr());

    Buffer input_token_buffer(fp8_token_layout, 1, num_max_tokens_per_rank, ipc_ptr);
    ipc_ptr = static_cast<uint8_t*>(input_token_buffer.get_end_ptr());
    Buffer input_sf_buffer(fp8_sf_layout, 1, num_max_tokens_per_rank, ipc_ptr);
    ipc_ptr = static_cast<uint8_t*>(input_sf_buffer.get_end_ptr());
    Buffer input_topk_idx_buffer(input_topk_idx_layout, 1, num_max_tokens_per_rank, ipc_ptr);
    ipc_ptr = static_cast<uint8_t*>(input_topk_idx_buffer.get_end_ptr());
    Buffer input_topk_weights_buffer(input_topk_weights_layout, 1, num_max_tokens_per_rank, ipc_ptr);
    ipc_ptr = static_cast<uint8_t*>(input_topk_weights_buffer.get_end_ptr());

    // Combine area (P2P — placed right after input area in IPC buffer)
    Buffer combine_token_buffer(bf16_token_layout, num_topk, num_max_tokens_per_rank, ipc_ptr);
    combine_token_buffer.base += slot * combine_token_buffer.get_num_bytes();

    // --- Local (non-P2P) region: slice from local_base ---
    uint8_t* lcl_ptr = local_base;

    Buffer l1_token_buffer(fp8_token_layout, 1, num_max_pool_tokens, lcl_ptr);
    lcl_ptr = static_cast<uint8_t*>(l1_token_buffer.get_end_ptr());
    Buffer l1_sf_buffer(fp8_sf_layout, 1, num_max_pool_tokens, lcl_ptr);
    lcl_ptr = static_cast<uint8_t*>(l1_sf_buffer.get_end_ptr());
    Buffer l1_topk_weights_buffer(l1_topk_weights_layout, 1, num_max_pool_tokens, lcl_ptr);
    lcl_ptr = static_cast<uint8_t*>(l1_topk_weights_buffer.get_end_ptr());

    Buffer l1_output_buffer(l1_output_layout, 1, num_max_pool_tokens, lcl_ptr);
    lcl_ptr = static_cast<uint8_t*>(l1_output_buffer.get_end_ptr());

    Buffer l2_token_buffer(fp8_intermediate_token_layout, 1, num_max_pool_tokens, lcl_ptr);
    lcl_ptr = static_cast<uint8_t*>(l2_token_buffer.get_end_ptr());
    Buffer l2_sf_buffer(fp8_intermediate_sf_blockwise_layout, 1, num_max_pool_tokens, lcl_ptr);
    lcl_ptr = static_cast<uint8_t*>(l2_sf_buffer.get_end_ptr());

    Buffer l2_output_buffer(l2_output_layout, 1, num_max_pool_tokens, lcl_ptr);

    return {
        input_token_buffer, input_sf_buffer,
        input_topk_idx_buffer, input_topk_weights_buffer,
        l1_token_buffer, l1_sf_buffer, l1_topk_weights_buffer,
        l1_output_buffer,
        l2_token_buffer, l2_sf_buffer,
        l2_output_buffer,
        combine_token_buffer
    };
}

// IPC header layout (before workspace):
//   [0] peer buffer ptrs:    num_ranks * sizeof(uint8_t*)
//   [align16] peer signal ptrs: num_ranks * sizeof(int*)
//   [align16] runtime_num_tokens: int32_t
//   [align16] workspace starts here
__host__ __device__ static inline
uint64_t ipc_header_bytes(const uint32_t num_ranks) {
    uint64_t offset = 0;
    offset += static_cast<uint64_t>(num_ranks) * sizeof(uint8_t*);  // peer buffer ptrs
    offset = align_u64(offset, 16);
    offset += static_cast<uint64_t>(num_ranks) * sizeof(int*);      // peer signal ptrs
    offset = align_u64(offset, 16);
    offset += sizeof(int32_t);                                       // runtime_num_tokens
    return align_u64(offset, 16);
}

// Total IPC buffer size = header + workspace + P2P data areas only
// (non-P2P areas are allocated separately via regular hipMalloc)
__host__ __device__ static inline
uint64_t get_total_ipc_buffer_bytes(
    const uint32_t num_ranks, const uint32_t num_experts,
    const uint32_t num_max_tokens_per_rank, const uint32_t num_topk,
    const uint32_t hidden, const uint32_t intermediate_hidden) {
    return ipc_header_bytes(num_ranks) +
           get_ipc_buffer_total_bytes(num_ranks, num_experts,
                                       num_max_tokens_per_rank, num_topk,
                                       hidden, intermediate_hidden);
}

// Get workspace base pointer from sym_buffer base (skip IPC header)
__host__ __device__ static inline
uint8_t* get_workspace_base(uint8_t* sym_buffer, const uint32_t num_ranks) {
    return sym_buffer + ipc_header_bytes(num_ranks);
}

// Get peer buffer pointer array from sym_buffer header
__host__ __device__ static inline
uint8_t** get_peer_buffer_ptrs(uint8_t* sym_buffer) {
    return reinterpret_cast<uint8_t**>(sym_buffer);
}

// Get peer signal pointer array from sym_buffer header
__host__ __device__ static inline
int** get_peer_signal_ptrs(uint8_t* sym_buffer, const uint32_t num_ranks) {
    uint64_t offset = static_cast<uint64_t>(num_ranks) * sizeof(uint8_t*);
    offset = align_u64(offset, 16);
    return reinterpret_cast<int**>(sym_buffer + offset);
}

// Get runtime_num_tokens pointer from sym_buffer header
__host__ __device__ static inline
int32_t* get_runtime_num_tokens_ptr(uint8_t* sym_buffer, const uint32_t num_ranks) {
    uint64_t offset = static_cast<uint64_t>(num_ranks) * sizeof(uint8_t*);
    offset = align_u64(offset, 16);
    offset += static_cast<uint64_t>(num_ranks) * sizeof(int*);
    offset = align_u64(offset, 16);
    return reinterpret_cast<int32_t*>(sym_buffer + offset);
}

// Symmetric buffer helper: map a local pointer to a remote rank's pointer
// via the IPC peer buffer pointer array.
struct SymBuffer {
    uint8_t** peer_buffer_ptrs;  // [num_ranks] from IPC header
    int rank_idx;
    int num_ranks;

    __device__ void* map(void* local_ptr, int dst_rank) const {
        const auto offset = static_cast<uint8_t*>(local_ptr) - peer_buffer_ptrs[rank_idx];
        return peer_buffer_ptrs[dst_rank] + offset;
    }
};

} // namespace deep_gemm::mega::wfp4a8
