// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Dynamic buffer layouts for gfx936 W4A8 MegaMoE prefill:
//   - 2-slot uncached P2P IPC/Fabric ring (slot = (epoch - 1) & 1)
//   - 2-slot combine P2P ring (uncached by default; optional cached IPC on single-node)
//   - 1 uncached P2P HangFixMailbox per rank (retired_epoch)
//   - 1 single-buffered local work buffer
//
// Supports dynamic topologies (EP=1..32, epr<=128, E<=1024, topk<=32,
// T_max<=131072) and combine_dtype modes (int8, fp8, bf16).

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace deep_gemm::mega::w4a8_gfx936 {

static constexpr int kMaxRanks   = 32;
static constexpr int kMaxEPR     = 128;
static constexpr int kMaxETot    = 1024;
static constexpr int kMaxTopk    = 32;
static constexpr int kBarrierTag = 1024;

// Bit-packing for send_packed and l1_meta (uint32_t):
//   bits [0..4]   : dst_k   in [0, 31]     (supports topk in [1, 32])
//   bits [5..21]  : dst_tok in [0, 131071] (supports t_max <= 131072)
//   bits [22..31] : dst_r   in [0, 1023]   (supports kMaxRanks = 32)
static constexpr uint32_t kMetaKMask     = 31u;
static constexpr uint32_t kMetaTokShift  = 5u;
static constexpr uint32_t kMetaTokMask   = 0x1ffffu;
static constexpr uint32_t kMetaRankShift = 22u;

__host__ __device__ static inline uint64_t align256_u64(uint64_t v) {
    return (v + 255ull) & ~255ull;
}

__host__ __device__ static inline uint32_t get_gfx936_max_pool_tokens(
    uint32_t num_ranks,
    uint32_t num_max_tokens_per_rank,
    uint32_t num_topk,
    uint32_t num_experts_per_rank)
{
    const uint32_t max_recv = num_ranks * num_max_tokens_per_rank;
    const uint32_t eff_topk = num_topk < num_experts_per_rank ? num_topk : num_experts_per_rank;
    const uint32_t raw = max_recv * eff_topk + num_experts_per_rank * 127u;
    const uint32_t aligned = ((raw + 127u) / 128u) * 128u;
    return aligned < 128u ? 128u : aligned;
}

struct alignas(256) HangFixMailbox {
    uint64_t retired_epoch;
    uint64_t pad[31];
};

enum HfWord : int {
    HF_ENTRY_ID    = 0,
    HF_P1_READY    = 1,
    HF_SP_TICKET   = 2,
    HF_SP_DONE     = 3,
    HF_PULL_READY  = 4,
    HF_PULL_TICKET = 5,
    HF_TOT_BLKS    = 6,
    HF_RECV_TOT    = 7,
    HF_SC_ENTRY    = 8,
    HF_SC_TICKET   = 9,
    HF_SC_DONE     = 10,
    HF_K3_EXITED   = 11,
};

// Offsets inside each Uncached P2P IPC/Fabric slot (identical on all ranks)
struct UncachedIpcOffsets {
    uint64_t off_signals;       // int32_t[8 * kMaxRanks]
    uint64_t off_recv_src_off;  // uint32_t[num_ranks * epr]
    uint64_t off_recv_cnt;      // uint32_t[num_ranks * epr]
    uint64_t off_send_packed;   // uint32_t[T_max * topk]
    uint64_t off_in_sf;         // float[T_max] (plain fp32 mirror for SymmBuffer.x_sf)
    uint64_t off_in_i8;         // int8_t[T_max * H]
    uint64_t off_in_topk_idx;   // int64_t[T_max * topk]
    uint64_t off_in_topk_w;     // float[T_max * topk]
    uint64_t off_in_sfrsum;     // uint64_t[T_max]: lo32=float sf, hi32=int32_t row_sum_A
    uint64_t total_bytes;

    __host__ __device__ static inline UncachedIpcOffsets compute(
        uint32_t num_ranks, uint32_t epr, uint32_t t_max, uint32_t topk, uint32_t hidden)
    {
        UncachedIpcOffsets o{};
        const uint64_t etot = uint64_t(num_ranks) * uint64_t(epr);
        uint64_t cur = 0;
        o.off_signals = cur;
        cur = align256_u64(cur + uint64_t(8 * kMaxRanks) * sizeof(int32_t));
        o.off_recv_src_off = cur;
        cur = align256_u64(cur + etot * sizeof(uint32_t));
        o.off_recv_cnt = cur;
        cur = align256_u64(cur + etot * sizeof(uint32_t));
        o.off_send_packed = cur;
        cur = align256_u64(cur + uint64_t(t_max) * topk * sizeof(uint32_t));
        o.off_in_sf = cur;
        cur = align256_u64(cur + uint64_t(t_max) * sizeof(float));
        o.off_in_i8 = cur;
        cur = align256_u64(cur + uint64_t(t_max) * hidden * sizeof(int8_t));
        o.off_in_topk_idx = cur;
        cur = align256_u64(cur + uint64_t(t_max) * topk * sizeof(int64_t));
        o.off_in_topk_w = cur;
        cur = align256_u64(cur + uint64_t(t_max) * topk * sizeof(float));
        o.off_in_sfrsum = cur;
        cur = align256_u64(cur + uint64_t(t_max) * sizeof(uint64_t));
        o.total_bytes = cur;
        return o;
    }
};

// Combine payload format selected by the frontend `combine_dtype` argument.
enum class CombineDtype : int {
    Int8 = 0,
    Fp8  = 1,
    Bf16 = 2,
};

// Offsets inside each Combine P2P slot (identical on all ranks)
struct CombineIpcOffsets {
    uint64_t off_comb_data; // int8/fp8: int8_t[T_max * topk * H]; bf16: uint16_t[T_max * topk * H]
    uint64_t off_comb_sc;   // float[T_max * topk * (H / 256)]; unused by bf16
    uint64_t total_bytes;

    __host__ __device__ static inline CombineIpcOffsets compute(
        uint32_t t_max, uint32_t topk, uint32_t hidden,
        CombineDtype dtype = CombineDtype::Int8)
    {
        CombineIpcOffsets o{};
        const uint64_t n_blk_l2 = hidden / 256u;
        const uint64_t elem_bytes = (dtype == CombineDtype::Bf16) ? sizeof(uint16_t) : sizeof(int8_t);
        uint64_t cur = 0;
        o.off_comb_data = cur;
        cur = align256_u64(cur + uint64_t(t_max) * topk * hidden * elem_bytes);
        o.off_comb_sc = cur;
        if (dtype != CombineDtype::Bf16) {
            cur = align256_u64(cur + uint64_t(t_max) * topk * n_blk_l2 * sizeof(float));
        }
        o.total_bytes = cur;
        return o;
    }
};

// Fixed-size header placed at offset 0 of the single-buffered local work buffer.
struct alignas(256) LocalWorkHeader {
    uint32_t send_cnt[kMaxETot];
    uint32_t send_off[kMaxETot + 1];
    uint32_t send_cur[kMaxETot];
    alignas(64) int32_t  exp_cnt[kMaxEPR];
    alignas(64) int32_t  exp_row128[kMaxEPR];
    alignas(64) int32_t  exp_blk_pref[kMaxEPR + 1];
    alignas(64) int32_t  exp_tok_pref[kMaxEPR + 1];
    alignas(128) uint32_t hf_words[16];
    alignas(128) uint32_t ticket_l1;
    alignas(128) uint32_t ticket_l2;
    alignas(128) uint32_t req_tail;
    alignas(128) uint32_t req_head;
    // Dynamic pool pointers (populated once at init from local_base)
    uint32_t* blk_arrived;    // [max_blks]
    uint32_t* l1_done;        // [max_blks]
    uint32_t* req_q;          // [max_blks]
    uint32_t* l1_meta;        // [max_pool]
    float*    l1_tok_sf;      // [max_pool]
    int8_t*   l1_tok_i8;      // [max_pool * H]
    int8_t*   q_buf;          // [max_pool * IH]
    float*    qs_grp;         // [max_pool * (IH / 384)]
    float*    qs_chwise;      // [max_pool]
    float*    local_comb_sc;  // [max_pool * (H / 256)]
    uint32_t  max_blks;
    uint32_t  max_pool;
    // Device-managed 2-slot P2P ring table
    uint64_t               device_epoch;
    uint8_t*               slot_my_u[2];
    uint8_t* const*        slot_peers_u[2];
    uint8_t* const*        slot_peers_c[2];
    const uint8_t*         slot_my_c[2];
    HangFixMailbox* const* peers_mb;
    HangFixMailbox*        my_mb;
    uint64_t*              l1_tok_sfrsum; // [max_pool]: lo32=float sf, hi32=int32_t rsum_A
    uint64_t*              qs_sfrsum;     // [max_pool]: lo32=float qs, hi32=int32_t rsum_Q
};

static_assert(sizeof(LocalWorkHeader) == 15360,
              "LocalWorkHeader tail pointers must preserve 15360 B aligned header size");

struct LocalWorkOffsets {
    uint64_t off_blk_arrived;
    uint64_t off_l1_done;
    uint64_t off_req_q;
    uint64_t off_l1_meta;
    uint64_t off_l1_tok_sf;
    uint64_t off_l1_tok_i8;
    uint64_t off_q_buf;
    uint64_t off_qs_grp;
    uint64_t off_qs_chwise;
    uint64_t off_local_comb_sc;
    uint64_t off_l1_tok_sfrsum;
    uint64_t off_qs_sfrsum;
    uint64_t total_bytes;
    uint32_t max_pool;
    uint32_t max_blks;

    __host__ __device__ static inline LocalWorkOffsets compute(
        uint32_t num_ranks, uint32_t epr, uint32_t t_max,
        uint32_t topk, uint32_t hidden, uint32_t ih)
    {
        LocalWorkOffsets o{};
        o.max_pool = get_gfx936_max_pool_tokens(num_ranks, t_max, topk, epr);
        o.max_blks = o.max_pool / 128u;
        const uint64_t n_grp_l1 = ih / 384u;
        const uint64_t n_blk_l2 = hidden / 256u;
        uint64_t cur = align256_u64(sizeof(LocalWorkHeader));
        o.off_blk_arrived = cur;
        cur = align256_u64(cur + uint64_t(o.max_blks) * sizeof(uint32_t));
        o.off_l1_done = cur;
        cur = align256_u64(cur + uint64_t(o.max_blks) * sizeof(uint32_t));
        o.off_req_q = cur;
        cur = align256_u64(cur + uint64_t(o.max_blks) * sizeof(uint32_t));
        o.off_l1_meta = cur;
        cur = align256_u64(cur + uint64_t(o.max_pool) * sizeof(uint32_t));
        o.off_l1_tok_sf = cur;
        cur = align256_u64(cur + uint64_t(o.max_pool) * sizeof(float));
        o.off_l1_tok_i8 = cur;
        cur = align256_u64(cur + uint64_t(o.max_pool) * hidden * sizeof(int8_t));
        o.off_q_buf = cur;
        cur = align256_u64(cur + uint64_t(o.max_pool) * ih * sizeof(int8_t));
        o.off_qs_grp = cur;
        cur = align256_u64(cur + uint64_t(o.max_pool) * n_grp_l1 * sizeof(float));
        o.off_qs_chwise = cur;
        cur = align256_u64(cur + uint64_t(o.max_pool) * sizeof(float));
        o.off_local_comb_sc = cur;
        cur = align256_u64(cur + uint64_t(o.max_pool) * n_blk_l2 * sizeof(float));
        o.off_l1_tok_sfrsum = cur;
        cur = align256_u64(cur + uint64_t(o.max_pool) * sizeof(uint64_t));
        o.off_qs_sfrsum = cur;
        cur = align256_u64(cur + uint64_t(o.max_pool) * sizeof(uint64_t));
        o.total_bytes = cur;
        return o;
    }
};

}  // namespace deep_gemm::mega::w4a8_gfx936
