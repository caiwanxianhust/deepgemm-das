// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once
#include <cstdint>
#include "params_wfp4a8.h"

namespace deep_gemm::mega::wfp4a8 {
// Pull publishes physical M64 rows via l1_arrival. L1 sets one l2_mask
// bit per group. Generic FP8 also counts completed L2 panels in its upper
// half: the last producer quantizes the full row. Other paths use all bits.
inline constexpr uint32_t kL2PanelShift = 32;
inline constexpr uint64_t kL2PanelIncrement = uint64_t{1} << kL2PanelShift;
inline constexpr uint64_t kL1ReadyBits = kL2PanelIncrement - 1;

// Per-launch, GPU-local state. No phase counts CTA arrivals: a single
// resident CTA may finish all work. Only retirement counts exits.
struct Wfp4a8Progress {
    uint32_t entry_id;
    // The first admitted CTA observes all shards, crosses the rank barrier
    // and publishes pull_ready once peer counts are safe to consume.
    uint32_t dispatch_next, dispatch_done;
    uint32_t pull_ready, pull_next[2];
    // After all L2 writes the second rank barrier releases Combine.
    // Only the last exit retires the epoch and allows slot reuse.
    uint32_t l2_done;
    uint32_t combine_ready, combine_next;
    uint32_t exited;
    // Completed L2 tiles, peer readiness and token queue for the first N segment.
    uint32_t front_done, front_ready, front_next;
};
static_assert(16 + sizeof(Wfp4a8Progress) <= 128, "keep local buffer offsets unchanged");

// Only this GPU accesses these fields. Peer-visible workspace offsets stay
// fixed; the BM64 control arrays are appended to regular hipMalloc memory.
struct W4A8LocalControl {
    uint8_t* base;
    uint32_t blocks;
    __host__ __device__ W4A8LocalControl(void* ptr,uint32_t n)
        : base(static_cast<uint8_t*>(ptr)),blocks(n) {}
    __host__ __device__ static uint64_t mask_offset(uint32_t n) {
        return align_u64(uint64_t(n)*sizeof(uint32_t),128);
    }
    __host__ __device__ static uint64_t ticket_offset(uint32_t n) {
        return align_u64(mask_offset(n)+uint64_t(n)*sizeof(uint64_t),128);
    }
    __host__ __device__ static uint64_t num_bytes(uint32_t n) {
        return align_u64(ticket_offset(n) + 16 + sizeof(Wfp4a8Progress),256);
    }
    __host__ __device__ uint32_t* l1_arrival(uint32_t i=0) const {
        return reinterpret_cast<uint32_t*>(base)+i;
    }
    __host__ __device__ uint64_t* l2_mask(uint32_t i=0) const {
        return reinterpret_cast<uint64_t*>(base+mask_offset(blocks))+i;
    }
    __host__ __device__ uint32_t* l2_ticket() const {
        return reinterpret_cast<uint32_t*>(base+ticket_offset(blocks));
    }
    __host__ __device__ uint32_t* l1_ticket() const { return l2_ticket()+2; }
    __host__ __device__ Wfp4a8Progress* progress() const {
        return reinterpret_cast<Wfp4a8Progress*>(l2_ticket() + 4);
    }
};
} // namespace deep_gemm::mega::wfp4a8
