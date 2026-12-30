// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Warp-level reduction primitives for HCU gfx938 (64-lane wavefront).
// Ported from V1 csrc/kernels/utils.cuh warp_reduce family
// (implementation identical to DeepEP utils.cuh — __shfl_xor butterfly).

#include <hip/hip_runtime.h>

namespace deep_gemm::mega::wfp4a8 {

static constexpr uint64_t kFullWarpMask = ~0ull;

template <typename T>
__device__ __forceinline__ T shfl_xor(const T val, int laneMask, int width = kWarpSize) {
    return __shfl_xor(val, laneMask, width);
}

template <typename T>
__device__ __forceinline__ T shfl_sync(const T val, int srcLane = 0, int width = kWarpSize) {
    return __shfl(val, srcLane, width);
}

__device__ __forceinline__ int any_sync(uint64_t mask, int predicate) {
    uint64_t bits = __ballot(predicate);
    return (bits & mask) > 0;
}

__device__ __forceinline__ int all_sync(uint64_t mask, int predicate) {
    uint64_t bits = __ballot(predicate);
    return (~bits & mask) == 0;
}

__device__ __forceinline__ void syncwarp() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

__device__ __forceinline__ int lane_id() {
    return __builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0));
}

// Reduction operators
template <typename T>
struct ReduceSum {
    __device__ T operator()(T a, T b) const { return a + b; }
};
template <typename T>
struct ReduceMax {
    __device__ T operator()(T a, T b) const { return a > b ? a : b; }
};
template <typename T>
struct ReduceMin {
    __device__ T operator()(T a, T b) const { return a < b ? a : b; }
};

// gfx938 DS_SWIZZLE exchanges lanes within each half wave using an
// immediate mask. Only the final distance of 32 needs a VGPR address.
template <int Distance, typename T>
__device__ __forceinline__ T wave_xor(T value) {
    if constexpr (sizeof(T) != 4) {
        return shfl_xor(value, Distance);
    } else if constexpr (Distance < 32) {
        constexpr int mask = 31 | (Distance << 10);
        return __builtin_bit_cast(T, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, value), mask));
    } else {
        static_assert(Distance == 32);
        uint32_t tid = threadIdx.x;
        asm volatile("" : "+v"(tid));
        const uint32_t addr = ((tid & 63u) ^ 32u) * 4u;
        return __builtin_bit_cast(T, __builtin_amdgcn_ds_bpermute(addr, __builtin_bit_cast(int, value)));
    }
}

template <typename T, typename Op>
__device__ __forceinline__ T warp_reduce(T value, Op op) {
    value = op(value, wave_xor<1>(value));
    value = op(value, wave_xor<2>(value));
    value = op(value, wave_xor<4>(value));
    value = op(value, wave_xor<8>(value));
    value = op(value, wave_xor<16>(value));
    value = op(value, wave_xor<32>(value));
    return value;
}

template <typename T>
__device__ __forceinline__ T warp_reduce_sum(T value) {
    return warp_reduce<T>(value, ReduceSum<T>{});
}

template <typename T>
__device__ __forceinline__ T warp_reduce_max(T value) {
    return warp_reduce<T>(value, ReduceMax<T>{});
}

template <typename T>
__device__ __forceinline__ T warp_reduce_min(T value) {
    return warp_reduce<T>(value, ReduceMin<T>{});
}

// Broadcast from lane 0
template <typename T>
__device__ __forceinline__ T broadcast_lane0(T value) {
    int32_t v = __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int32_t, value));
    return __builtin_bit_cast(T, v);
}

// Find n-th set bit in mask (like CUDA __fns)
// Returns the lane index of the (n+1)-th set bit in mask, starting from start_lane.
__device__ __forceinline__ int fns(uint32_t mask, int start_lane, int n) {
    // HCU doesn't have a direct __fns equivalent; emulate with ballot + popc
    // Find the n-th set bit at or after start_lane
    uint32_t shifted = mask >> start_lane;
    for (int i = 0; i < n; ++i) {
        if (shifted == 0) return -1;
        shifted &= (shifted - 1);  // clear lowest set bit
    }
    if (shifted == 0) return -1;
    int pos = __ffs(shifted) - 1;
    return pos + start_lane;
}

} // namespace deep_gemm::mega::wfp4a8
