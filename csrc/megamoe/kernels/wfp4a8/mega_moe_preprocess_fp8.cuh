// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <ATen/cuda/CUDAContext.h>

#include "params_wfp4a8.h"
#include "hipc/fp4_decode.cuh"

namespace deep_gemm::mega::wfp4a8 {

__device__ static inline float bf16_bits_to_float(const uint16_t x) {
#if defined(__gfx938__)
    return __builtin_hcu_cvt_f32_bf16(x, false, 0, false);
#else
    return __uint_as_float(static_cast<uint32_t>(x) << 16);
#endif
}

__device__ static inline float wave_shuffle_down_float(const float value, const int lane_delta) {
    const int32_t remote = __builtin_amdgcn_ds_bpermute(
        (__lane_id() + lane_delta) << 2,
        __builtin_bit_cast(int32_t, value));
    return __builtin_bit_cast(float, remote);
}

__device__ static inline float wave_broadcast_lane0_float(const float value) {
    const int32_t lane0 = __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int32_t, value));
    return __builtin_bit_cast(float, lane0);
}

__device__ static inline float wave_reduce_max_64(float value) {
#pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1)
        value = fmaxf(value, wave_shuffle_down_float(value, offset));
    return wave_broadcast_lane0_float(value);
}

template <bool TopkIdxI64, bool TopkWeightsBf16>
__device__ static inline void stage_topk_route(
    const void* __restrict__ topk_idx,
    const void* __restrict__ topk_weights,
    int64_t* __restrict__ out_topk_idx,
    float* __restrict__ out_topk_weights,
    const int64_t route_offset) {
    if constexpr (TopkIdxI64) {
        out_topk_idx[route_offset] = static_cast<const int64_t*>(topk_idx)[route_offset];
    } else {
        out_topk_idx[route_offset] =
            static_cast<int64_t>(static_cast<const int32_t*>(topk_idx)[route_offset]);
    }
    if constexpr (TopkWeightsBf16) {
        out_topk_weights[route_offset] =
            bf16_bits_to_float(static_cast<const uint16_t*>(topk_weights)[route_offset]);
    } else {
        out_topk_weights[route_offset] = static_cast<const float*>(topk_weights)[route_offset];
    }
}

// ============================================================================
// FP8 E4M3 preprocess for WFP4A8 MegaMoE: bf16 -> fp8 E4M3 per-token quant +
// topk copy directly into the W4A8/WFP4A8 symmetric buffer.
// ============================================================================
template <int Threads, bool TopkIdxI64, bool TopkWeightsBf16, bool kFixedHidden = false, bool matrix_order = false>
__global__ __launch_bounds__(Threads)
void mega_moe_preprocess_fp8_kernel(
    const uint16_t* __restrict__ x_bf16,
    const void* __restrict__ topk_idx,
    const void* __restrict__ topk_weights,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    int64_t* __restrict__ out_topk_idx,
    float* __restrict__ out_topk_weights,
    const int rows,
    const int hidden,
    const int topk) {
    __shared__ float wave_maxes[Threads / 64];
    __shared__ float row_scale;

    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows)
        return;

    const int tid = static_cast<int>(threadIdx.x);
    const int64_t x_row_offset = static_cast<int64_t>(row) * (kFixedHidden ? 5120 : hidden);
    const int64_t topk_row_offset = static_cast<int64_t>(row) * topk;

    for (int64_t k = tid; k < topk; k += Threads) {
        const int64_t route_offset = topk_row_offset + k;
        stage_topk_route<TopkIdxI64, TopkWeightsBf16>(
            topk_idx, topk_weights, out_topk_idx, out_topk_weights, route_offset);
    }

    float local_max = 0.0f;
    auto include_amax = [&](uint64_t packed, uint64_t packed_hi) {
        const float x0 = fabsf(bf16_bits_to_float(static_cast<uint16_t>(packed)));
        const float x1 = fabsf(bf16_bits_to_float(static_cast<uint16_t>(packed >> 16)));
        const float x2 = fabsf(bf16_bits_to_float(static_cast<uint16_t>(packed >> 32)));
        const float x3 = fabsf(bf16_bits_to_float(static_cast<uint16_t>(packed >> 48)));
        const float x4 = fabsf(bf16_bits_to_float(static_cast<uint16_t>(packed_hi)));
        const float x5 = fabsf(bf16_bits_to_float(static_cast<uint16_t>(packed_hi >> 16)));
        const float x6 = fabsf(bf16_bits_to_float(static_cast<uint16_t>(packed_hi >> 32)));
        const float x7 = fabsf(bf16_bits_to_float(static_cast<uint16_t>(packed_hi >> 48)));
        local_max = fmaxf(local_max,
                          fmaxf(fmaxf(fmaxf(x0, x1), fmaxf(x2, x3)),
                                fmaxf(fmaxf(x4, x5), fmaxf(x6, x7))));
    };

    struct alignas(16) Bf16Vector {
        uint64_t lo, hi;
    };
    // K8 output keeps five vectors per thread for the two-wave row.
    // The default layout retains its original two vectors per thread.
    constexpr int Steps = kFixedHidden ? 5120 / (Threads * 8) : 2;
    Bf16Vector saved[Steps];
    if constexpr (kFixedHidden) {
        static_assert(Threads * Steps * 8 == 5120, "Fixed preprocess must tile the row");
        #pragma unroll
        for (int step = 0; step < Steps; ++step) {
            const int col = (tid + step * Threads) * 8;
            saved[step] = *reinterpret_cast<const Bf16Vector*>(x_bf16 + x_row_offset + col);
        }
        if constexpr (!matrix_order) {
            asm volatile("" : "+v"(saved[0].lo), "+v"(saved[0].hi),
                               "+v"(saved[1].lo), "+v"(saved[1].hi) :: "memory");
        }
        #pragma unroll
        for (int step = 0; step < Steps; ++step)
            include_amax(saved[step].lo, saved[step].hi);
    } else {
        for (int col = tid * 8; col < hidden; col += Threads * 8) {
            const auto* input = reinterpret_cast<const uint64_t*>(x_bf16 + x_row_offset + col);
            include_amax(input[0], input[1]);
        }
    }

    const float wave_max = wave_reduce_max_64(local_max);
    if ((tid & 63) == 0)
        wave_maxes[tid >> 6] = wave_max;
    __syncthreads();

    float inv_scale;
    if constexpr (kFixedHidden && matrix_order) {
        // Both waves see both maxima after the barrier. Computing the
        // same rounded scale per wave saves the second CTA barrier.
        float peak = 0.f;
        #pragma unroll
        for (int i = 0; i < Threads / 64; ++i)
            peak = fmaxf(peak, wave_maxes[i]);
        float scale = fmaxf(peak, 1.0e-4f) / 448.0f;
        // Keep the scale written to memory and the reciprocal consistent.
        asm volatile("" : "+v"(scale));
        if (tid == 0) out_scale[row] = scale;
        inv_scale = 1.f / scale;
    } else {
        float block_max = tid < (Threads / 64) ? wave_maxes[tid] : 0.0f;
        if (tid < 64)
            block_max = wave_reduce_max_64(block_max);
        if (tid == 0) {
            row_scale = fmaxf(block_max, 1.0e-4f) / 448.0f;
            out_scale[row] = row_scale;
        }
        __syncthreads();

        inv_scale = 1.0f / row_scale;
    }
    auto write_fp8 = [&](int col, uint64_t packed, uint64_t packed_hi) {
        const float x0 = bf16_bits_to_float(static_cast<uint16_t>(packed)) * inv_scale;
        const float x1 = bf16_bits_to_float(static_cast<uint16_t>(packed >> 16)) * inv_scale;
        const float x2 = bf16_bits_to_float(static_cast<uint16_t>(packed >> 32)) * inv_scale;
        const float x3 = bf16_bits_to_float(static_cast<uint16_t>(packed >> 48)) * inv_scale;
        const float x4 = bf16_bits_to_float(static_cast<uint16_t>(packed_hi)) * inv_scale;
        const float x5 = bf16_bits_to_float(static_cast<uint16_t>(packed_hi >> 16)) * inv_scale;
        const float x6 = bf16_bits_to_float(static_cast<uint16_t>(packed_hi >> 32)) * inv_scale;
        const float x7 = bf16_bits_to_float(static_cast<uint16_t>(packed_hi >> 48)) * inv_scale;
        uint32_t* out_vec = reinterpret_cast<uint32_t*>(out_fp8 + x_row_offset + (matrix_order ? w8::matrix_column(col) : col));
        out_vec[0] = wfp4a8::wfp4a8_pack4_fp8(x0, x1, x2, x3);
        out_vec[1] = wfp4a8::wfp4a8_pack4_fp8(x4, x5, x6, x7);
    };
    if constexpr (kFixedHidden) {
        #pragma unroll
        for (int step = 0; step < Steps; ++step)
            write_fp8((tid + step * Threads) * 8, saved[step].lo, saved[step].hi);
    } else {
        for (int col = tid * 8; col < hidden; col += Threads * 8) {
            const auto* input = reinterpret_cast<const uint64_t*>(x_bf16 + x_row_offset + col);
            write_fp8(col, input[0], input[1]);
        }
    }
}

__device__ __forceinline__ uint32_t packed_max_bf16_bits(uint32_t a, uint32_t b) {
    uint32_t maximum;
    asm("v_pk_max_u16 %0, %1, %2" : "=v"(maximum) : "v"(a), "v"(b));
    return maximum;
}

// A wave reads and retains one token. Maximum finite BF16 magnitude is ordered
// by the sign-cleared encoding, so the common path converts only its maximum.
template <int Threads, bool TopkIdxI64, bool TopkWeightsBf16, bool matrix_order = false>
__global__ __launch_bounds__(Threads)
void mega_moe_preprocess_fp8_wave(
    const uint16_t* __restrict__ input, const void* __restrict__ topk_idx,
    const void* __restrict__ topk_weights, uint8_t* __restrict__ output,
    float* __restrict__ out_scale, int64_t* __restrict__ out_topk_idx,
    float* __restrict__ out_topk_weights, int rows, int topk) {
    constexpr int Hidden = 5120;
    constexpr int Steps = Hidden / (64 * 8);
    const int row = blockIdx.x * (Threads / 64) + threadIdx.x / 64;
    if (row >= rows)
        return;
    const int lane = threadIdx.x % 64;
    const int64_t row_base = static_cast<int64_t>(row) * Hidden;
    if (lane < topk) {
        stage_topk_route<TopkIdxI64, TopkWeightsBf16>(topk_idx, topk_weights,
            out_topk_idx, out_topk_weights, static_cast<int64_t>(row) * topk + lane);
    }

    uint4 data[Steps];
    auto load = [&](int step) {
        const int column = (step * 64 + lane) * 8;
        return *reinterpret_cast<const uint4*>(input + row_base + column);
    };
    if constexpr (matrix_order) {
        // Keep the ten independent BF16 reads in flight together.
        #pragma unroll
        for (int step = 0; step < Steps; ++step)
            data[step] = load(step);
        __builtin_amdgcn_sched_barrier(0);
    }

    uint32_t maximum = 0;
    constexpr uint32_t Mask = 0x7fff7fffu;
    #pragma unroll
    for (int step = 0; step < Steps; ++step) {
        if constexpr (!matrix_order)
            data[step] = load(step);
        const auto x = data[step];
        const auto lo = packed_max_bf16_bits(x.x & Mask, x.y & Mask);
        const auto hi = packed_max_bf16_bits(x.z & Mask, x.w & Mask);
        maximum = packed_max_bf16_bits(maximum, packed_max_bf16_bits(lo, hi));
    }

    const uint32_t bits = max(maximum & 0xffffu, maximum >> 16);
    float local_max = bf16_bits_to_float(static_cast<uint16_t>(bits));
    if (bits > 0x7f80u) {
        // Retain fmaxf semantics for NaNs as well as finite inputs.
        local_max = 0.f;
        #pragma unroll
        for (int step = 0; step < Steps; ++step) {
            const auto x = data[step];
            const uint32_t pairs[4] = {x.x, x.y, x.z, x.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                local_max = fmaxf(local_max, fabsf(bf16_bits_to_float(static_cast<uint16_t>(pairs[i]))));
                local_max = fmaxf(local_max, fabsf(bf16_bits_to_float(static_cast<uint16_t>(pairs[i] >> 16))));
            }
        }
    }

    float scale = fmaxf(wave_reduce_max_64(local_max), 1.e-4f) / 448.f;
    // Consume the same rounded scale that the CTA path reads back from LDS.
    asm volatile("" : "+v"(scale));
    if (lane == 0)
        out_scale[row] = scale;
    const float inverse = 1.f / scale;
    auto quantize_pack = [inverse](uint32_t lo, uint32_t hi) {
        const float x0 = bf16_bits_to_float(static_cast<uint16_t>(lo)) * inverse;
        const float x1 = bf16_bits_to_float(static_cast<uint16_t>(lo >> 16)) * inverse;
        const float x2 = bf16_bits_to_float(static_cast<uint16_t>(hi)) * inverse;
        const float x3 = bf16_bits_to_float(static_cast<uint16_t>(hi >> 16)) * inverse;
        return wfp4a8_pack4_fp8(x0, x1, x2, x3);
    };
    #pragma unroll
    for (int step = 0; step < Steps; ++step) {
        const auto x = data[step];
        const int column = (step * 64 + lane) * 8;
        auto* destination = reinterpret_cast<uint2*>(output + row_base + (matrix_order ? w8::matrix_column(column) : column));
        *destination = {quantize_pack(x.x, x.y), quantize_pack(x.z, x.w)};
    }
}

template <bool matrix_order>
static inline void launch_mega_moe_preprocess_fp8(
    const void* x_bf16,
    const void* topk_idx,
    const void* topk_weights,
    void* out_fp8,
    float* out_scale,
    int64_t* out_topk_idx,
    float* out_topk_weights,
    const int rows,
    const int hidden,
    const int topk,
    const bool topk_idx_i64,
    const bool topk_weights_bf16) {
    constexpr int kThreads = 256;
    constexpr int kFixedThreads = matrix_order ? 128 : 320;
    const bool use_fixed = hidden == 5120 && (reinterpret_cast<uintptr_t>(x_bf16) % 16 == 0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const dim3 grid(std::max(1, rows));
    const dim3 block(use_fixed ? kFixedThreads : kThreads);

#define LAUNCH_PREPROCESS_FP8(THREADS, FIXED_HIDDEN, TOPK_I64, TOPK_W_BF16) \
    do { \
        hipLaunchKernelGGL( \
            (mega_moe_preprocess_fp8_kernel<THREADS, TOPK_I64, TOPK_W_BF16, FIXED_HIDDEN, matrix_order>), \
            grid, block, 0, stream, \
            static_cast<const uint16_t*>(x_bf16), \
            topk_idx, topk_weights, \
            static_cast<uint8_t*>(out_fp8), \
            out_scale, out_topk_idx, out_topk_weights, \
            rows, hidden, topk); \
    } while (0)

#define LAUNCH_PREPROCESS_FP8_TOPK(TOPK_I64, TOPK_W_BF16) \
    do { \
        if (use_fixed && rows >= 8192 && topk == 6) { \
            constexpr int WaveThreads = 128; \
            const dim3 wave_grid(std::max(1, (rows + 1) / 2)); \
            hipLaunchKernelGGL((mega_moe_preprocess_fp8_wave<WaveThreads, TOPK_I64, TOPK_W_BF16, matrix_order>), \
                wave_grid, dim3(WaveThreads), 0, stream, static_cast<const uint16_t*>(x_bf16), \
                topk_idx, topk_weights, static_cast<uint8_t*>(out_fp8), out_scale, \
                out_topk_idx, out_topk_weights, rows, topk); \
        } else if (use_fixed) { \
            LAUNCH_PREPROCESS_FP8(kFixedThreads, true, TOPK_I64, TOPK_W_BF16); \
        } else { \
            LAUNCH_PREPROCESS_FP8(kThreads, false, TOPK_I64, TOPK_W_BF16); \
        } \
    } while (0)

    if (topk_idx_i64) {
        if (topk_weights_bf16) {
            LAUNCH_PREPROCESS_FP8_TOPK(true, true);
        } else {
            LAUNCH_PREPROCESS_FP8_TOPK(true, false);
        }
    } else {
        if (topk_weights_bf16) {
            LAUNCH_PREPROCESS_FP8_TOPK(false, true);
        } else {
            LAUNCH_PREPROCESS_FP8_TOPK(false, false);
        }
    }
#undef LAUNCH_PREPROCESS_FP8_TOPK
#undef LAUNCH_PREPROCESS_FP8
}

}  // namespace deep_gemm::mega::wfp4a8
