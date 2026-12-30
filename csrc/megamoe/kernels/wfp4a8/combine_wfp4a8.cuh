// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "buffer_layout_wfp4a8.cuh"
#include "kernel_traits_wfp4a8.cuh"

namespace deep_gemm::mega::wfp4a8 {

// FP8 uses one scale per row. Each INT8 group is exactly one wave
// of four adjacent values per lane, so the whole group fits in registers.
template <CombineType C>
__device__ inline void quantize_return(const hip_bfloat16* in, uint8_t* out, float* sf, int length) {
    const int lane = threadIdx.x % kWarpSize;
    float peak = 1.e-10f;
    vec<float, 4> values{};
    if constexpr (C == CombineType::Int8) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            values[j] = float(in[4 * lane + j]);
            peak = fmaxf(peak, fabsf(values[j]));
        }
    } else {
        for (int i = lane; i < length; i += kWarpSize)
            peak = fmaxf(peak, fabsf(float(in[i])));
    }
    #pragma unroll
    for (int step = 32; step; step >>= 1) peak = fmaxf(peak, __shfl_xor(peak, step));
    const float scale = peak / (C == CombineType::Int8 ? 127.f : 448.f);
    if (!lane) *sf = scale;
    if constexpr (C == CombineType::Int8) {
        vec<int8_t, 4> packed;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            packed[j] = int8_t(rintf(values[j] / scale));
        reinterpret_cast<vec<int8_t, 4>*>(out)[lane] = packed;
    } else {
        for (int i = lane * 4; i < length; i += 4 * kWarpSize)
            *reinterpret_cast<uint32_t*>(out + i) = wfp4a8_pack4_fp8(
                float(in[i]) / scale, float(in[i + 1]) / scale, float(in[i + 2]) / scale, float(in[i + 3]) / scale);
    }
}

// One wave per source token. Empty routes have no producer, so skip
// them before reading either data or scales from a reused IPC slot.
template <CombineType C>
__device__ inline void combine_dynamic(hip_bfloat16* output, const Buffer& rows,
                                       const int64_t* ids, const float* weights, uint32_t token,
                                       uint32_t experts, Wfp4a8PrefillShape shape) {
    const uint32_t lane = threadIdx.x % kWarpSize;
    for (uint32_t col = 4 * lane; col < shape.hidden; col += 4 * kWarpSize) {
        vec<float, 4> sum{};
        for (uint32_t k = 0; k < shape.topk; ++k) {
            if (uint64_t(ids[k]) >= experts) continue;
            const auto* slot = rows.get_data_buffer<uint8_t>(token, k);
            const auto* sf = reinterpret_cast<const float*>(slot + shape.hidden);
            float weight = weights[k];
            vec<float, 4> v{};
            if constexpr (C == CombineType::Bf16) {
                for (int j = 0; j < 4; ++j) v[j] = float(reinterpret_cast<const hip_bfloat16*>(slot)[col + j]);
            } else if constexpr (C == CombineType::Int8) {
                weight *= sf[col / 256];
                const auto packed = *reinterpret_cast<const vec<int8_t, 4>*>(slot + col);
                v = __builtin_convertvector(packed, vec<float, 4>);
            } else {
#if defined(__gfx938__)
                weight *= sf[0];
                const auto packed = *reinterpret_cast<const uint32_t*>(slot + col);
                const auto lo = __builtin_hcu_cvt_pk_f32_fp8(packed, false);
                const auto hi = __builtin_hcu_cvt_pk_f32_fp8(packed, true);
                v = {lo[0], lo[1], hi[0], hi[1]};
#endif
            }
            sum += v * weight;
        }
        for (int j = 0; j < 4; ++j) output[col + j] = hip_bfloat16(sum[j]);
    }
}

}  // namespace deep_gemm::mega::wfp4a8
