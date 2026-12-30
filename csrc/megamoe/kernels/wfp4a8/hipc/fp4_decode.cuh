// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Prefill consumes the same BF8 Packed8 words as Decode. The weight transform
// first tiles E2M1 codes in HIPC N32 + TILE256 order, then interleaves them:
// each dword holds four BF8 bytes under 0x8e8e8e8e and four more under the
// same mask after bitreverse32. Plain HIPC nibbles cannot be used here.
// Packed8 keeps four bits per value. Restore the BF8 exponent bias by 2^14
// in the GEMM epilogue and keep the original per-channel FP32 weight scales.

#include <cstdint>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

namespace deep_gemm::mega::wfp4a8 {

template <typename T, int N>
using vec = __attribute__((__vector_size__(N * sizeof(T)))) T;

using intx4 = vec<int, 4>;
using vec4_uint = vec<uint32_t, 4>;

// Accumulator of the fp8 MMA: fp32 (4 floats per lane per 16x16 tile).
using wfp4a8_acc_t = vec<float, 4>;

// Packed fp32 multiply: 2 fp32 muls in 1 VALU instruction.
__device__ __forceinline__ float2 wfp4a8_pk_mul_f32(float2 a, float2 b) {
#if defined(__gfx938__) || defined(__gfx936__)
    asm("v_pk_mul_f32 %0, %0, %1" : "+v"(a) : "v"(b));
    return a;
#else
    return make_float2(a.x * b.x, a.y * b.y);
#endif
}

__device__ __forceinline__ uint32_t wfp4a8_f32_to_bf16_rne_bits(float f) {
    union {
        uint32_t u;
        float f;
    } v;
    v.f = f;
    return (v.u + 0x7fffu + ((v.u >> 16) & 1u)) >> 16;
}

// Hardware packed 2x fp32 -> 2x bf16 on gfx938 (no sched_barrier walls),
// exact RNE bit fallback on gfx936 and other targets.
__device__ __forceinline__ uint32_t wfp4a8_cvt_pk_bf16_f32(float a, float b) {
#if defined(__gfx938__)
    uint32_t out;
    asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
    return out;
#else
    return wfp4a8_f32_to_bf16_rne_bits(a) |
           (wfp4a8_f32_to_bf16_rne_bits(b) << 16);
#endif
}

// The MMAC operands use the same 8-byte-per-lane layout as INT8 16x16x32.
// lit/lts select the accumulator layout. The opcode selects the B format.
constexpr uint32_t kWfp4a8Bf8Mask = 0x8e8e8e8eu;
constexpr float kWfp4a8Bf8Restore = 0x1p14f;

__device__ __forceinline__ wfp4a8_acc_t mmac_fp8_bf8(
    const vec<char, 8>& a, const vec<char, 8>& b, wfp4a8_acc_t& acc) {
#if defined(__gfx938__)
    return __builtin_hcu_mmac_f32_16x16x32_fp8_bf8_lit_lts(a, b, acc, 0, 0);
#else
    return acc;
#endif
}

// fp32 -> e4m3 byte, matching MegaMoE's production fp8 activation path.
__device__ __forceinline__ float wfp4a8_clip_fp8(float x) {
    return fminf(448.0f, fmaxf(-448.0f, x));
}

__device__ __forceinline__ uint32_t wfp4a8_pack4_fp8(
    float x0, float x1, float x2, float x3) {
#if defined(__gfx938__) || defined(__gfx936__) || defined(__gfx94__) || \
    defined(__gfx12__)
    uint32_t packed = 0;
    packed = __builtin_hcu_cvt_pk_fp8_f32(
        wfp4a8_clip_fp8(x0), wfp4a8_clip_fp8(x1), packed, false);
    packed = __builtin_hcu_cvt_pk_fp8_f32(
        wfp4a8_clip_fp8(x2), wfp4a8_clip_fp8(x3), packed, true);
    return packed;
#else
    auto cvt = [](float v) -> uint32_t {
        v = wfp4a8_clip_fp8(v);
        const uint32_t bits = __float_as_uint(v);
        return static_cast<uint32_t>(static_cast<uint8_t>(bits >> 24));
    };
    return cvt(x0) | (cvt(x1) << 8) | (cvt(x2) << 16) | (cvt(x3) << 24);
#endif
}

}  // namespace deep_gemm::mega::wfp4a8
