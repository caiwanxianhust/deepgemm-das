// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// FP4 E2M1 -> BF8 (E5M2) Packed8 register-level dequantization helpers for HCU gfx938.
//
// Unified with WFP4A8 Prefill (HIPC N32 + TILE256 + BF8 Packed8):
//   * Offline pack8 maps each FP4 E2M1 nibble to BF8 (E5M2) scaled by 2^-14
//     (mask 0x8e8e8e8e), storing the second 4 nibbles bit-reversed in the
//     unused bits (~0x8e8e8e8e = 0x71717171) with byte reversal across the dword.
//   * Online dequantization of 8 FP4 -> 8 BF8 takes only 3 VALU instructions:
//       out[0] = w & 0x8e8e8e8e
//       out[1] = v_bfrev_b32(w) & 0x8e8e8e8e
//   * Consumed directly by gfx938 __builtin_hcu_mmac_f32_16x16x32_fp8_bf8_lit_lts,
//     with exact exponent restoration kWfp4a8Bf8Restore = 0x1p14f (16384.0f) folded
//     into the epilogue activation scale multiply (raw per-channel FP32 weight scales).

#include <cstdint>
#include <hip/hip_runtime.h>

namespace deep_gemm::mega::wfp4a8_decode {

using I8x8   = int8_t __attribute__((ext_vector_type(8)));
using I32x2  = int32_t __attribute__((ext_vector_type(2)));
using U32x2  = uint32_t __attribute__((ext_vector_type(2)));
using U32x4  = uint32_t __attribute__((ext_vector_type(4)));
using I32x4  = int32_t __attribute__((ext_vector_type(4)));
using F32x2  = float __attribute__((ext_vector_type(2)));
using F32x4  = float __attribute__((ext_vector_type(4)));
using S16x2  = short __attribute__((ext_vector_type(2)));
using Bf16x4 = uint16_t __attribute__((ext_vector_type(4)));
using Bf16x8 = uint16_t __attribute__((ext_vector_type(8)));

constexpr uint32_t kWfp4a8Bf8Mask    = 0x8e8e8e8eu;
constexpr float    kWfp4a8Bf8Restore = 0x1p14f;

// Convert 8 BF8-Packed8 FP4 nibbles (32 bits) into 8 BF8 (E5M2) bytes (I32x2 = 2x4 bytes)
// scaled by 2^-14 (restored via a_scale * kWfp4a8Bf8Restore in the epilogue).
// Compiles to 3 VALUs on gfx938: v_and_b32 + v_bfrev_b32 + v_and_b32.
__device__ __forceinline__ I32x2 fp4x8_bf8_to_bf8x8(uint32_t w, uint32_t bf8_mask) {
    U32x2 out;
    out[0] = w & bf8_mask;
    out[1] = __builtin_bitreverse32(w) & bf8_mask;
    return __builtin_bit_cast(I32x2, out);
}

__device__ __forceinline__ F32x2 pk_mul_f32(F32x2 a, F32x2 b) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_hcu_pk_mul_f32(a, b);
#else
    return F32x2{a[0] * b[0], a[1] * b[1]};
#endif
}

__device__ __forceinline__ S16x2 cvt_pk_bf16_f32(float a, float b) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_hcu_cvt_pk_bf16_f32(a, b, false);
#else
    return S16x2{
        static_cast<short>(__builtin_bit_cast(uint16_t, hip_bfloat16(a))),
        static_cast<short>(__builtin_bit_cast(uint16_t, hip_bfloat16(b)))};
#endif
}

}  // namespace deep_gemm::mega::wfp4a8_decode
