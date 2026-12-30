// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Offline GPU weight repack for gfx936 W4A8 MegaMoE prefill (Cross-N offset-binary layout):
//   - L1: [epr, 2*IH, H/2] HIPC N32 -> Tile-Major [epr, G=IH/384, H/64, 24, 1024B]
//         (0..11 gate waves, 12..23 up waves), byte P = 16*w_even + (w_odd + 8),
//         and scales [epr, G, 768] pre-scaled by 1/16 (even cols) or 1.0 (odd cols).
//   - L2: [epr, H, IH/2] HIPC N32 -> Tile-Major [epr, H/256, IH/64, 8, 1024B],
//         byte P = 16*w_even + (w_odd + 8), and scales [epr, H] pre-scaled by 1/16 or 1.0.
// Supports H % 256 == 0, IH % 384 == 0.

#include <cstdint>
#include <hip/hip_runtime.h>

namespace deep_gemm::mega::w4a8_gfx936 {

using i32x4_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;

__device__ __forceinline__ i32x4_t pack_hipc_to_ob_16b(const i32x4_t& raw) {
    const uint32_t r0 = static_cast<uint32_t>(raw[0]);
    const uint32_t r1 = static_cast<uint32_t>(raw[1]);
    const uint32_t r2 = static_cast<uint32_t>(raw[2]);
    const uint32_t r3 = static_cast<uint32_t>(raw[3]);
    constexpr uint32_t m_hi = 0xf0f0f0f0u, m_lo = 0x0f0f0f0fu, bias8 = 0x08080808u;
    i32x4_t out;
    out[0] = static_cast<int>((r0 & m_hi)        | (((r2 >> 4) & m_lo) ^ bias8));
    out[1] = static_cast<int>(((r0 << 4) & m_hi) | ((r2 & m_lo)        ^ bias8));
    out[2] = static_cast<int>((r1 & m_hi)        | (((r3 >> 4) & m_lo) ^ bias8));
    out[3] = static_cast<int>(((r1 << 4) & m_hi) | ((r3 & m_lo)        ^ bias8));
    return out;
}

__device__ __forceinline__ void map_t768_to_tile256(int g_idx, int wave, int& out_tb, int& out_n32_g) {
    const int p = g_idx >> 1;
    const int odd = g_idx & 1;
    if (odd == 0) {
        if (wave < 8) { out_tb = 3 * p;     out_n32_g = wave; }
        else          { out_tb = 3 * p + 1; out_n32_g = wave - 8; }
    } else {
        if (wave < 4) { out_tb = 3 * p + 1; out_n32_g = 4 + wave; }
        else          { out_tb = 3 * p + 2; out_n32_g = wave - 4; }
    }
}

__global__ __launch_bounds__(768, 1)
void repack_w13_gfx936_tmaj_kernel(
    const int8_t* __restrict__ w13_k,
    const float*  __restrict__ w13s_k,
    int8_t*       __restrict__ w13_t,
    float*        __restrict__ w13s_t,
    const int n_grp_l1,
    const int k1_stg,
    const int l1_n,
    const float scale_mul)
{
    const int e   = static_cast<int>(blockIdx.x);
    const int g   = static_cast<int>(blockIdx.y);
    const int k64 = static_cast<int>(blockIdx.z);
    const int wave = static_cast<int>(threadIdx.x >> 6);
    const int lane = static_cast<int>(threadIdx.x & 63);

    int tb, n32_g;
    map_t768_to_tile256(g, wave, tb, n32_g);

    const int8_t* src_e = w13_k + (int64_t(e) * k1_stg + k64) * (32ll * int64_t(l1_n));
    const int8_t* src_g = src_e + int64_t(tb) * 16384ll + int64_t(n32_g) * 1024ll;
    const int8_t* src_u = src_g + 8192ll;

    const int64_t dst_base = (((int64_t(e) * n_grp_l1 + g) * k1_stg + k64) * 24ll) * 1024ll;
    reinterpret_cast<i32x4_t*>(w13_t + dst_base + int64_t(wave) * 1024ll)[lane] =
        pack_hipc_to_ob_16b(reinterpret_cast<const i32x4_t*>(src_g)[lane]);
    reinterpret_cast<i32x4_t*>(w13_t + dst_base + int64_t(12 + wave) * 1024ll)[lane] =
        pack_hipc_to_ob_16b(reinterpret_cast<const i32x4_t*>(src_u)[lane]);

    if (k64 == 0 && lane < 32) {
        const float sm = (lane & 1) ? (scale_mul * 16.0f) : scale_mul;
        const float* se = w13s_k + int64_t(e) * int64_t(l1_n);
        float*       de = w13s_t + (int64_t(e) * n_grp_l1 + g) * 768ll;
        de[wave * 32 + lane]       = se[tb * 512 + n32_g * 32 + lane] * sm;
        de[384 + wave * 32 + lane] = se[tb * 512 + n32_g * 32 + 256 + lane] * sm;
    }
}

__global__ __launch_bounds__(512, 1)
void repack_w2_gfx936_256_kernel(
    const int8_t* __restrict__ w2_k,
    const float*  __restrict__ w2s_k,
    int8_t*       __restrict__ w2_t,
    float*        __restrict__ w2s_t,
    const int n_blk_l2,
    const int k2_stg,
    const int hidden,
    const float scale_mul)
{
    const int e   = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(blockIdx.y);
    const int k64 = static_cast<int>(blockIdx.z);
    const int n32_local  = static_cast<int>(threadIdx.x >> 6);
    const int lane       = static_cast<int>(threadIdx.x & 63);
    const int n32_global = t * 8 + n32_local;

    const int64_t src_off = (int64_t(e) * k2_stg + k64) * (32ll * int64_t(hidden))
                          + int64_t(n32_global) * 1024ll;
    const int64_t dst_off = (((int64_t(e) * n_blk_l2 + t) * k2_stg + k64) * 8ll + n32_local) * 1024ll;
    reinterpret_cast<i32x4_t*>(w2_t + dst_off)[lane] =
        pack_hipc_to_ob_16b(reinterpret_cast<const i32x4_t*>(w2_k + src_off)[lane]);

    if (k64 == 0 && lane < 32) {
        const float sm = (lane & 1) ? (scale_mul * 16.0f) : scale_mul;
        const int col = n32_global * 32 + lane;
        w2s_t[int64_t(e) * int64_t(hidden) + col] =
            w2s_k[int64_t(e) * int64_t(hidden) + col] * sm;
    }
}

}  // namespace deep_gemm::mega::w4a8_gfx936
