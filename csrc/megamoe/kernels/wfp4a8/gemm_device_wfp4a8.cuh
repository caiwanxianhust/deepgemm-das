// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// KA-WFP4A8-GEMM: Production MegaMoE WFP4A8 BM64 tile bodies (L1 NG1, L1 g768
// NG2/3/4, and L2 continuous-K groupwise).
//
// Contract differences vs W4A8 (INT4/INT8):
//   * A is fp8 E4M3 (1 byte/elem), per-token scale for L1, per-K-group scale for L2.
//   * B uses the Packed8 bit permutation after HIPC N32 + TILE256 tiling.
//   * B_scale is raw per-output-channel fp32 (NO /16 division).
//   * MMA is v_mmac_f32_16x16x32_fp8_bf8 with fp32 accumulators (wfp4a8_acc_t).
//   * L1 epilogue quantizes SwiGLU outputs to fp8 E4M3 (scale = max(amax, 1e-10) / 448).
//   * L2 performs continuous-K fp32 boundary rescaling (v_pk_mul_f32) using the
//     precomputed LDS ratio table, then converts to bf16 via v_cvt_pk_bf16_f32.
//   * L2 writes BF16 directly to the combine rows.

#include <cstdint>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#include "params_wfp4a8.h"
#include "gemm_primitives.cuh"
#include "hipc/fp4_decode.cuh"
#include "hipc/gemm_bm64_wfp4a8.cuh"
#include "../activation_device.cuh"

namespace deep_gemm::mega::wfp4a8 {

// Unpack two bf16 pairs (4 bf16 in two dwords) from the L1 park buffer,
// scale by inv_scale, and pack into 4 fp8 E4M3 bytes.
__device__ __forceinline__ uint32_t wfp4a8_park_bf16x4_to_fp8x4(
    uint32_t bf2_lo, uint32_t bf2_hi, float inv_scale) {
    const float x0 = w4a8_bf16_bits_to_f32(bf2_lo & 0xffffu) * inv_scale;
    const float x1 = w4a8_bf16_bits_to_f32(bf2_lo >> 16) * inv_scale;
    const float x2 = w4a8_bf16_bits_to_f32(bf2_hi & 0xffffu) * inv_scale;
    const float x3 = w4a8_bf16_bits_to_f32(bf2_hi >> 16) * inv_scale;
    return wfp4a8::wfp4a8_pack4_fp8(x0, x1, x2, x3);
}

// ===========================================================================
// L1 (gate/up) NG1 tile: fp4 weight, fp8 activation -> fp8 E4M3 output +
// one fp32 scale per 256 SwiGLU outputs (BLOCK_N/2).
// ===========================================================================
template <int BLOCK_M = 64, int BLOCK_N = 512, int BLOCK_K = 64,
          int WARP_N = 32, int NUM_WARPS = 4, int PIPE_STAGE = 2,
          int N_WAVES_PIN = 4>
__forceinline__ __device__ void gemm_wfp4a8_bm64_oneshot_silu_quant(
    const int8_t* __restrict__ matrixA,
    const int8_t* __restrict__ matrixB,
    const float* __restrict__ matrixA_scale,
    const float* __restrict__ matrixB_scale,
    int32_t valid_m,
    int size_n,
    int size_k,
    int8_t* __restrict__ y_f8,
    float* __restrict__ y_sf,
    int32_t out_col_base,
    int32_t group_idx,
    int32_t ih,
    int32_t sf_stride,
    char* a_lds,
    float activation_clamp,
    bool fast_math) {
    static_assert(BLOCK_M == 64 && BLOCK_N == 512, "WFP4A8 L1 requires BM=64 BN=512");
    static_assert(WARP_N == 32 && BLOCK_K == 64 && PIPE_STAGE == 2, "WFP4A8 tile");
    static_assert(NUM_WARPS == 4 && N_WAVES_PIN == 4, "WFP4A8 BM64 is 4 N-waves");

    using Geom = W4A8WaveGeom<BLOCK_M, BLOCK_N, WARP_N, NUM_WARPS, N_WAVES_PIN>;
    static_assert(Geom::N_WAVES == 4 && Geom::HIP_BLOCK_N == 128 && Geom::N_LOOP_NUM == 4,
                  "W4: HIP_BLOCK_N=128, N_LOOP=4");
    static_assert(Geom::WARP_M == 64 && Geom::M_WAVES == 1, "BM=64 W4 does not split M");

    constexpr int HIP_BLOCK_N = Geom::HIP_BLOCK_N;
    constexpr int N_LOOP_NUM = Geom::N_LOOP_NUM;
    constexpr int WARP_M = Geom::WARP_M;
    constexpr int mfma_m = 16;
    constexpr int mfma_n = 16;

    matrixA = w4a8_uniform_ptr(matrixA);
    matrixB = w4a8_uniform_ptr(matrixB);
    matrixA_scale = w4a8_uniform_ptr(matrixA_scale);
    matrixB_scale = w4a8_uniform_ptr(matrixB_scale);
    y_f8 = w4a8_uniform_ptr(y_f8);
    y_sf = w4a8_uniform_ptr(y_sf);
    valid_m = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(valid_m)));
    out_col_base = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(out_col_base)));
    group_idx = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(group_idx)));

    const uint32_t math_tid = threadIdx.x;
    const int warp_id = __builtin_amdgcn_readfirstlane(static_cast<int>(math_tid / kWarpSize));
    const int warp_n_id = warp_id;
    int lane_id = static_cast<int>(math_tid % kWarpSize);
    int row_id = lane_id % 16;
    int col_id = lane_id / 16;

    wfp4a8::wfp4a8_acc_t C_reg[N_LOOP_NUM][(WARP_M / mfma_m) * (WARP_N / mfma_n)];
    #pragma unroll
    for (int n_loop = 0; n_loop < N_LOOP_NUM; ++n_loop) {
        #pragma unroll
        for (int t = 0; t < (WARP_M / mfma_m) * (WARP_N / mfma_n); ++t) {
            C_reg[n_loop][t] = wfp4a8::wfp4a8_acc_t{0.f, 0.f, 0.f, 0.f};
        }
    }
    __builtin_amdgcn_sched_barrier(0);

    constexpr float kRestoreExponent = wfp4a8::kWfp4a8Bf8Restore;
    auto run_gemm = [&]<int M16Tiles>() {
        wfp4a8::gemm_bm64_wfp4a8<(M16Tiles == 1)>(
            reinterpret_cast<const char*>(matrixA),
            reinterpret_cast<const char*>(matrixB),
            a_lds, valid_m, size_k, size_n, warp_n_id, C_reg);
    };
#if defined(__gfx938__)
    if (valid_m <= 16) {
        run_gemm.template operator()<1>();
    } else
#endif
    {
        run_gemm.template operator()<4>();
    }
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("" : "+v"(row_id), "+v"(col_id), "+v"(lane_id) :: "memory");

    // Raw per-output-channel fp32 weight scales (no /16).
    float b_scale_dwordx4[N_LOOP_NUM][8];
    #pragma unroll
    for (int n_loop = 0; n_loop < N_LOOP_NUM; ++n_loop) {
        const int scale_base = HIP_BLOCK_N * n_loop + warp_n_id * WARP_N + col_id * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            b_scale_dwordx4[n_loop][i] = matrixB_scale[scale_base + i];
        }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");

    float s_reg[WARP_M / mfma_m][2][8];
    float part[WARP_M / mfma_m];
    #pragma unroll
    for (int min_tile_m = 0; min_tile_m < (WARP_M / mfma_m); ++min_tile_m) {
        const int row = min_tile_m * mfma_m + row_id;
        const bool row_ok = row < valid_m;
        const float a_scale_value = row_ok ? matrixA_scale[row] : 0.0f;
        float lane_amax = 0.0f;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int n_gate = half;
            const int n_up = half + 2;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int reg_id = i >> 1;
                const int pair_id = i & 1;
                const int tile_idx = min_tile_m * (WARP_N / mfma_n) + pair_id;
                const float g = (C_reg[n_gate][tile_idx][reg_id] * kRestoreExponent) *
                                a_scale_value * b_scale_dwordx4[n_gate][i];
                const float u = (C_reg[n_up][tile_idx][reg_id] * kRestoreExponent) *
                                a_scale_value * b_scale_dwordx4[n_up][i];
                const float s = row_ok
                    ? deep_gemm::mega::hcu::swiglu_nv(g, u, activation_clamp, fast_math)
                    : 0.0f;
                s_reg[min_tile_m][half][i] = s;
                lane_amax = fmaxf(lane_amax, fabsf(s));
            }
        }
        lane_amax = fmaxf(lane_amax, __shfl_xor(lane_amax, 16));
        lane_amax = fmaxf(lane_amax, __shfl_xor(lane_amax, 32));
        part[min_tile_m] = lane_amax;
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    float* smem_amax = reinterpret_cast<float*>(a_lds);
    if (lane_id < 16) {
        #pragma unroll
        for (int min_tile_m = 0; min_tile_m < (WARP_M / mfma_m); ++min_tile_m) {
            const int row_local = min_tile_m * mfma_m + row_id;
            smem_amax[row_local * NUM_WARPS + warp_id] = part[min_tile_m];
        }
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    #pragma unroll
    for (int min_tile_m = 0; min_tile_m < (WARP_M / mfma_m); ++min_tile_m) {
        const int row = min_tile_m * mfma_m + row_id;
        if (row >= valid_m) {
            continue;
        }
        float row_amax = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            row_amax = fmaxf(row_amax, smem_amax[row * NUM_WARPS + w]);
        }
        const float scale = fmaxf(row_amax, 1.0e-10f) * (1.0f / 448.0f);
        const float inv_scale = __frcp_rn(scale);
        if (warp_id == 0 && lane_id < 16) {
            y_sf[static_cast<int64_t>(row) * sf_stride + group_idx] = scale;
        }
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint32_t lo = wfp4a8::wfp4a8_pack4_fp8(
                s_reg[min_tile_m][half][0] * inv_scale,
                s_reg[min_tile_m][half][1] * inv_scale,
                s_reg[min_tile_m][half][2] * inv_scale,
                s_reg[min_tile_m][half][3] * inv_scale);
            const uint32_t hi = wfp4a8::wfp4a8_pack4_fp8(
                s_reg[min_tile_m][half][4] * inv_scale,
                s_reg[min_tile_m][half][5] * inv_scale,
                s_reg[min_tile_m][half][6] * inv_scale,
                s_reg[min_tile_m][half][7] * inv_scale);
            const uint64_t packed = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
            const int n_index = HIP_BLOCK_N * half + warp_n_id * WARP_N + col_id * 8;
            *reinterpret_cast<uint64_t*>(
                y_f8 + static_cast<int64_t>(row) * ih + out_col_base + n_index) = packed;
        }
    }
}

// ===========================================================================
// L1 (gate/up) wide-group tile (N_SUB = 2/3/4): N_SUB consecutive 512-col
// n_blks share ONE fp8 E4M3 scale across 256 * N_SUB SwiGLU outputs.
// First N_SUB-1 sub-tiles park SwiGLU outputs as bf16 in `tmp`, preloaded
// before the amax barrier; last sub-tile stays in registers.
// ===========================================================================
template <int BLOCK_M = 64, int BLOCK_N = 512, int BLOCK_K = 64,
          int WARP_N = 32, int NUM_WARPS = 4, int PIPE_STAGE = 2,
          int N_WAVES_PIN = 4, int N_SUB = 3>
__forceinline__ __device__ void gemm_wfp4a8_bm64_silu_quant_g768(
    const int8_t* __restrict__ matrixA,
    const int8_t* __restrict__ matrixB,
    const float* __restrict__ matrixA_scale,
    const float* __restrict__ matrixB_scale,
    int32_t valid_m,
    int size_n,
    int size_k,
    int8_t* __restrict__ y_f8,
    float* __restrict__ y_sf,
    int32_t out_col_base,
    int32_t group_idx,
    int32_t ih,
    int32_t sf_stride,
    char* a_lds,
    __hip_bfloat16* __restrict__ tmp,
    float activation_clamp,
    bool fast_math) {
    static_assert(BLOCK_M == 64 && BLOCK_N == 512, "WFP4A8 g768 requires BM=64 BN=512");
    static_assert(WARP_N == 32 && BLOCK_K == 64 && PIPE_STAGE == 2, "WFP4A8 tile");
    static_assert(NUM_WARPS == 4 && N_WAVES_PIN == 4, "WFP4A8 BM64 is 4 N-waves");
    static_assert(N_SUB >= 2 && N_SUB <= 4, "N_SUB must be 2, 3, or 4");

    using Geom = W4A8WaveGeom<BLOCK_M, BLOCK_N, WARP_N, NUM_WARPS, N_WAVES_PIN>;
    static_assert(Geom::N_WAVES == 4 && Geom::HIP_BLOCK_N == 128 && Geom::N_LOOP_NUM == 4,
                  "W4: HIP_BLOCK_N=128, N_LOOP=4");
    static_assert(Geom::WARP_M == 64 && Geom::M_WAVES == 1, "BM=64 W4 does not split M");

    constexpr int HIP_BLOCK_N = Geom::HIP_BLOCK_N;
    constexpr int N_LOOP_NUM = Geom::N_LOOP_NUM;
    constexpr int WARP_M = Geom::WARP_M;
    constexpr int mfma_m = 16;
    constexpr int mfma_n = 16;
    constexpr int MIN_TILES = WARP_M / mfma_m;  // 4
    constexpr int kSubCols = BLOCK_N / 2;       // 256
    constexpr int kParkElems = BLOCK_M * kSubCols;
    constexpr int kParkSubs = N_SUB - 1;

    matrixA = w4a8_uniform_ptr(matrixA);
    matrixB = w4a8_uniform_ptr(matrixB);
    matrixA_scale = w4a8_uniform_ptr(matrixA_scale);
    matrixB_scale = w4a8_uniform_ptr(matrixB_scale);
    y_f8 = w4a8_uniform_ptr(y_f8);
    y_sf = w4a8_uniform_ptr(y_sf);
    tmp = w4a8_uniform_ptr(tmp);
    valid_m = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(valid_m)));
    out_col_base = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(out_col_base)));
    group_idx = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(group_idx)));

    const uint32_t math_tid = threadIdx.x;
    const int warp_id = __builtin_amdgcn_readfirstlane(static_cast<int>(math_tid / kWarpSize));
    const int warp_n_id = warp_id;
    int lane_id = static_cast<int>(math_tid % kWarpSize);
    int row_id = lane_id % 16;
    int col_id = lane_id / 16;

    float part[MIN_TILES];
    #pragma unroll
    for (int m = 0; m < MIN_TILES; ++m) {
        part[m] = 0.0f;
    }

    float s_reg[MIN_TILES][2][8];

    #pragma unroll
    for (int sub = 0; sub < N_SUB; ++sub) {
        if (sub > 0) {
            // Ensure previous sub-tile's A LDS reads completed before next GEMM overwrites A LDS.
            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
        }
        const char* g_qweight = reinterpret_cast<const char*>(matrixB)
            + static_cast<int64_t>(sub) * 32 * BLOCK_N;
        const float* g_weight_scale = matrixB_scale + static_cast<int64_t>(sub) * BLOCK_N;

        wfp4a8::wfp4a8_acc_t C_reg[N_LOOP_NUM][MIN_TILES * (WARP_N / mfma_n)];
        #pragma unroll
        for (int n_loop = 0; n_loop < N_LOOP_NUM; ++n_loop) {
            #pragma unroll
            for (int t = 0; t < MIN_TILES * (WARP_N / mfma_n); ++t) {
                C_reg[n_loop][t] = wfp4a8::wfp4a8_acc_t{0.f, 0.f, 0.f, 0.f};
            }
        }
        __builtin_amdgcn_sched_barrier(0);

        wfp4a8::gemm_bm64_wfp4a8<false>(
            reinterpret_cast<const char*>(matrixA),
            g_qweight, a_lds, valid_m, size_k, size_n, warp_n_id, C_reg);
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("" : "+v"(row_id), "+v"(col_id), "+v"(lane_id) :: "memory");

        float b_scale_dwordx4[N_LOOP_NUM][8];
        #pragma unroll
        for (int n_loop = 0; n_loop < N_LOOP_NUM; ++n_loop) {
            const int scale_base = HIP_BLOCK_N * n_loop + warp_n_id * WARP_N + col_id * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                b_scale_dwordx4[n_loop][i] = g_weight_scale[scale_base + i];
            }
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");

        #pragma unroll
        for (int min_tile_m = 0; min_tile_m < MIN_TILES; ++min_tile_m) {
            const int row = min_tile_m * mfma_m + row_id;
            const bool row_ok = row < valid_m;
            constexpr float kRestore = wfp4a8::kWfp4a8Bf8Restore;
            const float a_scale_value = row_ok ? matrixA_scale[row] * kRestore : 0.0f;
            float lane_amax = 0.0f;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int n_gate = half;
                const int n_up = half + 2;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int reg_id = i >> 1;
                    const int pair_id = i & 1;
                    const int tile_idx = min_tile_m * (WARP_N / mfma_n) + pair_id;
                    const float g = C_reg[n_gate][tile_idx][reg_id] *
                                    a_scale_value * b_scale_dwordx4[n_gate][i];
                    const float u = C_reg[n_up][tile_idx][reg_id] *
                                    a_scale_value * b_scale_dwordx4[n_up][i];
                    const float s = row_ok
                        ? deep_gemm::mega::hcu::swiglu_nv(g, u, activation_clamp, fast_math)
                        : 0.0f;
                    s_reg[min_tile_m][half][i] = s;
                    lane_amax = fmaxf(lane_amax, fabsf(s));
                }
            }
            lane_amax = fmaxf(lane_amax, __shfl_xor(lane_amax, 16));
            lane_amax = fmaxf(lane_amax, __shfl_xor(lane_amax, 32));
            part[min_tile_m] = fmaxf(part[min_tile_m], lane_amax);
        }

        if (sub < N_SUB - 1) {
            __hip_bfloat16* park = tmp + static_cast<int64_t>(sub) * kParkElems;
            #pragma unroll
            for (int min_tile_m = 0; min_tile_m < MIN_TILES; ++min_tile_m) {
                const int row = min_tile_m * mfma_m + row_id;
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    uint4 raw;
                    raw.x = wfp4a8::wfp4a8_cvt_pk_bf16_f32(s_reg[min_tile_m][half][0], s_reg[min_tile_m][half][1]);
                    raw.y = wfp4a8::wfp4a8_cvt_pk_bf16_f32(s_reg[min_tile_m][half][2], s_reg[min_tile_m][half][3]);
                    raw.z = wfp4a8::wfp4a8_cvt_pk_bf16_f32(s_reg[min_tile_m][half][4], s_reg[min_tile_m][half][5]);
                    raw.w = wfp4a8::wfp4a8_cvt_pk_bf16_f32(s_reg[min_tile_m][half][6], s_reg[min_tile_m][half][7]);
                    const int n_index = HIP_BLOCK_N * half + warp_n_id * WARP_N + col_id * 8;
                    *reinterpret_cast<uint4*>(
                        park + static_cast<int64_t>(row) * kSubCols + n_index) = raw;
                }
            }
            __threadfence_block();
        }
    }

    // Preload parked sub-tiles before the amax barrier to hide their load latency.
    uint4 preload[kParkSubs][MIN_TILES][2];
    #pragma unroll
    for (int sub = 0; sub < kParkSubs; ++sub) {
        const __hip_bfloat16* park = tmp + static_cast<int64_t>(sub) * kParkElems;
        #pragma unroll
        for (int min_tile_m = 0; min_tile_m < MIN_TILES; ++min_tile_m) {
            const int row = min_tile_m * mfma_m + row_id;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int n_index = HIP_BLOCK_N * half + warp_n_id * WARP_N + col_id * 8;
                preload[sub][min_tile_m][half] = *reinterpret_cast<const uint4*>(
                    park + static_cast<int64_t>(row) * kSubCols + n_index);
            }
        }
    }

    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    float* smem_amax = reinterpret_cast<float*>(a_lds);
    if (lane_id < 16) {
        #pragma unroll
        for (int min_tile_m = 0; min_tile_m < MIN_TILES; ++min_tile_m) {
            const int row_local = min_tile_m * mfma_m + row_id;
            smem_amax[row_local * NUM_WARPS + warp_id] = part[min_tile_m];
        }
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    #pragma unroll
    for (int min_tile_m = 0; min_tile_m < MIN_TILES; ++min_tile_m) {
        const int row = min_tile_m * mfma_m + row_id;
        if (row >= valid_m) {
            continue;
        }
        float row_amax = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            row_amax = fmaxf(row_amax, smem_amax[row * NUM_WARPS + w]);
        }
        const float scale = fmaxf(row_amax, 1.0e-10f) * (1.0f / 448.0f);
        const float inv_scale = __frcp_rn(scale);
        if (warp_id == 0 && lane_id < 16) {
            y_sf[static_cast<int64_t>(row) * sf_stride + group_idx] = scale;
        }
        const int col_id_8 = warp_n_id * WARP_N + col_id * 8;
        #pragma unroll
        for (int sub = 0; sub < N_SUB; ++sub) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int n_index = HIP_BLOCK_N * half + col_id_8;
                uint32_t lo, hi;
                if (sub < N_SUB - 1) {
                    const uint4 raw = preload[sub][min_tile_m][half];
                    lo = wfp4a8_park_bf16x4_to_fp8x4(raw.x, raw.y, inv_scale);
                    hi = wfp4a8_park_bf16x4_to_fp8x4(raw.z, raw.w, inv_scale);
                } else {
                    lo = wfp4a8::wfp4a8_pack4_fp8(
                        s_reg[min_tile_m][half][0] * inv_scale,
                        s_reg[min_tile_m][half][1] * inv_scale,
                        s_reg[min_tile_m][half][2] * inv_scale,
                        s_reg[min_tile_m][half][3] * inv_scale);
                    hi = wfp4a8::wfp4a8_pack4_fp8(
                        s_reg[min_tile_m][half][4] * inv_scale,
                        s_reg[min_tile_m][half][5] * inv_scale,
                        s_reg[min_tile_m][half][6] * inv_scale,
                        s_reg[min_tile_m][half][7] * inv_scale);
                }
                const uint64_t packed = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
                *reinterpret_cast<uint64_t*>(
                    y_f8 + static_cast<int64_t>(row) * ih + out_col_base
                        + sub * kSubCols + n_index) = packed;
            }
        }
    }
}

// ===========================================================================
// L2 (down) tile: fp4 weight, fp8 activation with per-K-group scales -> bf16.
// ===========================================================================
template <int32_t StaticN, int StaticK,
          int BLOCK_M = 64, int BLOCK_N = 512, int BLOCK_K = 64,
          int WARP_N = 32, int NUM_WARPS = 4, int PIPE_STAGE = 2,
          int N_WAVES_PIN = 4,
          int GROUP_SIZE = 256>
__forceinline__ __device__ void gemm_wfp4a8_bm64_groupwise_tile(
    const int8_t* __restrict__ matrixA,
    const int8_t* __restrict__ matrixB,
    const float* __restrict__ matrixA_scale,
    const float* __restrict__ matrixB_scale,
    int32_t tile_m,
    int32_t tile_n,
    int32_t valid_m,
    char* a_lds,
    float* smem_scale,
    const uint64_t* combine_rows, int n, int k) {
    const int N = StaticN ? StaticN : n;
    const int K = StaticK ? StaticK : k;
    static_assert(BLOCK_M == 64 && BLOCK_N == 512, "WFP4A8 L2 requires BM=64 BN=512");
    static_assert(WARP_N == 32 && BLOCK_K == 64 && PIPE_STAGE == 2, "WFP4A8 tile");
    static_assert(NUM_WARPS == 4 && N_WAVES_PIN == 4, "WFP4A8 BM64 is 4 N-waves");
    static_assert(StaticK % 128 == 0, "K must be a multiple of 128");

    constexpr float kRestoreExponent = wfp4a8::kWfp4a8Bf8Restore;
    const int K_GROUPS = K / GROUP_SIZE;
    static_assert(StaticK % GROUP_SIZE == 0, "K must be a multiple of GROUP_SIZE");
    static_assert(GROUP_SIZE % 128 == 0, "GROUP_SIZE must be a multiple of 128");

    using Geom = W4A8WaveGeom<BLOCK_M, BLOCK_N, WARP_N, NUM_WARPS, N_WAVES_PIN>;
    static_assert(Geom::N_WAVES == 4 && Geom::HIP_BLOCK_N == 128 && Geom::N_LOOP_NUM == 4,
                  "W4: HIP_BLOCK_N=128, N_LOOP=4");
    static_assert(Geom::WARP_M == 64 && Geom::M_WAVES == 1, "BM=64 W4 does not split M");

    constexpr int HIP_BLOCK_N = Geom::HIP_BLOCK_N;
    constexpr int N_LOOP_NUM = Geom::N_LOOP_NUM;
    constexpr int WARP_M = Geom::WARP_M;
    constexpr int mfma_m = 16;
    constexpr int mfma_n = 16;

    matrixA = w4a8_uniform_ptr(matrixA);
    matrixB = w4a8_uniform_ptr(matrixB);
    matrixA_scale = w4a8_uniform_ptr(matrixA_scale);
    matrixB_scale = w4a8_uniform_ptr(matrixB_scale);
    valid_m = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(valid_m)));
    tile_m = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(tile_m)));
    tile_n = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(tile_n)));

    const uint32_t math_tid = threadIdx.x;
    const int warp_id = __builtin_amdgcn_readfirstlane(static_cast<int>(math_tid / kWarpSize));
    const int warp_n_id = warp_id;
    int lane_id = static_cast<int>(math_tid % kWarpSize);
    int row_id = lane_id % 16;
    int col_id = lane_id / 16;

    const int block_m_base = tile_m * BLOCK_M;
    const int stride_asm = K_GROUPS;

    const char* g_input = reinterpret_cast<const char*>(matrixA);
    const char* g_qweight = reinterpret_cast<const char*>(matrixB)
        + static_cast<int64_t>(tile_n) * 32 * BLOCK_N;
    const float* g_weight_scale = matrixB_scale
        + static_cast<int64_t>(tile_n) * BLOCK_N;

    // Slot 0 keeps s_last for the epilogue; slot g (1..K_GROUPS-1) caches the
    // boundary ratio s_{g-1}/s_g so the K-loop never stalls on global scale loads.
    for (int row = static_cast<int>(math_tid); row < BLOCK_M; row += NUM_WARPS * kWarpSize) {
        if (row < valid_m) {
            // Consume the nine scales as one batch before writing the LDS table.
            // Doing each ratio directly from global memory serializes the VMEM
            // reads with the preceding ratio's math and LDS write.
            if constexpr (StaticK / GROUP_SIZE == 9) {
                float scales[9];
                #pragma unroll
                for (int g = 0; g < K_GROUPS; ++g)
                    scales[g] = matrixA_scale[row * stride_asm + g];
                asm volatile("" : "+v"(scales[0]), "+v"(scales[1]), "+v"(scales[2]),
                                   "+v"(scales[3]), "+v"(scales[4]), "+v"(scales[5]),
                                   "+v"(scales[6]), "+v"(scales[7]), "+v"(scales[8]) :: "memory");
                smem_scale[row] = scales[K_GROUPS - 1] * kRestoreExponent;
                #pragma unroll
                for (int g = 1; g < K_GROUPS; ++g)
                    smem_scale[g * BLOCK_M + row] = scales[g - 1] * __frcp_rn(scales[g]);
            } else {
                // Only the last activation scale restores the exponent. K-group ratios stay identical.
                smem_scale[row] = matrixA_scale[row * stride_asm + (K_GROUPS - 1)] * kRestoreExponent;
                #pragma unroll
                for (int g = 1; g < K_GROUPS; ++g) {
                    const float s_prev = matrixA_scale[row * stride_asm + g - 1];
                    const float s_cur = matrixA_scale[row * stride_asm + g];
                    smem_scale[g * BLOCK_M + row] = s_prev * __frcp_rn(s_cur);
                }
            }
        } else {
            smem_scale[row] = 1.0f;
            #pragma unroll
            for (int g = 1; g < K_GROUPS; ++g) {
                smem_scale[g * BLOCK_M + row] = 1.0f;
            }
        }
    }
    __syncthreads();

    wfp4a8::wfp4a8_acc_t C_reg[N_LOOP_NUM][(WARP_M / mfma_m) * (WARP_N / mfma_n)];
    #pragma unroll
    for (int n_loop = 0; n_loop < N_LOOP_NUM; ++n_loop) {
        #pragma unroll
        for (int t = 0; t < (WARP_M / mfma_m) * (WARP_N / mfma_n); ++t) {
            C_reg[n_loop][t] = wfp4a8::wfp4a8_acc_t{0.f, 0.f, 0.f, 0.f};
        }
    }
    __builtin_amdgcn_sched_barrier(0);

    // Continuous-K pipeline on BK=64 stages. Because GROUP_SIZE % 128 == 0,
    // kStagesPerGroup = GROUP_SIZE / 64 is always even, so boundary only ever
    // fires on CUR == 0 (even stages), keeping CUR == 1 completely branch-free.
    constexpr int kStagesPerGroup = GROUP_SIZE / 64;
    auto boundary = [&](int stage) {
        if (K_GROUPS > 1) {
            if (stage > 0 && (stage % kStagesPerGroup) == 0) {
                const int g = stage / kStagesPerGroup;
                #pragma unroll
                for (int min_tile_m = 0; min_tile_m < (WARP_M / mfma_m); ++min_tile_m) {
                    const int row = min_tile_m * mfma_m + row_id;
                    const float ratio = smem_scale[g * BLOCK_M + row];
                    const float2 ratio2 = make_float2(ratio, ratio);
                    #pragma unroll
                    for (int n_loop = 0; n_loop < N_LOOP_NUM; ++n_loop) {
                        #pragma unroll
                        for (int pair_id = 0; pair_id < (WARP_N / mfma_n); ++pair_id) {
                            const int tile_idx = min_tile_m * (WARP_N / mfma_n) + pair_id;
                            float2 p01 = make_float2(C_reg[n_loop][tile_idx][0], C_reg[n_loop][tile_idx][1]);
                            float2 p23 = make_float2(C_reg[n_loop][tile_idx][2], C_reg[n_loop][tile_idx][3]);
                            p01 = wfp4a8::wfp4a8_pk_mul_f32(p01, ratio2);
                            p23 = wfp4a8::wfp4a8_pk_mul_f32(p23, ratio2);
                            C_reg[n_loop][tile_idx][0] = p01.x;
                            C_reg[n_loop][tile_idx][1] = p01.y;
                            C_reg[n_loop][tile_idx][2] = p23.x;
                            C_reg[n_loop][tile_idx][3] = p23.y;
                        }
                    }
                }
            }
        }
    };
    auto run_gemm = [&]<int M16Tiles>() {
        wfp4a8::gemm_bm64_wfp4a8<(M16Tiles == 1)>(
            g_input, g_qweight, a_lds, valid_m, K, N, warp_n_id, C_reg, boundary);
    };
#if defined(__gfx938__)
    if (valid_m <= 16) {
        run_gemm.template operator()<1>();
    } else
#endif
    {
        run_gemm.template operator()<4>();
    }
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("" : "+v"(row_id), "+v"(col_id), "+v"(lane_id) :: "memory");

    float b_scale_dwordx4[N_LOOP_NUM][8];
    #pragma unroll
    for (int n_loop = 0; n_loop < N_LOOP_NUM; ++n_loop) {
        const int scale_base = HIP_BLOCK_N * n_loop + warp_n_id * WARP_N + col_id * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            b_scale_dwordx4[n_loop][i] = g_weight_scale[scale_base + i];
        }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");

    const int slice_row0 = block_m_base;
    auto pack_output = [&](int n_loop, int min_tile_m, float a_scale_value) {
        const float2 a_scale2 = make_float2(a_scale_value, a_scale_value);
        wfp4a8::vec<uint32_t, 4> packed_store_value;
        const int tile_idx = min_tile_m * (WARP_N / mfma_n);
        #pragma unroll
        for (int reg_id = 0; reg_id < 4; ++reg_id) {
            float2 acc_pair = make_float2(
                C_reg[n_loop][tile_idx + 0][reg_id],
                C_reg[n_loop][tile_idx + 1][reg_id]);
            float2 b_pair = make_float2(
                b_scale_dwordx4[n_loop][reg_id * 2 + 0],
                b_scale_dwordx4[n_loop][reg_id * 2 + 1]);
            float2 scaled = wfp4a8::wfp4a8_pk_mul_f32(
                wfp4a8::wfp4a8_pk_mul_f32(acc_pair, a_scale2), b_pair);
            packed_store_value[reg_id] = wfp4a8::wfp4a8_cvt_pk_bf16_f32(scaled.x, scaled.y);
        }
        return packed_store_value;
    };
    auto vector_column = [&](int n_loop) {
        return HIP_BLOCK_N * n_loop + warp_n_id * WARP_N + col_id * 8;
    };

    // The descriptor already includes the destination N-block offset.
    // Reuse each row address across four N fragments of the wave.
    #pragma unroll
    for (int min_tile_m = 0; min_tile_m < (WARP_M / mfma_m); ++min_tile_m) {
        const int row = slice_row0 + min_tile_m * mfma_m + row_id;
        if (row < valid_m) {
            auto* dst = reinterpret_cast<hip_bfloat16*>(combine_rows[row - slice_row0]);
            const float a_scale_value = smem_scale[row];
            #pragma unroll
            for (int n_loop = 0; n_loop < N_LOOP_NUM; ++n_loop) {
                *reinterpret_cast<wfp4a8::vec<uint32_t, 4>*>(dst + vector_column(n_loop)) =
                    pack_output(n_loop, min_tile_m, a_scale_value);
            }
        }
    }
}

}  // namespace deep_gemm::mega::wfp4a8
