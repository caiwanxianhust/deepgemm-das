// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// BM=64 W4 oneshot: L1 GEMM, then SiLU and group INT8 quant on C_reg.
// Tile layout is TILE256: columns [0, 256) are gate, [256, 512) are up.
// Pairing is the same lane's n_loop 0↔2 and 1↔3. Quant uses fp32 s.
// Does not replace store_direct_row.

#include "gemm_device_w4a8.cuh"
#include "../activation_device.cuh"

namespace deep_gemm::mega::w4a8 {

// Caller passes A, A_scale, B and B_scale already sliced to this CTA:
//   A at row0, B at n_blk * 32 * BLOCK_N, B_scale at n_blk * BLOCK_N.
// size_n is the full N (K-group stride of packed B). size_k is K.
// y_i8 / y_sf point at this expert's row0. out_col_base = n_blk * 256.
// group_idx = n_blk. ih = N/2. sf_stride = N/512.
template <int BLOCK_M = 64, int BLOCK_N = 512, int BLOCK_K = 64,
          int WARP_N = 32, int NUM_WARPS = 4, int PIPE_STAGE = 2,
          int N_WAVES_PIN = 4, bool kConservativePipeline = false>
__forceinline__ __device__ void gemm_w4a8_bm64_oneshot_silu_quant(
    const int8_t* __restrict__ matrixA,
    const int8_t* __restrict__ matrixB,
    const float* __restrict__ matrixA_scale,
    const float* __restrict__ matrixB_scale,
    int32_t valid_m,
    int size_n,
    int size_k,
    int8_t* __restrict__ y_i8,
    float* __restrict__ y_sf,
    int32_t out_col_base,
    int32_t group_idx,
    int32_t ih,
    int32_t sf_stride,
    char* a_lds,
    float activation_clamp,
    bool fast_math)
{
    static_assert(BLOCK_M == 64 && BLOCK_N == 512, "silu-quant UT is the W4 tile");
    static_assert(WARP_N == 32 && BLOCK_K == 64 && PIPE_STAGE == 2, "W4A8 tile");
    static_assert(NUM_WARPS == 4 && N_WAVES_PIN == 4, "W4 is 4 N-waves");

    using Geom = W4A8WaveGeom<BLOCK_M, BLOCK_N, WARP_N, NUM_WARPS, N_WAVES_PIN>;
    static_assert(Geom::N_WAVES == 4 && Geom::HIP_BLOCK_N == 128 && Geom::N_LOOP_NUM == 4,
                  "W4: HIP_BLOCK_N=128, N_LOOP=4");
    static_assert(Geom::WARP_M == 64 && Geom::M_WAVES == 1, "BM=64 W4 does not split M");

    using namespace hipc_w4a8;
    using Element = char;
    using scalar_t = __hip_bfloat16;

    constexpr int N_WAVES = Geom::N_WAVES;
    constexpr int HIP_BLOCK_N = Geom::HIP_BLOCK_N;
    constexpr int N_LOOP_NUM = Geom::N_LOOP_NUM;
    constexpr int WARP_M = Geom::WARP_M;
    constexpr int WARP_K = BLOCK_K;
    constexpr int STAGES = PIPE_STAGE;
    constexpr int mfma_m = 16;
    constexpr int mfma_n = 16;
    constexpr bool DIRECT_DWORDX4 = true;

    const uint32_t math_tid = threadIdx.x;
    const int warp_id_vec = static_cast<int>(math_tid / kWarpSize);
    const int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec);
    const int warp_n_id = warp_id;
    // KA-W4A8-BM64-SPILL23: non-const so the post-MMA asm can re-birth them.
    int lane_id = static_cast<int>(math_tid % kWarpSize);
    int row_id = lane_id % 16;
    int col_id = lane_id / 16;

    Element* input_lds = reinterpret_cast<Element*>(a_lds);
    Element* qweight_lds = input_lds;

    union_vec_opt<Element, WARP_K / 4> A_reg[WARP_M / mfma_m][STAGES];
    union_vec_opt<Element, WARP_K / 4> B_reg[WARP_N / mfma_n][2][STAGES];

    const int32_t expert_id = 0;
    const int bidx = 0;
    constexpr int stride_asm = 1;
    constexpr int stride_ask = 1;
    const int stride_bse = size_n;
    const int stride_bsn = 1;
    const int stride_bsk = 1;

    const Element* g_input = reinterpret_cast<const Element*>(matrixA);
    // KA-W4A8-GU-INTERLEAVE: TILE256
    // B and B_scale are already the n_blk slice. Columns [0, 256) are gate,
    // [256, 512) are up. Pack did not change that order.
    const Element* g_qweight = reinterpret_cast<const Element*>(matrixB);
    float* g_input_scale = const_cast<float*>(matrixA_scale);
    float* g_weight_scale = const_cast<float*>(matrixB_scale);

    intx4 C_reg[N_LOOP_NUM][(WARP_M / 16) * (WARP_N / 16)] = {0, 0, 0, 0};
    __builtin_amdgcn_sched_barrier(0);

    constexpr int SIZE_K = 0;
    constexpr int GROUP_N = 1;
    constexpr int GROUP_K = 1;
    constexpr int kAIssueLimit = 0;
    // Keep the A LDS lifetime explicit on the generic runtime-shape path.
    constexpr bool kAWarBarrier = kConservativePipeline;
    constexpr bool wide_a = !kConservativePipeline && (DG_W4A8_L1_OPT & 1) != 0;
    constexpr bool prefetch_b = !kConservativePipeline && (DG_W4A8_RUNTIME_OPT & 16) != 0;
    if constexpr (!kConservativePipeline && (DG_W4A8_L1_OPT & 2) != 0) {
        l1_experiment::gemm_bm64(g_input,g_qweight,input_lds,valid_m,size_k,size_n,warp_id,C_reg);
    } else {
    gemm_nt_marlin_prefill_w4a8<
        false, 0, 0, N_WAVES,
        WARP_M, HIP_BLOCK_N, BLOCK_K,
        WARP_M, WARP_N, WARP_K,
        STAGES, GROUP_N, GROUP_K, SIZE_K,
        Element, scalar_t, N_LOOP_NUM, DIRECT_DWORDX4, /*SPLIT_K=*/1,
        kAIssueLimit, kAWarBarrier, NoKBoundary, wide_a, prefetch_b>(
            g_input, g_qweight, input_lds, qweight_lds,
            g_input_scale, g_weight_scale,
            valid_m, A_reg, B_reg, C_reg, warp_n_id,
            size_k, size_k,
            stride_asm, stride_ask, stride_bse, stride_bsn, stride_bsk,
            expert_id, bidx, /*k_group=*/0);
    }
    __builtin_amdgcn_sched_barrier(0);
    // KA-W4A8-BM64-SPILL23: (row+16/32/48)*ih, *sf_stride, *16 and col_id*8
    // are only used below. Birth the ids here so those products cannot be
    // LICM'd across the K loop into scratch.
    asm volatile("" : "+v"(row_id), "+v"(col_id), "+v"(lane_id) :: "memory");

    // DIV_ACC16 is false: host passed B_scale/16. Same contract as the W4 UT.
    float b_scale_dwordx4[N_LOOP_NUM][8];
    #pragma unroll
    for (int n_loop = 0; n_loop < N_LOOP_NUM; n_loop++) {
        const int scale_base = HIP_BLOCK_N * n_loop + warp_n_id * WARP_N + col_id * 8;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            b_scale_dwordx4[n_loop][i] = g_weight_scale[scale_base + i];
        }
    }
    vmcnt_only_wait(0);

    // s_reg[min_tile_m][gate n_loop 0 or 1][i]. Up lives in n_loop+2 and is
    // consumed here; only s stays for the quant that follows the amax barrier.
    float s_reg[WARP_M / mfma_m][2][8];
    float part[WARP_M / mfma_m];
    #pragma unroll
    for (int min_tile_m = 0; min_tile_m < (WARP_M / mfma_m); ++min_tile_m) {
        const int row = min_tile_m * mfma_m + row_id;
        const bool row_ok = row < valid_m;
        const float a_scale_value = row_ok ? g_input_scale[row * stride_asm] : 0.0f;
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
                // KA-W4A8-SILU-ON-CREG: YES
                // KA-W4A8-SILU-PAIR: NLOOP02
                // KA-W4A8-GU-INTERLEAVE: TILE256
                // n_gate is 0 or 1 (columns < 256). n_up is 2 or 3 (columns >= 256).
                const float g = static_cast<float>(C_reg[n_gate][tile_idx][reg_id]) *
                                a_scale_value * b_scale_dwordx4[n_gate][i];
                const float u = static_cast<float>(C_reg[n_up][tile_idx][reg_id]) *
                                a_scale_value * b_scale_dwordx4[n_up][i];
                const float s = row_ok
                    ? deep_gemm::mega::hcu::swiglu_nv(g, u, activation_clamp, fast_math)
                    : 0.0f;
                s_reg[min_tile_m][half][i] = s;
                lane_amax = fmaxf(lane_amax, fabsf(s));
            }
        }
        // Row r sits on lanes {r, r+16, r+32, r+48}. This xor folds those
        // four column groups. It is not the gate/up pair.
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

    // KA-W4A8-QUANT-GROUP: BN/2
    // One scale covers this CTA's 256 fp32 SwiGLU outputs. q is rounded from
    // fp32 s; s is not stored as bf16.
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
        const float scale = fmaxf(row_amax, 1.0e-10f) * (1.0f / 127.0f);
        const float inv_scale = __frcp_rn(scale);
        if (warp_id == 0 && lane_id < 16) {
            y_sf[static_cast<int64_t>(row) * sf_stride + group_idx] = scale;
        }
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint64_t packed = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float qv = fminf(
                    fmaxf(nearbyintf(s_reg[min_tile_m][half][i] * inv_scale), -127.0f),
                    127.0f);
                packed |= (static_cast<uint64_t>(static_cast<uint8_t>(
                               static_cast<int8_t>(qv))) << (i * 8));
            }
            const int n_index = HIP_BLOCK_N * half + warp_n_id * WARP_N + col_id * 8;
            *reinterpret_cast<uint64_t*>(
                y_i8 + static_cast<int64_t>(row) * ih + out_col_base + n_index) = packed;
        }
    }
}

}  // namespace deep_gemm::mega::w4a8
