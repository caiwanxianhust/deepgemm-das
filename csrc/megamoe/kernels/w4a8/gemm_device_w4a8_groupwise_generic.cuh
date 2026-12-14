// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "gemm_device_w4a8_groupwise.cuh"

namespace deep_gemm::mega::w4a8 {

// The caller supplies one M and N tile and a shared A buffer of 8192 bytes.
// size_n is the full N of the packed weights and size_k is the full K of A.
// Each A row has size_k / 256 scales. The output tile has a stride of 512.
__device__ __forceinline__ void gemm_w4a8_bm64_groupwise_tile_generic(
    const int8_t* __restrict__ matrixA,
    const int8_t* __restrict__ matrixB,
    const float* __restrict__ matrixA_scale,
    const float* __restrict__ matrixB_scale,
    int32_t valid_m,
    int size_n,
    int size_k,
    hip_bfloat16* __restrict__ matrixC,
    char* a_lds) {
    if (valid_m <= 0) return;

    using namespace hipc_w4a8;
    using Geom = W4A8WaveGeom<64, 512, 32, 4, 4>;
    using Scalar = __hip_bfloat16;

    constexpr int kBlockK = 64;
    constexpr int kWarpN = 32;
    constexpr int kStages = 2;
    constexpr int kMmaM = 16;
    constexpr int kMmaN = 16;
    constexpr int kGroupSize = 256;
    constexpr int kGroupSteps = kGroupSize / 128;
    constexpr int kMParts = Geom::WARP_M / kMmaM;
    constexpr int kNParts = kWarpN / kMmaN;
    constexpr int kOutputStride = 512;

    const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x / kWarpSize));
    const int lane = threadIdx.x % kWarpSize;
    const int row_id = lane % kMmaM;
    const int col_id = lane / kMmaM;
    const int scale_stride = size_k / kGroupSize;

    union_vec_opt<char, kBlockK / 4> a_reg[kMParts][kStages];
    union_vec_opt<char, kBlockK / 4> b_reg[kNParts][2][kStages];
    intx4 accum[Geom::N_LOOP_NUM][kMParts * kNParts] = {};

    // Match the grouped L2 accumulation: convert the running sum to the
    // next group's scale and round it before accumulating that group's dot.
    auto rescale_at_group_boundary = [&](int step) {
        if (step == 0 || step % kGroupSteps != 0) return;
        const int group = step / kGroupSteps;
        #pragma unroll
        for (int m = 0; m < kMParts; ++m) {
            const int row = m * kMmaM + row_id;
            if (row >= valid_m) continue;

            const float* scales = matrixA_scale + row * scale_stride;
            const float ratio = scales[group - 1] * __frcp_rn(scales[group]);
            const auto ratio_pair = make_float2(ratio, ratio);
            #pragma unroll
            for (int n = 0; n < Geom::N_LOOP_NUM; ++n) {
                #pragma unroll
                for (int part = 0; part < kNParts; ++part) {
                    auto& values = accum[n][m * kNParts + part];
                    #pragma unroll
                    for (int i = 0; i < 4; i += 2) {
                        const auto pair = make_float2(static_cast<float>(values[i]),
                                                      static_cast<float>(values[i + 1]));
                        const auto scaled = w4a8_pk_mul_f32(pair, ratio_pair);
                        values[i] = __float2int_rn(scaled.x);
                        values[i + 1] = __float2int_rn(scaled.y);
                    }
                }
            }
        }
    };

    gemm_nt_marlin_prefill_w4a8<
        false, 0, 0, Geom::N_WAVES, Geom::WARP_M, Geom::HIP_BLOCK_N, kBlockK,
        Geom::WARP_M, kWarpN, kBlockK, kStages, 1, 1, 0, char, Scalar,
        Geom::N_LOOP_NUM, true, 1, 0, true>(
            reinterpret_cast<const char*>(matrixA), reinterpret_cast<const char*>(matrixB),
            a_lds, a_lds, nullptr, const_cast<float*>(matrixB_scale), valid_m,
            a_reg, b_reg, accum, wave, size_k, size_k, 1, 1, size_n, 1, 1,
            0, 0, 0, rescale_at_group_boundary);
    __syncthreads();
    __builtin_amdgcn_sched_barrier(0);

    // Each lane stores eight adjacent BF16 columns. B scale is pre-divided
    // by 16, matching the HIPC unpack convention used by L1 and L2.
    float b_scales[Geom::N_LOOP_NUM][8];
    #pragma unroll
    for (int n = 0; n < Geom::N_LOOP_NUM; ++n) {
        const int col = n * Geom::HIP_BLOCK_N + wave * kWarpN + col_id * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) b_scales[n][i] = matrixB_scale[col + i];
    }
    vmcnt_only_wait(0);

    #pragma unroll
    for (int m = 0; m < kMParts; ++m) {
        const int row = m * kMmaM + row_id;
        if (row >= valid_m) continue;

        const float last_scale = matrixA_scale[row * scale_stride + scale_stride - 1];
        #pragma unroll
        for (int n = 0; n < Geom::N_LOOP_NUM; ++n) {
            vec_element_8<Scalar> packed;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int part = 0; part < kNParts; ++part) {
                    const int value = accum[n][m * kNParts + part][i];
                    const int col_in_lane = i * kNParts + part;
                    const float scaled = static_cast<float>(value) * last_scale * b_scales[n][col_in_lane];
                    packed.data[col_in_lane] = b32_to_b16<Scalar>(scaled);
                }
            }
            const int col = n * Geom::HIP_BLOCK_N + wave * kWarpN + col_id * 8;
            *reinterpret_cast<vec_element_8<Scalar>*>(matrixC + row * kOutputStride + col) = packed;
        }
    }
}

}  // namespace deep_gemm::mega::w4a8
