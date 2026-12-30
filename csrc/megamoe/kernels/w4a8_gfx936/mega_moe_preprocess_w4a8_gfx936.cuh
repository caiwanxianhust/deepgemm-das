// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Prepare and BF16 -> INT8 input quantization / top-k staging for gfx936 W4A8 MegaMoE prefill.
//
// Numerically matches kernels/w4a8/mega_moe_preprocess_int8.cuh:
//   scale = fmaxf(amax, 1.0e-4f) / 127.0f
//   q = clamp(nearbyintf(x / scale), -127, 127)

#include <cstdint>
#include <hip/hip_runtime.h>

#include "../w4a8/hipc_w4a8/w4a8_intrinsics.h"
#include "buffer_layout_w4a8_gfx936.cuh"
#include "packed_math.cuh"

namespace deep_gemm::mega::w4a8_gfx936 {

__device__ __forceinline__ float prep_bf16_to_f32(uint16_t x) {
    return __uint_as_float(static_cast<uint32_t>(x) << 16);
}

__device__ __forceinline__ uint32_t prep_pack4_i8_sum(
    float a, float b, float c, float d, float inv, uint32_t s_p0, uint32_t s_p1, int32_t& rsum)
{
    float2 p0 = gfx936_pk_mul_f32({a, b}, {inv, inv});
    float2 p1 = gfx936_pk_mul_f32({c, d}, {inv, inv});
    int i0 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, p0.x)));
    int i1 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, p0.y)));
    int i2 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, p1.x)));
    int i3 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, p1.y)));
    uint32_t lo, hi, out;
    asm volatile(
        "v_perm_b32 %0, %4, %3, %7\n\t"
        "v_perm_b32 %1, %6, %5, %7\n\t"
        "v_perm_b32 %2, %1, %0, %8\n"
        : "=&v"(lo), "=&v"(hi), "=&v"(out)
        : "v"(i0), "v"(i1), "v"(i2), "v"(i3), "s"(s_p0), "s"(s_p1));
    rsum = __builtin_amdgcn_sdot4(static_cast<int>(out), 0x01010101, rsum, false);
    return out;
}

// Pre-preprocess synchronization and local control buffer reset.
// Waits until all peers retire epoch (ep - 2) before reusing this ring slot.
__launch_bounds__(256, 1)
__global__ void w4a8_gfx936_prepare_kernel(
    LocalWorkHeader* __restrict__ loc,
    const int num_ranks,
    const int num_experts)
{
    const int tid = static_cast<int>(threadIdx.x);
    const uint64_t ep = loc->device_epoch + 1ull;
    if (ep > 2ull && tid < num_ranks) {
        const uint64_t need = ep - 2ull;
        while (__hip_atomic_load(&loc->peers_mb[tid]->retired_epoch,
                                 __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < need) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();

    const uint32_t max_blks = loc->max_blks;
    uint32_t* blk_arr = loc->blk_arrived;
    uint32_t* l1_dn   = loc->l1_done;
    uint32_t* req_q   = loc->req_q;
    for (uint32_t i = uint32_t(tid); i < max_blks; i += 256u) {
        blk_arr[i] = 0u;
        l1_dn[i]   = 0u;
        req_q[i]   = 0u;
    }
    for (int i = tid; i < num_experts; i += 256) {
        loc->send_cnt[i] = 0u;
    }
    if (tid < 16) loc->hf_words[tid] = 0u;
    if (tid == 0) {
        loc->device_epoch = ep;
        loc->ticket_l1    = 0u;
        loc->ticket_l2    = 0u;
        loc->req_tail     = 0u;
        loc->req_head     = 0u;
    }
}

// Wave-per-token BF16 -> INT8 quantization, top-k staging, and expert count histogram.
template <int kH, bool TopkIdxI64, bool TopkWeightsBf16>
__global__ __launch_bounds__(256, 8)
void w4a8_gfx936_preprocess_wave_kernel(
    const uint16_t* __restrict__ x_bf16,
    const void*     __restrict__ topk_idx,
    const void*     __restrict__ topk_weights,
    LocalWorkHeader* __restrict__ loc,
    const UncachedIpcOffsets u_off,
    const int rows,
    const int topk,
    const int num_experts)
{
    constexpr int kFullChunks = kH / 1024;
    constexpr bool kHasHalf   = ((kH % 1024) == 512);
    static_assert(kH % 512 == 0 && kFullChunks >= 1, "kH must be multiple of 512");

    const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x >> 6));
    const int lane = static_cast<int>(threadIdx.x & 63);
    const int row  = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) return;

    const uint32_t slot = static_cast<uint32_t>((loc->device_epoch - 1ull) & 1ull);
    uint8_t*  slot_base  = loc->slot_my_u[slot];
    int8_t*   out_i8     = reinterpret_cast<int8_t*>(slot_base + u_off.off_in_i8);
    float*    out_sf     = reinterpret_cast<float*>(slot_base + u_off.off_in_sf);
    uint64_t* out_sfrsum = reinterpret_cast<uint64_t*>(slot_base + u_off.off_in_sfrsum);
    int64_t*  out_idx    = reinterpret_cast<int64_t*>(slot_base + u_off.off_in_topk_idx);
    float*    out_w      = reinterpret_cast<float*>(slot_base + u_off.off_in_topk_w);

    if (lane < topk) {
        const int64_t roff = int64_t(row) * topk + lane;
        int64_t ge;
        if constexpr (TopkIdxI64) {
            ge = static_cast<const int64_t*>(topk_idx)[roff];
        } else {
            ge = static_cast<int64_t>(static_cast<const int32_t*>(topk_idx)[roff]);
        }
        out_idx[roff] = ge;
        const bool valid_ge = (ge >= 0 && ge < num_experts);
        if (valid_ge) {
            atomicAdd(&loc->send_cnt[ge], 1u);
        }
        float rw = 0.0f;
        if (valid_ge) {
            if constexpr (TopkWeightsBf16) {
                rw = prep_bf16_to_f32(static_cast<const uint16_t*>(topk_weights)[roff]);
            } else {
                rw = static_cast<const float*>(topk_weights)[roff];
            }
        }
        out_w[roff] = rw;
    }

    const uint16_t* xrow = x_bf16 + int64_t(row) * kH;
    intx4 xb[kFullChunks * 2];
    intx4 xh;
    const uint32_t mask7f = __builtin_amdgcn_readfirstlane(0x7fff7fffu);
    uint32_t max_pk = 0u;

    auto upd_amax_i4 = [&](const intx4& v) {
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            const uint32_t m = static_cast<uint32_t>(v[d]) & mask7f;
            asm volatile("v_pk_max_u16 %0, %0, %1\n" : "+v"(max_pk) : "v"(m));
        }
    };

    #pragma unroll
    for (int c = 0; c < kFullChunks; ++c) {
        xb[c * 2 + 0] = *reinterpret_cast<const intx4*>(xrow + c * 1024 + lane * 16);
        xb[c * 2 + 1] = *reinterpret_cast<const intx4*>(xrow + c * 1024 + lane * 16 + 8);
        upd_amax_i4(xb[c * 2 + 0]);
        upd_amax_i4(xb[c * 2 + 1]);
    }
    if constexpr (kHasHalf) {
        // 64 lanes * 8 BF16 (16 B) = 512 elements
        xh = *reinterpret_cast<const intx4*>(xrow + kFullChunks * 1024 + lane * 8);
        upd_amax_i4(xh);
    }

    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        const uint32_t other = __shfl_xor(max_pk, off);
        asm volatile("v_pk_max_u16 %0, %0, %1\n" : "+v"(max_pk) : "v"(other));
    }
    const float amax = __uint_as_float(max(max_pk & 0xffffu, max_pk >> 16) << 16);

    const float sc  = fmaxf(amax, 1.0e-4f) * (1.0f / 127.0f);
    const float inv = __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(__float_as_uint(1.0f / sc))));
    const uint32_t sc_u32_s = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(__float_as_uint(sc)));

    const uint32_t s_p0 = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(0x0c0c0400u));
    const uint32_t s_p1 = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(0x05040100u));
    int8_t* dst_row = out_i8 + int64_t(row) * kH;
    int32_t rsum = 0;

    auto pack8 = [&](const intx4& v) -> uint64_t {
        const uint32_t u0 = static_cast<uint32_t>(v[0]);
        const uint32_t u1 = static_cast<uint32_t>(v[1]);
        const uint32_t u2 = static_cast<uint32_t>(v[2]);
        const uint32_t u3 = static_cast<uint32_t>(v[3]);
        const uint32_t lo = prep_pack4_i8_sum(
            __uint_as_float((u0 & 0xffffu) << 16), __uint_as_float(u0 & 0xffff0000u),
            __uint_as_float((u1 & 0xffffu) << 16), __uint_as_float(u1 & 0xffff0000u),
            inv, s_p0, s_p1, rsum);
        const uint32_t hi = prep_pack4_i8_sum(
            __uint_as_float((u2 & 0xffffu) << 16), __uint_as_float(u2 & 0xffff0000u),
            __uint_as_float((u3 & 0xffffu) << 16), __uint_as_float(u3 & 0xffff0000u),
            inv, s_p0, s_p1, rsum);
        return uint64_t(lo) | (uint64_t(hi) << 32);
    };

    #pragma unroll
    for (int c = 0; c < kFullChunks; ++c) {
        const uint64_t lo8 = pack8(xb[c * 2 + 0]);
        const uint64_t hi8 = pack8(xb[c * 2 + 1]);
        intx4 q16;
        q16[0] = static_cast<int>(lo8);
        q16[1] = static_cast<int>(lo8 >> 32);
        q16[2] = static_cast<int>(hi8);
        q16[3] = static_cast<int>(hi8 >> 32);
        const uint64_t dst_a = reinterpret_cast<uint64_t>(dst_row + c * 1024 + lane * 16);
        asm volatile("global_store_dwordx4 %0, %1, off glc slc\n" :: "v"(dst_a), "v"(q16) : "memory");
    }
    if constexpr (kHasHalf) {
        const uint64_t q8 = pack8(xh);
        const uint64_t dst_a = reinterpret_cast<uint64_t>(dst_row + kFullChunks * 1024 + lane * 8);
        asm volatile("global_store_dwordx2 %0, %1, off glc slc\n" :: "v"(dst_a), "v"(q8) : "memory");
    }
    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        rsum += __shfl_xor(rsum, off);
    }
    if (lane == 0) {
        out_sfrsum[row] = uint64_t(sc_u32_s) | (uint64_t(uint32_t(rsum)) << 32);
        out_sf[row]     = __uint_as_float(sc_u32_s);
    }
}

static inline void launch_w4a8_gfx936_preprocess_int8(
    const void* x_bf16,
    const void* topk_idx,
    const void* topk_weights,
    LocalWorkHeader* loc,
    const UncachedIpcOffsets& u_off,
    const int rows,
    const int hidden,
    const int topk,
    const int num_experts,
    const bool topk_idx_i64,
    const bool topk_weights_bf16,
    hipStream_t stream)
{
    if (rows <= 0) return;
    const dim3 grid((rows + 3) / 4);
    const dim3 block(256);

#define LAUNCH_GFX936_PREP(KH, I64, BF16) \
    hipLaunchKernelGGL( \
        (w4a8_gfx936_preprocess_wave_kernel<KH, I64, BF16>), \
        grid, block, 0, stream, \
        static_cast<const uint16_t*>(x_bf16), topk_idx, topk_weights, \
        loc, u_off, rows, topk, num_experts)

    if (hidden == 5120) {
        if (topk_idx_i64) {
            if (topk_weights_bf16) LAUNCH_GFX936_PREP(5120, true, true);
            else                   LAUNCH_GFX936_PREP(5120, true, false);
        } else {
            if (topk_weights_bf16) LAUNCH_GFX936_PREP(5120, false, true);
            else                   LAUNCH_GFX936_PREP(5120, false, false);
        }
    } else {
        if (topk_idx_i64) {
            if (topk_weights_bf16) LAUNCH_GFX936_PREP(1536, true, true);
            else                   LAUNCH_GFX936_PREP(1536, true, false);
        } else {
            if (topk_weights_bf16) LAUNCH_GFX936_PREP(1536, false, true);
            else                   LAUNCH_GFX936_PREP(1536, false, false);
        }
    }
#undef LAUNCH_GFX936_PREP
}

}  // namespace deep_gemm::mega::w4a8_gfx936
