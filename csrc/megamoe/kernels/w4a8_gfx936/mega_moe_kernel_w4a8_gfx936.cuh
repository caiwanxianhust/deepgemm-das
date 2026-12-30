// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Multi-kernel W4A8 MegaMoE prefill pipeline for Hygon HCU gfx936:
//   - K1:  Routing, P2P input pull, L1 GEMM + SwiGLU, and channel-wise requantization
//   - K2:  L2 GEMM and P2P combine scatter (Int8 / Fp8 / Bf16)
//   - K2b: P2P combine scale push + cross-rank barrier 1 (Int8 / Fp8)
//   - K2c: Standalone cross-rank barrier 1 (Bf16)
//   - K3:  Combine reduction + epoch retirement
//
// Supported shapes:
//   - H=5120, IH=2304, topk=6 / 3
//   - H=1536, IH=1536, topk=16

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp8.h>
#include <cstdint>
#include <type_traits>

#include "../w4a8/hipc_w4a8/w4a8_intrinsics.h"
#include "buffer_layout_w4a8_gfx936.cuh"
#include "packed_math.cuh"

namespace deep_gemm::mega::w4a8_gfx936 {

using float2_t = float __attribute__((ext_vector_type(2)));

// ============================================================================
// Low-level gfx936 ISA & Math Primitives
// ============================================================================
__device__ __forceinline__ vec4_uint make_plain_rsrc(const void* ptr, uint32_t num_bytes) {
    const uint64_t p = reinterpret_cast<uint64_t>(ptr);
    vec4_uint r;
    r[0] = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(p));
    r[1] = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(p >> 32) | 0x00800000u);
    r[2] = __builtin_amdgcn_readfirstlane(num_bytes);
    r[3] = 0x00020000u;
    return r;
}

__device__ __forceinline__ vec4_uint make_a_rsrc(const void* ptr, uint32_t stride, uint32_t rows) {
    const uint64_t p = reinterpret_cast<uint64_t>(ptr);
    vec4_uint r;
    r[0] = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(p));
    r[1] = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(p >> 32));
    r[2] = __builtin_amdgcn_readfirstlane(rows * stride);
    r[3] = 0x00020000u;
    return r;
}

struct S1BReg {
    union {
        vec<int, 2> d;
        vec<char, 8> v;
    };
};

struct S1AReg {
    union {
        intx4 d;
        vec<char, 8> v[2];
    };
};

__device__ __forceinline__ void decode_n32_ob(
    const intx4& packed, uint32_t s_mask_lo, S1BReg b_n1[2])
{
    uint32_t a0, a1, a2, a3;
    asm volatile("v_and_b32 %0, %1, %2" : "=v"(a0) : "v"(packed[0]), "s"(s_mask_lo));
    asm volatile("v_and_b32 %0, %1, %2" : "=v"(a1) : "v"(packed[1]), "s"(s_mask_lo));
    asm volatile("v_and_b32 %0, %1, %2" : "=v"(a2) : "v"(packed[2]), "s"(s_mask_lo));
    asm volatile("v_and_b32 %0, %1, %2" : "=v"(a3) : "v"(packed[3]), "s"(s_mask_lo));
    b_n1[0].d = {static_cast<int>(a0), static_cast<int>(a1)};
    b_n1[1].d = {static_cast<int>(a2), static_cast<int>(a3)};
}

template <bool kFastMath>
__device__ __forceinline__ float swiglu_gfx936(float g, float u, float clamp) {
    g = fminf(g, clamp);
    u = fminf(fmaxf(u, -clamp), clamp);
    if constexpr (kFastMath) {
        return (g * __frcp_rn(1.0f + exp2f(g * (-1.4426950408889634f)))) * u;
    } else {
        return (g / (1.0f + expf(-g))) * u;
    }
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_rne(float a, float b) {
    uint32_t ua = __float_as_uint(a);
    uint32_t ub = __float_as_uint(b);
    ua += 0x7fffu + ((ua >> 16) & 1u);
    ub += 0x7fffu + ((ub >> 16) & 1u);
    return (ua >> 16) | (ub & 0xffff0000u);
}

__device__ __forceinline__ float2_t bf16x2_to_f32x2(uint32_t u) {
    float2_t r;
    r[0] = __uint_as_float((u & 0xffffu) << 16);
    r[1] = __uint_as_float(u & 0xffff0000u);
    return r;
}

__device__ __forceinline__ uint32_t wave_reduce_sum_u32(uint32_t v) {
    v += __shfl_xor(v, 32); v += __shfl_xor(v, 16); v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);  v += __shfl_xor(v, 2);  v += __shfl_xor(v, 1);
    return v;
}

__device__ __forceinline__ uint32_t wave_reduce_min_u32(uint32_t v) {
    v = min(v, __shfl_xor(v, 32)); v = min(v, __shfl_xor(v, 16)); v = min(v, __shfl_xor(v, 8));
    v = min(v, __shfl_xor(v, 4));  v = min(v, __shfl_xor(v, 2));  v = min(v, __shfl_xor(v, 1));
    return v;
}

__device__ __forceinline__ uint32_t pack_f32x4_to_i8x4_noclamp(
    float a, float b, float c, float d, float inv, uint32_t s_p0, uint32_t s_p1)
{
    float2 p0 = gfx936_pk_mul_f32({a, b}, {inv, inv});
    float2 p1 = gfx936_pk_mul_f32({c, d}, {inv, inv});
    int i0 = __float2int_rn(p0.x), i1 = __float2int_rn(p0.y);
    int i2 = __float2int_rn(p1.x), i3 = __float2int_rn(p1.y);
    uint32_t lo, hi, out;
    asm volatile(
        "v_perm_b32 %0, %4, %3, %7\n\t"
        "v_perm_b32 %1, %6, %5, %7\n\t"
        "v_perm_b32 %2, %1, %0, %8\n"
        : "=&v"(lo), "=&v"(hi), "=&v"(out)
        : "v"(i0), "v"(i1), "v"(i2), "v"(i3), "s"(s_p0), "s"(s_p1));
    return out;
}

__device__ __forceinline__ uint32_t pack_f32x4_to_fp8_e4m3x4(
    float a, float b, float c, float d, float inv)
{
    float2 p0 = gfx936_pk_mul_f32({a, b}, {inv, inv});
    float2 p1 = gfx936_pk_mul_f32({c, d}, {inv, inv});
    const auto q0 = __hip_cvt_float2_to_fp8x2(p0, __HIP_SATFINITE, __HIP_E4M3);
    const auto q1 = __hip_cvt_float2_to_fp8x2(p1, __HIP_SATFINITE, __HIP_E4M3);
    return static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16);
}

__device__ __forceinline__ uint32_t pack_f32x4_to_i8x4_noclamp_sum(
    float a, float b, float c, float d, float inv, uint32_t s_p0, uint32_t s_p1, int32_t& rsum)
{
    float2 p0 = gfx936_pk_mul_f32({a, b}, {inv, inv});
    float2 p1 = gfx936_pk_mul_f32({c, d}, {inv, inv});
    int i0 = __float2int_rn(p0.x), i1 = __float2int_rn(p0.y);
    int i2 = __float2int_rn(p1.x), i3 = __float2int_rn(p1.y);
    rsum += (i0 + i1) + (i2 + i3);
    uint32_t lo, hi, out;
    asm volatile(
        "v_perm_b32 %0, %4, %3, %7\n\t"
        "v_perm_b32 %1, %6, %5, %7\n\t"
        "v_perm_b32 %2, %1, %0, %8\n"
        : "=&v"(lo), "=&v"(hi), "=&v"(out)
        : "v"(i0), "v"(i1), "v"(i2), "v"(i3), "s"(s_p0), "s"(s_p1));
    return out;
}

__device__ __forceinline__ int32_t sum_i8x4_sdot4(int word) {
    return __builtin_amdgcn_sdot4(word, 0x01010101, 0, false);
}

__device__ __forceinline__ int rescale_i8x4_noclamp_sum(
    int word, float rt, uint32_t s_p0, uint32_t s_p1, int32_t& rsum)
{
    float f0, f1, f2, f3;
    asm volatile(
        "v_cvt_f32_i32_sdwa %0, sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0\n\t"
        "v_cvt_f32_i32_sdwa %1, sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1\n\t"
        "v_cvt_f32_i32_sdwa %2, sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2\n\t"
        "v_cvt_f32_i32_sdwa %3, sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3\n"
        : "=&v"(f0), "=&v"(f1), "=&v"(f2), "=&v"(f3) : "v"(word));
    return int(pack_f32x4_to_i8x4_noclamp_sum(f0, f1, f2, f3, rt, s_p0, s_p1, rsum));
}

// Cross-rank barrier for up to kMaxRanks = 32 ranks (wave 0 only).
__device__ __forceinline__ void rank_barrier_wave0(
    uint8_t* const* peers_u, int rank, int num_ranks, int bar_id)
{
    const int tid = static_cast<int>(threadIdx.x);
    if (tid >= 64) return;
    if (num_ranks <= 1) {
        __threadfence_system();
        return;
    }
    const int slot = bar_id * kMaxRanks;
    int32_t* my_sig = reinterpret_cast<int32_t*>(peers_u[rank]) + slot;
    __threadfence_system();
    if (tid < num_ranks) {
        int32_t* peer_sig = reinterpret_cast<int32_t*>(peers_u[tid]) + slot;
        atomicAdd_system(my_sig + tid, kBarrierTag);
        atomicSub_system(peer_sig + rank, kBarrierTag);
    }
    while (true) {
        int32_t val = 0;
        if (tid < num_ranks) {
            val = __hip_atomic_load(my_sig + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        val = max(val, __shfl_xor(val, 1));
        val = max(val, __shfl_xor(val, 2));
        val = max(val, __shfl_xor(val, 4));
        val = max(val, __shfl_xor(val, 8));
        val = max(val, __shfl_xor(val, 16));
        if (val <= 0) break;
        __builtin_amdgcn_s_sleep(1);
    }
    __threadfence_system();
}

// ============================================================================
// KERNEL 1: Routing, P2P input pull, L1 GEMM + SwiGLU, and requantization
// ============================================================================
template <int kH, int M_TILES>
__device__ __forceinline__ void l1_768_split4_body(
    const int8_t* __restrict__ matrix_a,
    const int8_t* __restrict__ matrix_b,
    uint32_t b_off0, uint32_t b_off1,
    char* a_lds, int valid_m, int wave,
    intx4 C_reg[2][M_TILES * 2])
{
    static_assert(kH % 256 == 0 && kH >= 512, "kH must be multiple of 256 and >= 512");
    constexpr int K = kH;
    constexpr int kStages = kH / 128;
    constexpr int BM = M_TILES * 16;
    constexpr uint32_t K64_STRIDE = 24576u;

    const int lane = static_cast<int>(threadIdx.x & 63);
    const int row  = lane & 15;
    const int cg   = lane >> 4;
    const vec4_uint ar = make_a_rsrc(matrix_a, static_cast<uint32_t>(K), static_cast<uint32_t>(valid_m));
    const vec4_uint br = make_plain_rsrc(matrix_b, 0x7fffffffu);
    const uint32_t s_mask_lo = __builtin_amdgcn_readfirstlane(0x0f0f0f0fu);
    const int g_row = lane >> 3, src_c16 = (lane & 7) ^ g_row;
    const uint32_t a_vaddr0 = static_cast<uint32_t>(min(wave * 8 + g_row, valid_m - 1) * K + src_c16 * 16);
    const uint32_t a_vaddr1 = static_cast<uint32_t>(min(96 + wave * 8 + g_row, valid_m - 1) * K + src_c16 * 16);
    const uint32_t lds_base = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(a_lds)));
    constexpr uint32_t BUF_STRIDE = static_cast<uint32_t>(BM * 128);
    const uint32_t m0_b0_p0 = __builtin_amdgcn_readfirstlane(lds_base + static_cast<uint32_t>(wave * 1024));
    const uint32_t m0_b0_p1 = __builtin_amdgcn_readfirstlane(lds_base + 12288u + static_cast<uint32_t>(wave * 1024));
    const uint32_t m0_b1_p0 = __builtin_amdgcn_readfirstlane(lds_base + BUF_STRIDE + static_cast<uint32_t>(wave * 1024));
    const uint32_t m0_b1_p1 = __builtin_amdgcn_readfirstlane(lds_base + BUF_STRIDE + 12288u + static_cast<uint32_t>(wave * 1024));
    const uint32_t aoff_kh0 = lds_base + static_cast<uint32_t>(row * 128 + ((cg ^ (row & 7)) * 16));
    const uint32_t aoff_kh1 = lds_base + static_cast<uint32_t>(row * 128 + (((4 + cg) ^ (row & 7)) * 16));
    const uint32_t bv = static_cast<uint32_t>(lane * 16);
    const uint32_t s_boff0 = __builtin_amdgcn_readfirstlane(b_off0);
    const uint32_t s_boff1 = __builtin_amdgcn_readfirstlane(b_off1);

    S1AReg packed_b[2][2];
    S1AReg a[M_TILES];
    S1BReg b_n1[2];

    auto load_a = [&]<int BUF>(int stage) {
        const uint32_t soff = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(stage * 128));
        if constexpr (M_TILES == 8) {
            asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                : : "v"(a_vaddr0), "s"((BUF == 0) ? m0_b0_p0 : m0_b1_p0), "s"(ar), "s"(soff) : "m0", "memory");
            if (wave < 4) asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                : : "v"(a_vaddr1), "s"((BUF == 0) ? m0_b0_p1 : m0_b1_p1), "s"(ar), "s"(soff) : "m0", "memory");
        } else if constexpr (M_TILES == 4) {
            if (wave < 8) asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                : : "v"(a_vaddr0), "s"((BUF == 0) ? m0_b0_p0 : m0_b1_p0), "s"(ar), "s"(soff) : "m0", "memory");
        } else {
            if (wave < 4) asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                : : "v"(a_vaddr0), "s"((BUF == 0) ? m0_b0_p0 : m0_b1_p0), "s"(ar), "s"(soff) : "m0", "memory");
        }
        __builtin_amdgcn_sched_barrier(0);
    };
    auto load_b_one = [&]<int SLOT, int NL>(int k64) {
        const uint32_t soff = __builtin_amdgcn_readfirstlane(
            static_cast<uint32_t>(k64) * K64_STRIDE + ((NL == 0) ? s_boff0 : s_boff1));
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen\n"
            : "=&v"(packed_b[SLOT][NL].d) : "v"(bv), "s"(br), "s"(soff) : "memory");
        __builtin_amdgcn_sched_barrier(0);
    };
    auto read_a_lo = [&]<int BUF, int KH>() {
        const uint32_t off = ((KH == 0) ? aoff_kh0 : aoff_kh1) + static_cast<uint32_t>(BUF) * BUF_STRIDE;
        if constexpr (M_TILES >= 4) {
            asm volatile("ds_read_b128 %0, %4 offset:0\n\tds_read_b128 %1, %4 offset:2048\n\tds_read_b128 %2, %4 offset:4096\n\tds_read_b128 %3, %4 offset:6144\n"
                : "=&v"(a[0].d), "=&v"(a[1].d), "=&v"(a[2].d), "=&v"(a[3].d) : "v"(off) : "memory");
        } else {
            asm volatile("ds_read_b128 %0, %2 offset:0\n\tds_read_b128 %1, %2 offset:2048\n"
                : "=&v"(a[0].d), "=&v"(a[1].d) : "v"(off) : "memory");
        }
        __builtin_amdgcn_sched_barrier(0);
    };
    auto read_a_hi = [&]<int BUF, int KH>() {
        const uint32_t off = ((KH == 0) ? aoff_kh0 : aoff_kh1) + static_cast<uint32_t>(BUF) * BUF_STRIDE;
        asm volatile("ds_read_b128 %0, %4 offset:8192\n\tds_read_b128 %1, %4 offset:10240\n\tds_read_b128 %2, %4 offset:12288\n\tds_read_b128 %3, %4 offset:14336\n"
            : "=&v"(a[4].d), "=&v"(a[5].d), "=&v"(a[6].d), "=&v"(a[7].d) : "v"(off) : "memory");
        __builtin_amdgcn_sched_barrier(0);
    };
    auto mma_range = [&]<int SLOT, int NL, int LO, int HI, bool FIRST>() {
        #pragma unroll
        for (int mi = LO; mi < HI; ++mi) {
            if constexpr (FIRST) {
                intx4 z0 = {0, 0, 0, 0}, z1 = {0, 0, 0, 0};
                C_reg[NL][mi * 2 + 0] = mmac<char>(a[mi].v[0], packed_b[SLOT][NL].v[0], z0);
                C_reg[NL][mi * 2 + 1] = mmac<char>(a[mi].v[0], b_n1[0].v, z1);
            } else {
                C_reg[NL][mi * 2 + 0] = mmac<char>(a[mi].v[0], packed_b[SLOT][NL].v[0], C_reg[NL][mi * 2 + 0]);
                C_reg[NL][mi * 2 + 1] = mmac<char>(a[mi].v[0], b_n1[0].v, C_reg[NL][mi * 2 + 1]);
            }
            C_reg[NL][mi * 2 + 0] = mmac<char>(a[mi].v[1], packed_b[SLOT][NL].v[1], C_reg[NL][mi * 2 + 0]);
            C_reg[NL][mi * 2 + 1] = mmac<char>(a[mi].v[1], b_n1[1].v, C_reg[NL][mi * 2 + 1]);
        }
    };
    auto run_stage = [&]<int BUF, bool FIRST, bool HAS_NEXT>(int s) {
        const int k1 = s * 2 + 1, kn = (s + 1) * 2;
        if constexpr (M_TILES == 8) {
            read_a_lo.template operator()<BUF, 0>();
            asm volatile("s_waitcnt vmcnt(3)" : "+v"(packed_b[0][0].d) :: "memory");
            decode_n32_ob(packed_b[0][0].d, s_mask_lo, b_n1);
            asm volatile("s_waitcnt lgkmcnt(2)" : "+v"(a[0].d), "+v"(a[1].d) :: "memory");
            mma_range.template operator()<0, 0, 0, 2, FIRST>();
            asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(a[2].d), "+v"(a[3].d) :: "memory");
            read_a_hi.template operator()<BUF, 0>();
            mma_range.template operator()<0, 0, 2, 4, FIRST>();
            if constexpr (HAS_NEXT) load_a.template operator()<BUF ^ 1>(s + 1);
            asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(a[4].d), "+v"(a[5].d), "+v"(a[6].d), "+v"(a[7].d) :: "memory");
            mma_range.template operator()<0, 0, 4, 8, FIRST>();
            if constexpr (HAS_NEXT) {
                if (wave < 4) asm volatile("s_waitcnt vmcnt(4)" ::: "memory");
                else          asm volatile("s_waitcnt vmcnt(3)" ::: "memory");
                asm volatile("" : "+v"(packed_b[0][1].d) :: "memory");
            } else {
                asm volatile("s_waitcnt vmcnt(2)" : "+v"(packed_b[0][1].d) :: "memory");
            }
            decode_n32_ob(packed_b[0][1].d, s_mask_lo, b_n1);
            if constexpr (HAS_NEXT) load_b_one.template operator()<0, 0>(kn);
            mma_range.template operator()<0, 1, 0, 4, FIRST>();
            read_a_lo.template operator()<BUF, 1>();
            mma_range.template operator()<0, 1, 4, 8, FIRST>();
            if constexpr (HAS_NEXT) load_b_one.template operator()<0, 1>(kn);

            if constexpr (HAS_NEXT) asm volatile("s_waitcnt vmcnt(3)" : "+v"(packed_b[1][0].d) :: "memory");
            else                    asm volatile("s_waitcnt vmcnt(1)" : "+v"(packed_b[1][0].d) :: "memory");
            decode_n32_ob(packed_b[1][0].d, s_mask_lo, b_n1);
            asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(a[0].d), "+v"(a[1].d), "+v"(a[2].d), "+v"(a[3].d) :: "memory");
            read_a_hi.template operator()<BUF, 1>();
            mma_range.template operator()<1, 0, 0, 4, false>();
            asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(a[4].d), "+v"(a[5].d), "+v"(a[6].d), "+v"(a[7].d) :: "memory");
            mma_range.template operator()<1, 0, 4, 8, false>();
            if constexpr (HAS_NEXT) asm volatile("s_waitcnt vmcnt(2)" : "+v"(packed_b[1][1].d) :: "memory");
            else                    asm volatile("s_waitcnt vmcnt(0)" : "+v"(packed_b[1][1].d) :: "memory");
            decode_n32_ob(packed_b[1][1].d, s_mask_lo, b_n1);
            if constexpr (HAS_NEXT) load_b_one.template operator()<1, 0>(kn + 1);
            mma_range.template operator()<1, 1, 0, 4, false>();
            mma_range.template operator()<1, 1, 4, 8, false>();
            if constexpr (HAS_NEXT) {
                load_b_one.template operator()<1, 1>(kn + 1);
                __syncthreads();
            }
        } else {
            read_a_lo.template operator()<BUF, 0>();
            asm volatile("s_waitcnt vmcnt(1)" : "+v"(packed_b[0][0].d) :: "memory");
            decode_n32_ob(packed_b[0][0].d, s_mask_lo, b_n1);
            load_b_one.template operator()<1, 0>(k1);
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            mma_range.template operator()<0, 0, 0, M_TILES, FIRST>();
            if constexpr (HAS_NEXT) load_a.template operator()<BUF ^ 1>(s + 1);
            asm volatile("s_waitcnt vmcnt(0)" : "+v"(packed_b[0][1].d) :: "memory");
            decode_n32_ob(packed_b[0][1].d, s_mask_lo, b_n1);
            load_b_one.template operator()<1, 1>(k1);
            mma_range.template operator()<0, 1, 0, M_TILES, FIRST>();
            read_a_lo.template operator()<BUF, 1>();
            asm volatile("s_waitcnt vmcnt(1)" : "+v"(packed_b[1][0].d) :: "memory");
            decode_n32_ob(packed_b[1][0].d, s_mask_lo, b_n1);
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            mma_range.template operator()<1, 0, 0, M_TILES, false>();
            asm volatile("s_waitcnt vmcnt(0)" : "+v"(packed_b[1][1].d) :: "memory");
            decode_n32_ob(packed_b[1][1].d, s_mask_lo, b_n1);
            if constexpr (HAS_NEXT) {
                load_b_one.template operator()<0, 0>(kn);
                load_b_one.template operator()<0, 1>(kn);
            }
            mma_range.template operator()<1, 1, 0, M_TILES, false>();
            if constexpr (HAS_NEXT) __syncthreads();
        }
    };

    vmcnt_only_wait(0);
    load_a.template operator()<0>(0);
    load_b_one.template operator()<0, 0>(0);
    load_b_one.template operator()<0, 1>(0);
    if constexpr (M_TILES == 8) {
        load_b_one.template operator()<1, 0>(1);
        load_b_one.template operator()<1, 1>(1);
        asm volatile("s_waitcnt vmcnt(4)" ::: "memory");
    } else {
        asm volatile("s_waitcnt vmcnt(2)" ::: "memory");
    }
    __syncthreads();

    run_stage.template operator()<0, true, true>(0);
    run_stage.template operator()<1, false, true>(1);
    #pragma unroll 1
    for (int s = 2; s < kStages - 2; s += 2) {
        run_stage.template operator()<0, false, true>(s);
        run_stage.template operator()<1, false, true>(s + 1);
    }
    run_stage.template operator()<0, false, true>(kStages - 2);
    run_stage.template operator()<1, false, false>(kStages - 1);
}

// In-place group-384 to channel-wise requantization (IH = 2304 or 1536).
template <int kIH>
__device__ __forceinline__ void requant_g384_inplace_768(
    LocalWorkHeader* __restrict__ loc, int pool_row, int valid_m)
{
    static_assert(kIH % 768 == 0, "kIH must be multiple of 768 (1536, 2304)");
    constexpr int kG = kIH / 384;
    constexpr int kChunks256 = kIH / 256;
    constexpr int kBatches = kChunks256 / 3;

    const int tid = static_cast<int>(threadIdx.x);
    const int qw = tid >> 4;
    const int slane = tid & 15;
    const uint32_t s_p0 = __builtin_amdgcn_readfirstlane(0x0c0c0400u);
    const uint32_t s_p1 = __builtin_amdgcn_readfirstlane(0x05040100u);

    for (int r = qw; r < valid_m; r += 48) {
        const int pr = pool_row + r;
        const float* gs = loc->qs_grp + int64_t(pr) * kG;
        float sc[kG];
        #pragma unroll
        for (int g = 0; g < kG; ++g) {
            uint64_t ga = reinterpret_cast<uint64_t>(gs + g);
            asm volatile("global_load_dword %0, %1, off glc\n" : "=v"(sc[g]) : "v"(ga));
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        float rsc = sc[0];
        #pragma unroll
        for (int g = 1; g < kG; ++g) rsc = fmaxf(rsc, sc[g]);
        const float inv = __frcp_rn(fmaxf(rsc, 1e-10f));

        float rt[kChunks256];
        bool  need[kChunks256];
        #pragma unroll
        for (int c = 0; c < kChunks256; ++c) {
            const int g = (c * 256 + slane * 16) / 384;
            need[c] = (sc[g] < rsc);
            rt[c]   = sc[g] * inv;
        }
        int32_t q_rsum = 0;
        int8_t* rowp = loc->q_buf + int64_t(pr) * kIH + slane * 16;
        #pragma unroll
        for (int b = 0; b < kBatches; ++b) {
            intx4 v0, v1, v2;
            const uint64_t a0 = reinterpret_cast<uint64_t>(rowp + (b * 3 + 0) * 256);
            const uint64_t a1 = reinterpret_cast<uint64_t>(rowp + (b * 3 + 1) * 256);
            const uint64_t a2 = reinterpret_cast<uint64_t>(rowp + (b * 3 + 2) * 256);
            asm volatile("global_load_dwordx4 %0, %1, off glc\n" : "=&v"(v0) : "v"(a0));
            asm volatile("global_load_dwordx4 %0, %1, off glc\n" : "=&v"(v1) : "v"(a1));
            asm volatile("global_load_dwordx4 %0, %1, off glc\n" : "=&v"(v2) : "v"(a2));
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            if (need[b * 3 + 0]) {
                intx4 o0;
                #pragma unroll
                for (int d = 0; d < 4; ++d) o0[d] = rescale_i8x4_noclamp_sum(v0[d], rt[b * 3 + 0], s_p0, s_p1, q_rsum);
                asm volatile("global_store_dwordx4 %0, %1, off\n" :: "v"(a0), "v"(o0));
            } else {
                #pragma unroll
                for (int d = 0; d < 4; ++d) q_rsum += sum_i8x4_sdot4(v0[d]);
            }
            if (need[b * 3 + 1]) {
                intx4 o1;
                #pragma unroll
                for (int d = 0; d < 4; ++d) o1[d] = rescale_i8x4_noclamp_sum(v1[d], rt[b * 3 + 1], s_p0, s_p1, q_rsum);
                asm volatile("global_store_dwordx4 %0, %1, off\n" :: "v"(a1), "v"(o1));
            } else {
                #pragma unroll
                for (int d = 0; d < 4; ++d) q_rsum += sum_i8x4_sdot4(v1[d]);
            }
            if (need[b * 3 + 2]) {
                intx4 o2;
                #pragma unroll
                for (int d = 0; d < 4; ++d) o2[d] = rescale_i8x4_noclamp_sum(v2[d], rt[b * 3 + 2], s_p0, s_p1, q_rsum);
                asm volatile("global_store_dwordx4 %0, %1, off\n" :: "v"(a2), "v"(o2));
            } else {
                #pragma unroll
                for (int d = 0; d < 4; ++d) q_rsum += sum_i8x4_sdot4(v2[d]);
            }
        }
        // Reduce across the 16 slanes handling row pr (XOR 8,4,2,1 never crosses 16-lane sub-warp).
        q_rsum += __shfl_xor(q_rsum, 8);
        q_rsum += __shfl_xor(q_rsum, 4);
        q_rsum += __shfl_xor(q_rsum, 2);
        q_rsum += __shfl_xor(q_rsum, 1);
        if (slane == 0) {
            loc->qs_sfrsum[pr] = uint64_t(__float_as_uint(rsc)) | (uint64_t(uint32_t(q_rsum)) << 32);
        }
    }
}

// Dynamic-chunk P2P input pull into the local L1 staging buffer.
template <int kH>
__device__ __forceinline__ void run_pull_dyn_1rtt_768(
    const uint64_t* s_peers_u,
    const uint32_t* smem_rcnt,
    const uint32_t* smem_roff,
    const int32_t*  s_cnt,
    const int32_t*  s_blk_pref,
    LocalWorkHeader* __restrict__ loc,
    const UncachedIpcOffsets& u_off,
    const int num_ranks,
    const int epr,
    const uint32_t recv_tot,
    const int lane)
{
    if (recv_tot == 0u) return;
    constexpr int kFullChunks = kH / 1024;
    constexpr bool kHasHalf   = ((kH % 1024) == 512);
    static_assert(kH % 512 == 0 && kFullChunks >= 1, "kH must be multiple of 512");
    constexpr uint32_t kPullChunk = (kH == 1536) ? 16u : 8u;

    const uint32_t nr_u  = static_cast<uint32_t>(num_ranks);
    const uint32_t epr_u = static_cast<uint32_t>(epr);
    int8_t*   const l1_tok_i8     = loc->l1_tok_i8;
    uint64_t* const l1_tok_sfrsum = loc->l1_tok_sfrsum;
    uint32_t* const l1_meta       = loc->l1_meta;
    uint32_t* const blk_arrived   = loc->blk_arrived;

    int cur_e = -1, cur_blk_base = 0, cached_e = -1;
    uint32_t e_start = 0u, e_stop = 0u, stored_rcnt = 0u;

    auto claim_chunk = [&](uint32_t& out_tok, uint32_t& out_end) -> bool {
        uint32_t c0 = 0u;
        if (lane == 0) {
            c0 = __hip_atomic_fetch_add(&loc->hf_words[HF_PULL_TICKET], kPullChunk,
                                        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        c0 = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(c0)));
        if (c0 >= recv_tot) return false;
        out_tok = c0;
        out_end = min(recv_tot, c0 + kPullChunk);
        return true;
    };

    auto resolve_tok = [&](uint32_t tok_idx, int& out_pool_row, uint32_t& out_gblk,
                           const uint8_t*& out_peer, uint32_t& out_pack_idx) -> bool {
        if (tok_idx >= recv_tot) return false;
        while (tok_idx >= e_stop) {
            if (++cur_e >= epr) return false;
            cur_blk_base = s_blk_pref[cur_e];
            e_start = e_stop;
            e_stop += static_cast<uint32_t>(s_cnt[cur_e]);
        }
        const uint32_t tok_in_e = tok_idx - e_start;
        out_pool_row = cur_blk_base * 128 + static_cast<int>(tok_in_e);
        out_gblk     = static_cast<uint32_t>(cur_blk_base) + (tok_in_e >> 7);
        if (cached_e != cur_e) {
            cached_e = cur_e;
            stored_rcnt = (lane < static_cast<int>(nr_u))
                ? smem_rcnt[uint32_t(lane) * epr_u + uint32_t(cur_e)]
                : 0u;
        }
        uint32_t rem_c = stored_rcnt, off_in_r = 0u, slot = tok_in_e;
        uint32_t cur_r = 0u, idx_in_r = 0u;
        while (true) {
            const uint32_t act  = (rem_c > 0u) ? 1u : 0u;
            const uint32_t minv = (rem_c > 0u) ? rem_c : 0xffffffffu;
            const uint32_t nact = wave_reduce_sum_u32(act);
            const uint32_t len  = wave_reduce_min_u32(minv);
            const uint32_t nrd  = len * nact;
            if (slot < nrd) {
                const uint32_t rnd = slot / nact;
                const uint32_t sir = (slot + rnd) % nact;
                uint64_t m = __ballot(rem_c > 0u);
                for (uint32_t s = 0; s < sir; ++s) m &= (m - 1ull);
                cur_r = static_cast<uint32_t>(__ffsll(static_cast<long long>(m)) - 1);
                idx_in_r = off_in_r + rnd;
                break;
            }
            slot -= nrd;
            off_in_r += len;
            rem_c = (rem_c > len) ? (rem_c - len) : 0u;
        }
        out_peer     = reinterpret_cast<const uint8_t*>(s_peers_u[cur_r]);
        out_pack_idx = smem_roff[cur_r * epr_u + uint32_t(cur_e)] + idx_in_r;
        return true;
    };

    uint32_t tok_idx = 0u, chunk_end = 0u;
    if (!claim_chunk(tok_idx, chunk_end)) return;

    int pool_row = 0;
    uint32_t gblk = 0u, pack_idx = 0u;
    const uint8_t* peer = nullptr;
    if (!resolve_tok(tok_idx, pool_row, gblk, peer, pack_idx)) return;

    uint32_t packed = 0u;
    {
        const uint64_t p_addr = reinterpret_cast<uint64_t>(peer + u_off.off_send_packed)
                              + uint64_t(pack_idx) * 4ull;
        asm volatile("global_load_dword %0, %1, off glc slc\n\ts_waitcnt vmcnt(0)\n"
                     : "=&v"(packed) : "v"(p_addr) : "memory");
    }

    const int tail_offset = kFullChunks * 1024 - lane * 8;
    bool has_pend = false;
    uint32_t pend_gblk = 0u, pend_meta = 0u;
    int pend_pool_row = 0;
    uint64_t pend_sfrsum = 0ull;
    uint64_t pend_dst_base = 0ull;
    intx4 pend_buf[kFullChunks];
    uint64_t pend_tail = 0ull;

    auto store_pend = [&]() {
        if (!has_pend) return;
        #pragma unroll
        for (int c = 0; c < kFullChunks; ++c) {
            const uint64_t d = pend_dst_base + uint64_t(c) * 1024ull;
            asm volatile("global_store_dwordx4 %0, %1, off glc slc\n" :: "v"(d), "v"(pend_buf[c]) : "memory");
        }
        if constexpr (kHasHalf) {
            const uint64_t d = pend_dst_base + tail_offset;
            asm volatile("global_store_dwordx2 %0, %1, off glc slc\n" :: "v"(d), "v"(pend_tail) : "memory");
        }
        if (lane == 0) {
            const uint64_t sf_d = reinterpret_cast<uint64_t>(l1_tok_sfrsum + pend_pool_row);
            const uint64_t mt_d = reinterpret_cast<uint64_t>(l1_meta + pend_pool_row);
            asm volatile("global_store_dwordx2 %0, %1, off glc slc\n" :: "v"(sf_d), "v"(pend_sfrsum) : "memory");
            asm volatile("global_store_dword %0, %1, off glc slc\n"   :: "v"(mt_d), "v"(pend_meta)   : "memory");
        }
    };
    auto release_pend = [&]() {
        if (has_pend && lane == 0) {
            __hip_atomic_fetch_add(blk_arrived + pend_gblk, 1u,
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
        has_pend = false;
    };

    while (true) {
        uint32_t nxt_tok_idx = tok_idx + 1u;
        bool has_next = (nxt_tok_idx < chunk_end);
        if (!has_next) has_next = claim_chunk(nxt_tok_idx, chunk_end);

        int nxt_pool_row = 0;
        uint32_t nxt_gblk = 0u, nxt_pack_idx = 0u, nxt_packed = 0u;
        const uint8_t* nxt_peer = nullptr;
        if (has_next) {
            has_next = resolve_tok(nxt_tok_idx, nxt_pool_row, nxt_gblk, nxt_peer, nxt_pack_idx);
        }

        const uint32_t src_tok = (packed >> kMetaTokShift) & kMetaTokMask;
        store_pend();
        __builtin_amdgcn_sched_barrier(0);

        const uint64_t src_base = reinterpret_cast<uint64_t>(peer + u_off.off_in_i8)
                                + int64_t(src_tok) * kH + lane * 16;
        intx4 next_buf[kFullChunks];
        #pragma unroll
        for (int c = 0; c < kFullChunks; ++c) {
            const uint64_t a = src_base + uint64_t(c) * 1024ull;
            asm volatile("global_load_dwordx4 %0, %1, off glc slc\n"
                         : "=&v"(next_buf[c]) : "v"(a) : "memory");
        }
        uint64_t next_tail = 0ull;
        if constexpr (kHasHalf) {
            asm volatile("global_load_dwordx2 %0, %1, off glc slc\n"
                         : "=&v"(next_tail) : "v"(src_base + tail_offset) : "memory");
        }
        uint64_t next_sfrsum = 0ull;
        if (lane == 0) {
            const uint64_t sf_a = reinterpret_cast<uint64_t>(peer + u_off.off_in_sfrsum)
                                + uint64_t(src_tok) * 8ull;
            asm volatile("global_load_dwordx2 %0, %1, off glc slc\n"
                         : "=&v"(next_sfrsum) : "v"(sf_a) : "memory");
        }
        if (has_next) {
            const uint64_t np_addr = reinterpret_cast<uint64_t>(nxt_peer + u_off.off_send_packed)
                                   + uint64_t(nxt_pack_idx) * 4ull;
            asm volatile("global_load_dword %0, %1, off glc slc\n"
                         : "=&v"(nxt_packed) : "v"(np_addr) : "memory");
        }
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (kHasHalf) {
            asm volatile("s_waitcnt vmcnt(0)\n"
                         : "+v"(next_buf[0]), "+v"(next_tail),
                           "+v"(next_sfrsum), "+v"(nxt_packed) :: "memory");
            pend_tail = next_tail;
        } else {
            asm volatile("s_waitcnt vmcnt(0)\n"
                         : "+v"(next_buf[0]), "+v"(next_buf[1]), "+v"(next_buf[2]),
                           "+v"(next_buf[3]), "+v"(next_buf[4]),
                           "+v"(next_sfrsum), "+v"(nxt_packed) :: "memory");
        }
        __builtin_amdgcn_sched_barrier(0);
        release_pend();

        pend_dst_base = reinterpret_cast<uint64_t>(l1_tok_i8 + int64_t(pool_row) * kH + lane * 16);
        #pragma unroll
        for (int c = 0; c < kFullChunks; ++c) pend_buf[c] = next_buf[c];
        pend_sfrsum   = next_sfrsum;
        pend_meta     = packed;
        pend_pool_row = pool_row;
        pend_gblk     = gblk;
        has_pend      = true;
        if (!has_next) break;
        tok_idx  = nxt_tok_idx;
        pool_row = nxt_pool_row;
        gblk     = nxt_gblk;
        peer     = nxt_peer;
        packed   = nxt_packed;
    }
    store_pend();
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    release_pend();
}

template <int kH, int kIH, int kTopk, bool kFastMath>
__launch_bounds__(768, 1)
__global__ void w4a8_gfx936_k1_pull_l1_tailscav(
    const int8_t*    __restrict__ w13_tmaj,
    const float*     __restrict__ w13s_tmaj,
    LocalWorkHeader* __restrict__ loc,
    const UncachedIpcOffsets u_off,
    const int rank,
    const int num_ranks,
    const int epr,
    const int P_pull,
    const int P_hot,
    const int T,
    const float clamp)
{
    constexpr int kG = kIH / 384;
    constexpr int64_t kW13GStride = int64_t(kH / 64) * 24ll * 1024ll;

    alignas(16) __shared__ char a_lds[32768];
    __shared__ float    sm_as[128];
    __shared__ int32_t  sm_b8[128];
    __shared__ int32_t  s_cnt[kMaxEPR], s_row128[kMaxEPR];
    __shared__ int32_t  s_blk_pref[kMaxEPR + 1];
    __shared__ uint32_t s_ticket;
    __shared__ uint32_t s_sm_idx;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int row_id = lane & 15, col_id = lane >> 4;
    const int active_etot = num_ranks * epr;

    // Assign logical CTA entry ID so active resident CTAs claim routing/pull roles first.
    if (tid == 0) {
        s_sm_idx = __hip_atomic_fetch_add(&loc->hf_words[HF_ENTRY_ID], 1u,
                                          __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    const uint32_t sm_idx = s_sm_idx;

    const uint32_t slot = static_cast<uint32_t>((loc->device_epoch - 1ull) & 1ull);
    uint8_t* const* peers_u = loc->slot_peers_u[slot];
    uint8_t*        my_u    = loc->slot_my_u[slot];

    // ---- Phase 1A: Prefix sum send_cnt and push recv_cnt / recv_src_off ----
    if (sm_idx == 0u) {
        uint64_t* s_peers_u = reinterpret_cast<uint64_t*>(a_lds);
        uint32_t* s_wsum    = reinterpret_cast<uint32_t*>(a_lds + 256);
        if (tid < num_ranks) s_peers_u[tid] = reinterpret_cast<uint64_t>(peers_u[tid]);
        __syncthreads();

        uint32_t running_off = 0u;
        for (int base = 0; base < active_etot; base += 256) {
            if (tid < 256) {
                const int idx = base + tid;
                const uint32_t c_val = (idx < active_etot) ? loc->send_cnt[idx] : 0u;
                uint32_t inc = c_val;
                #pragma unroll
                for (int d = 1; d < 64; d <<= 1) {
                    const uint32_t p = __shfl_up(inc, d, 64);
                    if (lane >= d) inc += p;
                }
                if (lane == 63) s_wsum[wave] = inc;
            }
            __syncthreads();
            if (tid < 256) {
                const int idx = base + tid;
                const uint32_t c_val = (idx < active_etot) ? loc->send_cnt[idx] : 0u;
                uint32_t inc = c_val;
                #pragma unroll
                for (int d = 1; d < 64; d <<= 1) {
                    const uint32_t p = __shfl_up(inc, d, 64);
                    if (lane >= d) inc += p;
                }
                uint32_t wbase = running_off;
                for (int w = 0; w < wave; ++w) wbase += s_wsum[w];
                const uint32_t exc = wbase + inc - c_val;
                if (idx < active_etot) {
                    loc->send_off[idx] = exc;
                    loc->send_cur[idx] = exc;
                    const int dst_r = idx / epr;
                    const int le    = idx - dst_r * epr;
                    uint8_t* dst_u = reinterpret_cast<uint8_t*>(s_peers_u[dst_r]);
                    const uint64_t roff_a = reinterpret_cast<uint64_t>(
                        reinterpret_cast<uint32_t*>(dst_u + u_off.off_recv_src_off) + rank * epr + le);
                    const uint64_t rcnt_a = reinterpret_cast<uint64_t>(
                        reinterpret_cast<uint32_t*>(dst_u + u_off.off_recv_cnt) + rank * epr + le);
                    asm volatile("global_store_dword %0, %1, off glc slc\n" :: "v"(roff_a), "v"(exc)   : "memory");
                    asm volatile("global_store_dword %0, %1, off glc slc\n" :: "v"(rcnt_a), "v"(c_val) : "memory");
                }
            }
            running_off += s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
            __syncthreads();
        }
        // Wait for all waves to complete send_cur / recv_cnt / recv_src_off stores.
        asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
        __syncthreads();
        if (tid == 0) {
            loc->send_off[active_etot] = running_off;
            __threadfence_system();
            __hip_atomic_store(&loc->hf_words[HF_P1_READY], 1u,
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    if (tid == 0) {
        while (__hip_atomic_load(&loc->hf_words[HF_P1_READY],
                                 __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == 0u) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    asm volatile("buffer_wbinvl1_vol\n\ts_dcache_inv\n\ts_waitcnt lgkmcnt(0)\n" ::: "memory");

    // ---- Phase 1B: Dynamic-chunk send_packed scatter ----
    const uint32_t tot_pairs = static_cast<uint32_t>(T * kTopk);
    constexpr uint32_t kSpChunk = 768u;
    const uint32_t tot_sp_chunks = (tot_pairs + kSpChunk - 1u) / kSpChunk;
    {
        const int64_t* topk_idx = reinterpret_cast<const int64_t*>(my_u + u_off.off_in_topk_idx);
        uint32_t* send_packed   = reinterpret_cast<uint32_t*>(my_u + u_off.off_send_packed);
        const uint32_t rank_bits = static_cast<uint32_t>(rank) << kMetaRankShift;
        uint32_t sp_done_here = 0u;
        while (true) {
            if (tid == 0) {
                s_ticket = __hip_atomic_fetch_add(&loc->hf_words[HF_SP_TICKET], 1u,
                                                  __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            __syncthreads();
            const uint32_t ck = s_ticket;
            __syncthreads();
            if (ck >= tot_sp_chunks) break;
            const uint32_t idx = ck * kSpChunk + static_cast<uint32_t>(tid);
            if (idx < tot_pairs) {
                const int64_t ge = topk_idx[idx];
                if (ge >= 0 && ge < active_etot) {
                    const uint32_t tok = idx / static_cast<uint32_t>(kTopk);
                    const uint32_t k   = idx - tok * static_cast<uint32_t>(kTopk);
                    const uint32_t pos = atomicAdd(&loc->send_cur[ge], 1u);
                    const uint32_t val = rank_bits | (tok << kMetaTokShift) | k;
                    const uint64_t sp_a = reinterpret_cast<uint64_t>(send_packed + pos);
                    asm volatile("global_store_dword %0, %1, off glc slc\n" :: "v"(sp_a), "v"(val) : "memory");
                }
            }
            ++sp_done_here;
        }
        asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
        __syncthreads();
        if (tid == 0 && sp_done_here > 0u) {
            __threadfence_system();
            __hip_atomic_fetch_add(&loc->hf_words[HF_SP_DONE], sp_done_here,
                                   __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    // ---- Phase 1B2: Cross-rank barrier 0 and expert metadata prefix sums ----
    if (sm_idx == 0u) {
        if (tid == 0) {
            while (__hip_atomic_load(&loc->hf_words[HF_SP_DONE],
                                     __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < tot_sp_chunks) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
        __syncthreads();
        rank_barrier_wave0(peers_u, rank, num_ranks, 0);
        __syncthreads();

        uint32_t* s_rcnt = reinterpret_cast<uint32_t*>(a_lds);
        int32_t*  s_wblk = reinterpret_cast<int32_t*>(a_lds + 4096);
        int32_t*  s_wtok = reinterpret_cast<int32_t*>(a_lds + 4128);
        const uint32_t* my_rcnt = reinterpret_cast<const uint32_t*>(my_u + u_off.off_recv_cnt);
        for (int i = tid; i < active_etot; i += 768) s_rcnt[i] = my_rcnt[i];
        __syncthreads();

        int32_t c = 0, nb = 0, inc_b = 0, inc_c = 0;
        if (tid < 128) {
            if (tid < epr) {
                for (int r = 0; r < num_ranks; ++r) c += static_cast<int32_t>(s_rcnt[r * epr + tid]);
            }
            nb = (tid < epr) ? ((c + 127) >> 7) : 0;
            inc_b = nb;
            inc_c = c;
            #pragma unroll
            for (int d = 1; d < 64; d <<= 1) {
                const int32_t pb = __shfl_up(inc_b, d, 64);
                const int32_t pc = __shfl_up(inc_c, d, 64);
                if (lane >= d) { inc_b += pb; inc_c += pc; }
            }
            if (lane == 63) {
                s_wblk[wave] = inc_b;
                s_wtok[wave] = inc_c;
            }
        }
        __syncthreads();
        if (tid < 128) {
            const int32_t base_b = (wave == 1) ? s_wblk[0] : 0;
            const int32_t base_c = (wave == 1) ? s_wtok[0] : 0;
            const int32_t exc_b  = base_b + inc_b - nb;
            const int32_t exc_c  = base_c + inc_c - c;
            if (tid < epr) {
                loc->exp_cnt[tid]      = c;
                loc->exp_row128[tid]   = exc_b * 128;
                loc->exp_blk_pref[tid] = exc_b;
                loc->exp_tok_pref[tid] = exc_c;
            }
            if (tid == epr - 1) {
                const int32_t tot_b = base_b + inc_b;
                const int32_t tot_c = base_c + inc_c;
                loc->exp_blk_pref[epr]     = tot_b;
                loc->exp_tok_pref[epr]     = tot_c;
                loc->hf_words[HF_TOT_BLKS] = static_cast<uint32_t>(tot_b);
                loc->hf_words[HF_RECV_TOT] = static_cast<uint32_t>(tot_c);
            }
        }
        // Wait for waves 0..1 to complete expert metadata stores.
        asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            __hip_atomic_store(&loc->hf_words[HF_PULL_READY], 1u,
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    if (tid == 0) {
        while (__hip_atomic_load(&loc->hf_words[HF_PULL_READY],
                                 __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == 0u) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    asm volatile("buffer_wbinvl1_vol\n\ts_dcache_inv\n\ts_waitcnt lgkmcnt(0)\n" ::: "memory");

    const int total_blks    = static_cast<int>(loc->hf_words[HF_TOT_BLKS]);
    const uint32_t recv_tot = loc->hf_words[HF_RECV_TOT];
    if (total_blks <= 0) return;

    if (tid < epr) {
        s_cnt[tid]      = loc->exp_cnt[tid];
        s_row128[tid]   = loc->exp_row128[tid];
        s_blk_pref[tid] = loc->exp_blk_pref[tid];
    }
    if (tid == 0) s_blk_pref[epr] = total_blks;
    __syncthreads();

    const int P_raw = (P_hot > P_pull && int64_t(recv_tot) * 100ll > int64_t(T) * kTopk * 115ll)
                    ? P_hot : P_pull;
    const uint32_t P_eff = (recv_tot > 0u)
        ? static_cast<uint32_t>(max(1, min(P_raw, static_cast<int>(gridDim.x))))
        : 0u;

    // ---- Phase 1C: P2P input pull ----
    if (sm_idx < P_eff) {
        uint64_t* s_peers_u = reinterpret_cast<uint64_t*>(a_lds);                 // 256 B
        uint32_t* smem_rcnt = reinterpret_cast<uint32_t*>(a_lds + 256);           // 4096 B
        uint32_t* smem_roff = reinterpret_cast<uint32_t*>(a_lds + 256 + 4096);    // 4096 B

        if (tid < num_ranks) s_peers_u[tid] = reinterpret_cast<uint64_t>(peers_u[tid]);
        const uint32_t* my_rcnt = reinterpret_cast<const uint32_t*>(my_u + u_off.off_recv_cnt);
        const uint32_t* my_roff = reinterpret_cast<const uint32_t*>(my_u + u_off.off_recv_src_off);
        for (int i = tid; i < active_etot; i += 768) {
            smem_rcnt[i] = my_rcnt[i];
            smem_roff[i] = my_roff[i];
        }
        __syncthreads();

        run_pull_dyn_1rtt_768<kH>(
            s_peers_u, smem_rcnt, smem_roff, s_cnt, s_blk_pref,
            loc, u_off, num_ranks, epr, recv_tot, lane);
        __syncthreads();
        asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
    }

    // ---- Phase 1D: L1 GEMM + SwiGLU + group-384 quantization ----
    const uint32_t total_l1_tasks = static_cast<uint32_t>(total_blks * kG);

    auto run_l1_body = [&]<int M_TILES>(
        const int8_t* ap, const uint64_t* asp_rs, const int8_t* wb,
        const float* ws_g, const float* ws_u,
        int g_idx, int valid_m, int8_t* yi, float* ys)
    {
        intx4 C_reg[2][M_TILES * 2];
        l1_768_split4_body<kH, M_TILES>(
            ap, wb, uint32_t(wave * 1024), uint32_t((12 + wave) * 1024),
            a_lds, valid_m, wave, C_reg);

        float bg[8], bu[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) { bg[i] = ws_g[i]; bu[i] = ws_u[i]; }
        uint64_t as_rs_tmp = 0ull;
        if (tid < valid_m) as_rs_tmp = asp_rs[tid];
        vmcnt_only_wait(0);
        if (tid < M_TILES * 16) {
            sm_as[tid] = __uint_as_float(static_cast<uint32_t>(as_rs_tmp));
            sm_b8[tid] = static_cast<int32_t>(static_cast<uint32_t>(as_rs_tmp >> 32)) << 3;
        }
        __syncthreads();

        float sr[M_TILES][8], part[M_TILES];
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            float lm = 0.f;
            const int row = mi * 16 + row_id;
            if (row < valid_m) {
                const float  as = sm_as[row];
                const float2 ap2 = {as, as};
                const int32_t b8 = sm_b8[row];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int32_t g0 = C_reg[0][mi * 2][r];
                    int32_t g1 = C_reg[0][mi * 2 + 1][r];
                    int32_t u0 = C_reg[1][mi * 2][r];
                    int32_t u1 = C_reg[1][mi * 2 + 1][r];
                    g0 = g0 - g1; g1 = g1 - b8;
                    u0 = u0 - u1; u1 = u1 - b8;
                    float2 gp = {float(g0), float(g1)};
                    float2 up = {float(u0), float(u1)};
                    gp = gfx936_pk_mul_f32(gfx936_pk_mul_f32(gp, {bg[r * 2], bg[r * 2 + 1]}), ap2);
                    up = gfx936_pk_mul_f32(gfx936_pk_mul_f32(up, {bu[r * 2], bu[r * 2 + 1]}), ap2);
                    const float s0 = swiglu_gfx936<kFastMath>(gp.x, up.x, clamp);
                    const float s1 = swiglu_gfx936<kFastMath>(gp.y, up.y, clamp);
                    sr[mi][r * 2]     = s0;
                    sr[mi][r * 2 + 1] = s1;
                    lm = fmaxf(lm, fmaxf(fabsf(s0), fabsf(s1)));
                }
            }
            lm = fmaxf(lm, __shfl_xor(lm, 16));
            lm = fmaxf(lm, __shfl_xor(lm, 32));
            part[mi] = lm;
        }
        __syncthreads();
        float* sa = reinterpret_cast<float*>(a_lds);
        if (lane < 16) {
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) sa[wave * 128 + mi * 16 + row_id] = part[mi];
        }
        __syncthreads();
        if (tid < M_TILES * 16) {
            if (tid < valid_m) {
                float rm = 0.f;
                #pragma unroll
                for (int w = 0; w < 12; ++w) rm = fmaxf(rm, sa[w * 128 + tid]);
                const float sc = fmaxf(rm, 1e-10f) * (1.f / 127.f);
                sa[12 * 128 + tid] = __frcp_rn(sc);
                ys[int64_t(tid) * kG + g_idx] = sc;
            } else {
                sa[12 * 128 + tid] = 0.f;
            }
        }
        __syncthreads();
        const int oc = g_idx * 384 + wave * 32 + col_id * 8;
        const uint32_t sp0 = __builtin_amdgcn_readfirstlane(0x0c0c0400u);
        const uint32_t sp1 = __builtin_amdgcn_readfirstlane(0x05040100u);
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            const int row = mi * 16 + row_id;
            if (row < valid_m) {
                const float inv = sa[12 * 128 + row];
                const uint32_t lo = pack_f32x4_to_i8x4_noclamp(sr[mi][0], sr[mi][1], sr[mi][2], sr[mi][3], inv, sp0, sp1);
                const uint32_t hi = pack_f32x4_to_i8x4_noclamp(sr[mi][4], sr[mi][5], sr[mi][6], sr[mi][7], inv, sp0, sp1);
                const uint64_t pk = uint64_t(lo) | (uint64_t(hi) << 32);
                const uint64_t addr = reinterpret_cast<uint64_t>(yi + int64_t(row) * kIH + oc);
                asm volatile("global_store_dwordx2 %0, %1, off\n" :: "v"(addr), "v"(pk));
            }
        }
    };

    while (true) {
        if (tid == 0) s_ticket = atomicAdd(&loc->ticket_l1, 1u);
        __syncthreads();
        const uint32_t t = s_ticket;
        if (t >= total_l1_tasks) break;

        const int gb = static_cast<int>(t / uint32_t(kG));
        int lo = 0, hi = epr;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (s_blk_pref[mid] <= gb) lo = mid;
            else hi = mid;
        }
        const int e     = lo;
        const int nm    = s_blk_pref[e + 1] - s_blk_pref[e];
        const int rem   = static_cast<int>(t) - s_blk_pref[e] * kG;
        const int g_idx = rem / nm;
        const int m_blk = rem - g_idx * nm;
        const int gblk  = s_blk_pref[e] + m_blk;
        const int valid_m = min(128, s_cnt[e] - m_blk * 128);
        const int pr    = s_row128[e] + m_blk * 128;

        if (tid == 0) {
            while (__hip_atomic_load(&loc->blk_arrived[gblk], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)
                   < static_cast<uint32_t>(valid_m)) {
                __builtin_amdgcn_s_sleep(2);
            }
        }
        __syncthreads();

        const int8_t*   ap     = loc->l1_tok_i8 + int64_t(pr) * kH;
        const uint64_t* asp_rs = loc->l1_tok_sfrsum + pr;
        const int8_t*   wb     = w13_tmaj + (int64_t(e) * kG + g_idx) * kW13GStride;
        const float*    ws     = w13s_tmaj + (int64_t(e) * kG + g_idx) * 768ll;
        int8_t*         yi     = loc->q_buf + int64_t(pr) * kIH;
        float*          ys     = loc->qs_grp + int64_t(pr) * kG;

        if (valid_m <= 32) {
            run_l1_body.template operator()<2>(ap, asp_rs, wb, ws + wave * 32 + col_id * 8, ws + 384 + wave * 32 + col_id * 8, g_idx, valid_m, yi, ys);
        } else if (valid_m <= 64) {
            run_l1_body.template operator()<4>(ap, asp_rs, wb, ws + wave * 32 + col_id * 8, ws + 384 + wave * 32 + col_id * 8, g_idx, valid_m, yi, ys);
        } else {
            run_l1_body.template operator()<8>(ap, asp_rs, wb, ws + wave * 32 + col_id * 8, ws + 384 + wave * 32 + col_id * 8, g_idx, valid_m, yi, ys);
        }

        vmcnt_only_wait(0);
        __syncthreads();
        if (tid == 0) {
            const uint32_t prev = __hip_atomic_fetch_add(&loc->l1_done[gblk], 1u,
                                                         __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (prev == static_cast<uint32_t>(kG - 1)) {
                const uint32_t qidx = __hip_atomic_fetch_add(&loc->req_tail, 1u,
                                                             __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                // Encode (gblk + 1) << 8 | valid_m so valid entries are non-zero.
                __hip_atomic_store(&loc->req_q[qidx],
                                   (static_cast<uint32_t>(gblk + 1) << 8) | static_cast<uint32_t>(valid_m),
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        __syncthreads();
    }

    // Drain pending channel-wise requantization queue entries.
    while (true) {
        if (tid == 0) {
            const uint32_t h = atomicAdd(&loc->req_head, 1u);
            if (h >= static_cast<uint32_t>(total_blks)) {
                s_ticket = 0xffffffffu;
            } else {
                uint32_t item;
                while ((item = __hip_atomic_load(&loc->req_q[h], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)) == 0u) {
                    __builtin_amdgcn_s_sleep(1);
                }
                s_ticket = item;
            }
        }
        __syncthreads();
        const uint32_t item = s_ticket;
        if (item == 0xffffffffu) break;
        const int gblk    = static_cast<int>((item >> 8) - 1u);
        const int valid_m = static_cast<int>(item & 0xffu);
        requant_g384_inplace_768<kIH>(loc, gblk * 128, valid_m);
        __syncthreads();
    }
}

// ============================================================================
// KERNEL 2: L2 GEMM and P2P combine scatter (Int8 / Fp8 / Bf16)
// ============================================================================
template <int kH, int kIH, int kTopk, CombineDtype kComb, int M_TILES>
__device__ __forceinline__ void l2_v17_scatter_v2_body(
    const int8_t*   __restrict__ q_ptr,
    const int8_t*   __restrict__ w_tile,
    const uint64_t* __restrict__ qs_rs_ptr,
    const float*    __restrict__ ws_tile,
    LocalWorkHeader* __restrict__ loc,
    const uint64_t* s_peers_c,
    char* a_lds,
    uint32_t* sm_meta,
    int valid_m, int pool_row, int tile_n)
{
    static_assert(kIH % 128 == 0 && kIH >= 256, "kIH must be multiple of 128");
    constexpr int K = kIH;
    constexpr int kStages = kIH / 64;
    constexpr int kNBlk = kH / 256;
    constexpr int BM = M_TILES * 16;

    const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x >> 6));
    int lane = static_cast<int>(threadIdx.x & 63);
    int row  = lane & 15;
    int cg   = lane >> 4;
    const vec4_uint ar = make_a_rsrc(q_ptr, static_cast<uint32_t>(K), static_cast<uint32_t>(valid_m));
    const vec4_uint br = make_plain_rsrc(w_tile, 0x7fffffffu);
    const uint32_t s_mask_lo = __builtin_amdgcn_readfirstlane(0x0f0f0f0fu);
    const int g_row = lane >> 2, src_c16 = (lane & 3) ^ ((g_row >> 1) & 3);
    const uint32_t a_vaddr0 = static_cast<uint32_t>(min(wave * 16 + g_row, valid_m - 1) * K + src_c16 * 16);
    const uint32_t a_vaddr1 = static_cast<uint32_t>(min(64 + wave * 16 + g_row, valid_m - 1) * K + src_c16 * 16);
    const uint32_t lds_base = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(a_lds)));
    constexpr uint32_t BUF_STRIDE = static_cast<uint32_t>(BM * 64);
    const uint32_t m0_b0_p0 = __builtin_amdgcn_readfirstlane(lds_base + static_cast<uint32_t>(wave * 1024));
    const uint32_t m0_b0_p1 = __builtin_amdgcn_readfirstlane(lds_base + 4096u + static_cast<uint32_t>(wave * 1024));
    const uint32_t m0_b1_p0 = __builtin_amdgcn_readfirstlane(lds_base + BUF_STRIDE + static_cast<uint32_t>(wave * 1024));
    const uint32_t m0_b1_p1 = __builtin_amdgcn_readfirstlane(lds_base + BUF_STRIDE + 4096u + static_cast<uint32_t>(wave * 1024));
    const uint32_t aoff = lds_base + static_cast<uint32_t>(row * 64 + ((cg ^ ((row >> 1) & 3)) * 16));
    const uint32_t bv = static_cast<uint32_t>(lane * 16);
    const uint32_t bw0 = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(wave * 1024));
    const uint32_t bw1 = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>((4 + wave) * 1024));

    intx4 C_reg[2][M_TILES * 2];
    S1AReg pb_0[2], pb_1[2];
    S1AReg a[M_TILES];
    S1BReg b_n1[2];

    auto load_a = [&]<int BUF>(int stage) {
        const uint32_t soff = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(stage * 64));
        if constexpr (M_TILES == 8) {
            asm volatile("s_mov_b32 m0, %2\n\tbuffer_load_dwordx4 %0, %4, %5 offen lds\n\ts_mov_b32 m0, %3\n\tbuffer_load_dwordx4 %1, %4, %5 offen lds\n"
                : : "v"(a_vaddr0), "v"(a_vaddr1), "s"((BUF == 0) ? m0_b0_p0 : m0_b1_p0), "s"((BUF == 0) ? m0_b0_p1 : m0_b1_p1), "s"(ar), "s"(soff) : "m0", "memory");
        } else if constexpr (M_TILES == 4) {
            asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                : : "v"(a_vaddr0), "s"((BUF == 0) ? m0_b0_p0 : m0_b1_p0), "s"(ar), "s"(soff) : "m0", "memory");
        } else {
            if (wave < 2) asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                : : "v"(a_vaddr0), "s"((BUF == 0) ? m0_b0_p0 : m0_b1_p0), "s"(ar), "s"(soff) : "m0", "memory");
        }
        __builtin_amdgcn_sched_barrier(0);
    };
    auto load_b_into = [&](int stage, S1AReg (&dst)[2]) {
        const uint32_t s0 = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(stage * 8192) + bw0);
        const uint32_t s1 = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(stage * 8192) + bw1);
        asm volatile("buffer_load_dwordx4 %0, %2, %3, %4 offen\n\tbuffer_load_dwordx4 %1, %2, %3, %5 offen\n"
            : "=&v"(dst[0].d), "=&v"(dst[1].d) : "v"(bv), "s"(br), "s"(s0), "s"(s1) : "memory");
        __builtin_amdgcn_sched_barrier(0);
    };
    auto read_a_lo = [&]<int BUF>() {
        const uint32_t off = aoff + static_cast<uint32_t>(BUF) * BUF_STRIDE;
        if constexpr (M_TILES >= 4) {
            asm volatile("ds_read_b128 %0, %4 offset:0\n\tds_read_b128 %1, %4 offset:1024\n\tds_read_b128 %2, %4 offset:2048\n\tds_read_b128 %3, %4 offset:3072\n"
                : "=&v"(a[0].d), "=&v"(a[1].d), "=&v"(a[2].d), "=&v"(a[3].d) : "v"(off) : "memory");
        } else {
            asm volatile("ds_read_b128 %0, %2 offset:0\n\tds_read_b128 %1, %2 offset:1024\n"
                : "=&v"(a[0].d), "=&v"(a[1].d) : "v"(off) : "memory");
        }
        __builtin_amdgcn_sched_barrier(0);
    };
    auto read_a_hi = [&]<int BUF>() {
        const uint32_t off = aoff + static_cast<uint32_t>(BUF) * BUF_STRIDE;
        asm volatile("ds_read_b128 %0, %4 offset:4096\n\tds_read_b128 %1, %4 offset:5120\n\tds_read_b128 %2, %4 offset:6144\n\tds_read_b128 %3, %4 offset:7168\n"
            : "=&v"(a[4].d), "=&v"(a[5].d), "=&v"(a[6].d), "=&v"(a[7].d) : "v"(off) : "memory");
        __builtin_amdgcn_sched_barrier(0);
    };
    auto mma_range = [&]<int NL, int LO, int HI, bool FIRST>(const S1AReg (&cur_b)[2]) {
        #pragma unroll
        for (int mi = LO; mi < HI; ++mi) {
            if constexpr (FIRST) {
                intx4 z0 = {0, 0, 0, 0}, z1 = {0, 0, 0, 0};
                C_reg[NL][mi * 2 + 0] = mmac<char>(a[mi].v[0], cur_b[NL].v[0], z0);
                C_reg[NL][mi * 2 + 1] = mmac<char>(a[mi].v[0], b_n1[0].v, z1);
            } else {
                C_reg[NL][mi * 2 + 0] = mmac<char>(a[mi].v[0], cur_b[NL].v[0], C_reg[NL][mi * 2 + 0]);
                C_reg[NL][mi * 2 + 1] = mmac<char>(a[mi].v[0], b_n1[0].v, C_reg[NL][mi * 2 + 1]);
            }
            C_reg[NL][mi * 2 + 0] = mmac<char>(a[mi].v[1], cur_b[NL].v[1], C_reg[NL][mi * 2 + 0]);
            C_reg[NL][mi * 2 + 1] = mmac<char>(a[mi].v[1], b_n1[1].v, C_reg[NL][mi * 2 + 1]);
        }
    };
    auto run_stage = [&]<int BUF, bool FIRST, bool HAS_NEXT>(int s, S1AReg (&cur_b)[2], S1AReg (&nxt_b)[2]) {
        read_a_lo.template operator()<BUF>();
        asm volatile("s_waitcnt vmcnt(1)" : "+v"(cur_b[0].d) :: "memory");
        decode_n32_ob(cur_b[0].d, s_mask_lo, b_n1);
        if constexpr (HAS_NEXT) load_a.template operator()<BUF ^ 1>(s + 1);
        if constexpr (M_TILES == 8) {
            asm volatile("s_waitcnt lgkmcnt(2)" : "+v"(a[0].d), "+v"(a[1].d) :: "memory");
            mma_range.template operator()<0, 0, 2, FIRST>(cur_b);
            asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(a[2].d), "+v"(a[3].d) :: "memory");
            read_a_hi.template operator()<BUF>();
            mma_range.template operator()<0, 2, 4, FIRST>(cur_b);
            asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(a[4].d), "+v"(a[5].d), "+v"(a[6].d), "+v"(a[7].d) :: "memory");
            mma_range.template operator()<0, 4, 8, FIRST>(cur_b);
        } else {
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            mma_range.template operator()<0, 0, M_TILES, FIRST>(cur_b);
        }
        if constexpr (HAS_NEXT) {
            if constexpr (M_TILES == 8) asm volatile("s_waitcnt vmcnt(2)" ::: "memory");
            else if constexpr (M_TILES == 4) asm volatile("s_waitcnt vmcnt(1)" ::: "memory");
            else {
                if (wave < 2) asm volatile("s_waitcnt vmcnt(1)" ::: "memory");
                else          asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            }
            asm volatile("" : "+v"(cur_b[1].d) :: "memory");
        } else {
            asm volatile("s_waitcnt vmcnt(0)" : "+v"(cur_b[1].d) :: "memory");
        }
        decode_n32_ob(cur_b[1].d, s_mask_lo, b_n1);
        if constexpr (HAS_NEXT) load_b_into(s + 1, nxt_b);
        mma_range.template operator()<1, 0, M_TILES, FIRST>(cur_b);
        if constexpr (HAS_NEXT) { asm volatile("s_waitcnt vmcnt(2)" ::: "memory"); __syncthreads(); }
    };

    load_a.template operator()<0>(0);
    load_b_into(0, pb_0);
    vmcnt_only_wait(0);
    __syncthreads();

    run_stage.template operator()<0, true, true>(0, pb_0, pb_1);
    run_stage.template operator()<1, false, true>(1, pb_1, pb_0);
    #pragma unroll 1
    for (int s = 2; s < kStages - 2; s += 2) {
        run_stage.template operator()<0, false, true>(s, pb_0, pb_1);
        run_stage.template operator()<1, false, true>(s + 1, pb_1, pb_0);
    }
    run_stage.template operator()<0, false, true>(kStages - 2, pb_0, pb_1);
    run_stage.template operator()<1, false, false>(kStages - 1, pb_1, pb_0);

    asm volatile("" : "+v"(row), "+v"(cg), "+v"(lane) :: "memory");
    int tid_e = static_cast<int>(threadIdx.x);
    asm volatile("" : "+v"(tid_e) :: "memory");
    const int lc0 = wave * 32 + cg * 8;
    const int lc1 = lc0 + 128;

    float bs[2][8];
    uint64_t qs_rs_arr[M_TILES];
    #pragma unroll
    for (int i = 0; i < 8; ++i) { bs[0][i] = ws_tile[lc0 + i]; bs[1][i] = ws_tile[lc1 + i]; }
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        qs_rs_arr[mi] = (mi * 16 + row < valid_m) ? qs_rs_ptr[mi * 16 + row] : 0ull;
    }
    vmcnt_only_wait(0);

    // ---- Direct BF16 Combine Epilogue ----
    if constexpr (kComb == CombineDtype::Bf16) {
        if (tid_e < BM) {
            sm_meta[tid_e] = (tid_e < valid_m) ? loc->l1_meta[pool_row + tid_e] : 0u;
        }
        __syncthreads();
        const int s_row = tid_e >> 5;   // 0..7
        const int s_c16 = tid_e & 31;   // 0..31 (16B = 8 BF16 elements)
        const int lc0_c16 = lc0 >> 3;   // 0..15
        const int lc1_c16 = lc1 >> 3;   // 16..31
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            const float   asc = __uint_as_float(static_cast<uint32_t>(qs_rs_arr[mi]));
            const int32_t b8  = static_cast<int32_t>(static_cast<uint32_t>(qs_rs_arr[mi] >> 32)) << 3;
            const float2 ascp = {asc, asc};
            #pragma unroll
            for (int nl = 0; nl < 2; ++nl) {
                intx4 pk;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int32_t c0 = C_reg[nl][mi * 2][r];
                    int32_t c1 = C_reg[nl][mi * 2 + 1][r];
                    c0 = c0 - c1; c1 = c1 - b8;
                    float2 cp = {float(c0), float(c1)};
                    cp = gfx936_pk_mul_f32(gfx936_pk_mul_f32(cp, {bs[nl][r * 2], bs[nl][r * 2 + 1]}), ascp);
                    pk[r] = static_cast<int>(f32x2_to_bf16x2_rne(cp.x, cp.y));
                }
                const int c16 = (nl == 0) ? lc0_c16 : lc1_c16;
                *reinterpret_cast<intx4*>(a_lds + row * 512 + (c16 ^ row) * 16) = pk;
            }
            __syncthreads();
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int lrow  = sub * 8 + s_row;
                const int r_out = mi * 16 + lrow;
                if (r_out < valid_m) {
                    const uint32_t meta = sm_meta[r_out];
                    const int dst_r   = static_cast<int>(meta >> kMetaRankShift);
                    const int dst_tok = static_cast<int>((meta >> kMetaTokShift) & kMetaTokMask);
                    const int dst_k   = static_cast<int>(meta & kMetaKMask);
                    const intx4 v16 = *reinterpret_cast<const intx4*>(
                        a_lds + lrow * 512 + (s_c16 ^ lrow) * 16);
                    const uint64_t addr = s_peers_c[dst_r] +
                        (static_cast<uint64_t>((int64_t(dst_tok) * kTopk + dst_k) * kH + tile_n * 256)
                         + static_cast<uint64_t>(s_c16 * 8)) * 2ull;
                    asm volatile("global_store_dwordx4 %0, %1, off glc slc\n" :: "v"(addr), "v"(v16));
                }
            }
            if (mi < M_TILES - 1) __syncthreads();
        }
        return;
    }

    // ---- Quantized Blk256 (Int8 / Fp8 E4M3FN) Combine Epilogue ----
    __syncthreads();
    float* sm_amax = reinterpret_cast<float*>(a_lds);
    float cf[2][M_TILES][8];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        float lm = 0.f;
        const float   asc = __uint_as_float(static_cast<uint32_t>(qs_rs_arr[mi]));
        const int32_t b8  = static_cast<int32_t>(static_cast<uint32_t>(qs_rs_arr[mi] >> 32)) << 3;
        const float2 ascp = {asc, asc};
        #pragma unroll
        for (int nl = 0; nl < 2; ++nl) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int32_t c0 = C_reg[nl][mi * 2][r];
                int32_t c1 = C_reg[nl][mi * 2 + 1][r];
                c0 = c0 - c1; c1 = c1 - b8;
                float2 cp = {float(c0), float(c1)};
                cp = gfx936_pk_mul_f32(gfx936_pk_mul_f32(cp, {bs[nl][r * 2], bs[nl][r * 2 + 1]}), ascp);
                cf[nl][mi][r * 2 + 0] = cp.x;
                cf[nl][mi][r * 2 + 1] = cp.y;
                lm = fmaxf(lm, fmaxf(fabsf(cp.x), fabsf(cp.y)));
            }
        }
        lm = fmaxf(lm, __shfl_xor(lm, 16));
        lm = fmaxf(lm, __shfl_xor(lm, 32));
        if (lane < 16) sm_amax[wave * 128 + mi * 16 + row] = lm;
    }
    __syncthreads();

    constexpr float kInvQMax = (kComb == CombineDtype::Fp8) ? (1.0f / 448.0f) : (1.0f / 127.0f);
    float* sm_inv_p = reinterpret_cast<float*>(a_lds + 16384);
    if (tid_e < BM) {
        if (tid_e < valid_m) {
            const float rm = fmaxf(fmaxf(sm_amax[0 * 128 + tid_e], sm_amax[1 * 128 + tid_e]),
                                   fmaxf(sm_amax[2 * 128 + tid_e], sm_amax[3 * 128 + tid_e]));
            const float sc = fmaxf(rm, 1e-10f) * kInvQMax;
            sm_inv_p[tid_e] = __frcp_rn(sc);
            sm_meta[tid_e]  = loc->l1_meta[pool_row + tid_e];
            loc->local_comb_sc[int64_t(pool_row + tid_e) * kNBlk + tile_n] = sc;
        } else {
            sm_inv_p[tid_e] = 0.f;
            sm_meta[tid_e]  = 0u;
        }
    }
    __syncthreads();

    const int s_row_h = tid_e >> 4, s_c16 = tid_e & 15;
    const int lc0_c16 = lc0 >> 4, lc1_c16 = lc1 >> 4, lc_sub8 = (lc0 >> 3) & 1;
    const uint32_t sp0 = __builtin_amdgcn_readfirstlane(0x0c0c0400u);
    const uint32_t sp1 = __builtin_amdgcn_readfirstlane(0x05040100u);
    constexpr int NUM_HALVES = (M_TILES == 8) ? 2 : 1;
    constexpr int HALF_MT    = (M_TILES == 8) ? 4 : M_TILES;
    #pragma unroll
    for (int h = 0; h < NUM_HALVES; ++h) {
        #pragma unroll
        for (int i = 0; i < HALF_MT; ++i) {
            const int mi = h * 4 + i;
            const int lrow = i * 16 + row;
            const float inv = sm_inv_p[mi * 16 + row];
            const int flip8 = (lrow >> 3) & 1;
            #pragma unroll
            for (int nl = 0; nl < 2; ++nl) {
                uint32_t lo, hi;
                if constexpr (kComb == CombineDtype::Fp8) {
                    lo = pack_f32x4_to_fp8_e4m3x4(cf[nl][mi][0], cf[nl][mi][1], cf[nl][mi][2], cf[nl][mi][3], inv);
                    hi = pack_f32x4_to_fp8_e4m3x4(cf[nl][mi][4], cf[nl][mi][5], cf[nl][mi][6], cf[nl][mi][7], inv);
                } else {
                    lo = pack_f32x4_to_i8x4_noclamp(cf[nl][mi][0], cf[nl][mi][1], cf[nl][mi][2], cf[nl][mi][3], inv, sp0, sp1);
                    hi = pack_f32x4_to_i8x4_noclamp(cf[nl][mi][4], cf[nl][mi][5], cf[nl][mi][6], cf[nl][mi][7], inv, sp0, sp1);
                }
                const uint64_t pk = uint64_t(lo) | (uint64_t(hi) << 32);
                const int c16 = (nl == 0) ? lc0_c16 : lc1_c16;
                const int swiz_byte = (((c16 ^ (lrow & 15)) << 1) | (lc_sub8 ^ flip8)) << 3;
                *reinterpret_cast<uint64_t*>(a_lds + lrow * 256 + swiz_byte) = pk;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int sp = 0; sp < HALF_MT; ++sp) {
            const int lrow  = sp * 16 + s_row_h;
            const int r_out = h * 64 + lrow;
            if (r_out < valid_m) {
                const uint32_t meta = sm_meta[r_out];
                const int dst_r   = static_cast<int>(meta >> kMetaRankShift);
                const int dst_tok = static_cast<int>((meta >> kMetaTokShift) & kMetaTokMask);
                const int dst_k   = static_cast<int>(meta & kMetaKMask);
                const int swiz_c16 = s_c16 ^ (lrow & 15);
                intx4 v16 = *reinterpret_cast<const intx4*>(a_lds + lrow * 256 + swiz_c16 * 16);
                if ((lrow >> 3) & 1) {
                    int t0 = v16[0], t1 = v16[1];
                    v16[0] = v16[2]; v16[1] = v16[3];
                    v16[2] = t0;     v16[3] = t1;
                }
                const uint64_t base_c = s_peers_c[dst_r];
                const uint64_t addr = base_c
                    + static_cast<uint64_t>((int64_t(dst_tok) * kTopk + dst_k) * kH + tile_n * 256 + s_c16 * 16);
                asm volatile("global_store_dwordx4 %0, %1, off glc slc\n" :: "v"(addr), "v"(v16));
            }
        }
        if constexpr (NUM_HALVES == 2) { if (h == 0) __syncthreads(); }
    }
}

template <int kH, int kIH, int kTopk, CombineDtype kComb>
__launch_bounds__(256, 3)
__global__ void w4a8_gfx936_k2_l2_scatter(
    const int8_t*    __restrict__ w2_tmaj_256,
    const float*     __restrict__ w2s_div16,
    LocalWorkHeader* __restrict__ loc,
    const int num_ranks,
    const int epr)
{
    constexpr int kNBlk = kH / 256;
    constexpr int64_t kW2TileStride = int64_t(kIH / 64) * 8ll * 1024ll;

    alignas(16) __shared__ char a_lds[16384 + 512];
    __shared__ uint64_t s_peers_c[kMaxRanks];
    __shared__ uint32_t sm_meta[128];
    __shared__ int32_t  s_cnt[kMaxEPR], s_row128[kMaxEPR], s_blk_pref[kMaxEPR + 1];
    __shared__ uint32_t s_ticket;

    const int total_blks = static_cast<int>(loc->hf_words[HF_TOT_BLKS]);
    if (total_blks <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const uint32_t slot = static_cast<uint32_t>((loc->device_epoch - 1ull) & 1ull);
    uint8_t* const* peers_c = loc->slot_peers_c[slot];

    if (tid < num_ranks) s_peers_c[tid] = reinterpret_cast<uint64_t>(peers_c[tid]);
    if (tid < epr) {
        s_cnt[tid]      = loc->exp_cnt[tid];
        s_row128[tid]   = loc->exp_row128[tid];
        s_blk_pref[tid] = loc->exp_blk_pref[tid];
    }
    if (tid == 0) s_blk_pref[epr] = total_blks;
    __syncthreads();

    const uint32_t total_tasks = static_cast<uint32_t>(total_blks * kNBlk);
    while (true) {
        if (tid == 0) s_ticket = atomicAdd(&loc->ticket_l2, 1u);
        __syncthreads();
        const uint32_t t = s_ticket;
        if (t >= total_tasks) break;

        const int gblk_approx = static_cast<int>(t / static_cast<uint32_t>(kNBlk));
        int lo = 0, hi = epr;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (s_blk_pref[mid] <= gblk_approx) lo = mid;
            else hi = mid;
        }
        const int e  = lo;
        const int nm = s_blk_pref[e + 1] - s_blk_pref[e];
        const uint32_t rem = t - static_cast<uint32_t>(s_blk_pref[e] * kNBlk);
        const int tile_n   = static_cast<int>(rem / static_cast<uint32_t>(nm));
        const int m_blk    = static_cast<int>(rem - static_cast<uint32_t>(tile_n * nm));
        const int row0     = m_blk * 128;
        const int valid_m  = min(128, s_cnt[e] - row0);
        const int pool_row = s_row128[e] + row0;

        const int8_t*   qp     = loc->q_buf + int64_t(pool_row) * kIH;
        const uint64_t* qsp_rs = loc->qs_sfrsum + pool_row;
        const int8_t*   wt     = w2_tmaj_256 + (int64_t(e) * kNBlk + tile_n) * kW2TileStride;
        const float*    ws     = w2s_div16 + int64_t(e) * kH + tile_n * 256;

        if (valid_m <= 32) {
            l2_v17_scatter_v2_body<kH, kIH, kTopk, kComb, 2>(
                qp, wt, qsp_rs, ws, loc, s_peers_c, a_lds, sm_meta, valid_m, pool_row, tile_n);
        } else if (valid_m <= 64) {
            l2_v17_scatter_v2_body<kH, kIH, kTopk, kComb, 4>(
                qp, wt, qsp_rs, ws, loc, s_peers_c, a_lds, sm_meta, valid_m, pool_row, tile_n);
        } else {
            l2_v17_scatter_v2_body<kH, kIH, kTopk, kComb, 8>(
                qp, wt, qsp_rs, ws, loc, s_peers_c, a_lds, sm_meta, valid_m, pool_row, tile_n);
        }
        __syncthreads();
    }
    __threadfence_system();
}

// ============================================================================
// KERNEL 2b: Dynamic-chunk P2P combine scale push and cross-rank barrier 1
// ============================================================================
template <int kH, int kTopk>
__launch_bounds__(256, 2)
__global__ void w4a8_gfx936_k2b_push_sc_and_barrier1(
    LocalWorkHeader* __restrict__ loc,
    const uint64_t comb_sc_off,
    const int rank,
    const int num_ranks,
    const int epr)
{
    constexpr int kNBlk = kH / 256;
    constexpr int kSubShift = (kNBlk <= 8) ? 3 : 5;
    constexpr int kSubMask  = (1 << kSubShift) - 1;
    constexpr int kSubsPerCta = 256 >> kSubShift;
    constexpr uint32_t kScChunk = 256u;

    __shared__ uint64_t s_peers_sc[kMaxRanks];
    __shared__ int32_t  s_row128[kMaxEPR], s_tok_pref[kMaxEPR + 1];
    __shared__ uint32_t s_sc_sm, s_sc_ck;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        s_sc_sm = __hip_atomic_fetch_add(&loc->hf_words[HF_SC_ENTRY], 1u,
                                         __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    const int tot_toks = static_cast<int>(loc->hf_words[HF_RECV_TOT]);
    const uint32_t slot = static_cast<uint32_t>((loc->device_epoch - 1ull) & 1ull);
    uint8_t* const* peers_u = loc->slot_peers_u[slot];
    uint8_t* const* peers_c = loc->slot_peers_c[slot];

    if (tid < num_ranks) s_peers_sc[tid] = reinterpret_cast<uint64_t>(peers_c[tid] + comb_sc_off);
    if (tid < epr) {
        s_row128[tid]   = loc->exp_row128[tid];
        s_tok_pref[tid] = loc->exp_tok_pref[tid];
    }
    if (tid == 0) s_tok_pref[epr] = tot_toks;
    __syncthreads();

    const uint32_t sc_sm_idx = s_sc_sm;
    const uint32_t tot_sc_chunks = (static_cast<uint32_t>(tot_toks) + kScChunk - 1u) / kScChunk;
    const int local_sub = tid >> kSubShift;
    const int slane     = tid & kSubMask;

    uint32_t sc_done_here = 0u;
    while (true) {
        if (tid == 0) {
            s_sc_ck = __hip_atomic_fetch_add(&loc->hf_words[HF_SC_TICKET], 1u,
                                             __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
        const uint32_t ck = s_sc_ck;
        __syncthreads();
        if (ck >= tot_sc_chunks) break;

        const int t0 = static_cast<int>(ck * kScChunk);
        const int t1 = min(tot_toks, t0 + static_cast<int>(kScChunk));
        for (int t = t0 + local_sub; t < t1; t += kSubsPerCta) {
            int lo = 0, hi = epr;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                if (s_tok_pref[mid] <= t) lo = mid;
                else hi = mid;
            }
            const int pool_row = s_row128[lo] + (t - s_tok_pref[lo]);
            if (slane < kNBlk) {
                const uint32_t meta = loc->l1_meta[pool_row];
                const int dst_r   = static_cast<int>(meta >> kMetaRankShift);
                const int dst_tok = static_cast<int>((meta >> kMetaTokShift) & kMetaTokMask);
                const int dst_k   = static_cast<int>(meta & kMetaKMask);
                const float sc = loc->local_comb_sc[int64_t(pool_row) * kNBlk + slane];
                const uint64_t addr = s_peers_sc[dst_r]
                    + static_cast<uint64_t>(((int64_t(dst_tok) * kTopk + dst_k) * kNBlk + slane) * 4ll);
                asm volatile("global_store_dword %0, %1, off glc slc\n" :: "v"(addr), "v"(sc));
            }
        }
        ++sc_done_here;
    }

    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    __syncthreads();
    if (tid == 0 && sc_done_here > 0u) {
        __threadfence_system();
        __hip_atomic_fetch_add(&loc->hf_words[HF_SC_DONE], sc_done_here,
                               __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    }

    if (sc_sm_idx == 0u) {
        if (tid == 0) {
            while (__hip_atomic_load(&loc->hf_words[HF_SC_DONE],
                                     __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < tot_sc_chunks) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
        __syncthreads();
        rank_barrier_wave0(peers_u, rank, num_ranks, 1);
    }
}

// ============================================================================
// KERNEL 2c: Standalone cross-rank barrier 1 for direct Bf16 combine
// ============================================================================
__launch_bounds__(64, 1)
__global__ void w4a8_gfx936_k2c_barrier1(
    LocalWorkHeader* __restrict__ loc,
    const int rank,
    const int num_ranks)
{
    const uint32_t slot = static_cast<uint32_t>((loc->device_epoch - 1ull) & 1ull);
    uint8_t* const* peers_u = loc->slot_peers_u[slot];
    rank_barrier_wave0(peers_u, rank, num_ranks, 1);
}

// ============================================================================
// KERNEL 3: Combine reduction (Int8 / Fp8 / Bf16) and epoch retirement
// ============================================================================
template <CombineDtype kComb>
__device__ __forceinline__ void k3_accum_quant16(
    float2_t (&acc)[8], const intx4& q, float s, const float* s_fp8_lut)
{
    const float2_t wk = {s, s};
    if constexpr (kComb == CombineDtype::Int8) {
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            const int word = q[d];
            float f0, f1, f2, f3;
            asm volatile(
                "v_cvt_f32_i32_sdwa %0, sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0\n\t"
                "v_cvt_f32_i32_sdwa %1, sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1\n\t"
                "v_cvt_f32_i32_sdwa %2, sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2\n\t"
                "v_cvt_f32_i32_sdwa %3, sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3\n"
                : "=&v"(f0), "=&v"(f1), "=&v"(f2), "=&v"(f3) : "v"(word));
            const float2_t f01 = {f0, f1}, f23 = {f2, f3};
            asm volatile("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(acc[d * 2 + 0]) : "v"(f01), "v"(wk), "v"(acc[d * 2 + 0]));
            asm volatile("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(acc[d * 2 + 1]) : "v"(f23), "v"(wk), "v"(acc[d * 2 + 1]));
        }
    } else {
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            const uint32_t word = static_cast<uint32_t>(q[d]);
            const float2_t f01 = {s_fp8_lut[word & 0xffu], s_fp8_lut[(word >> 8) & 0xffu]};
            const float2_t f23 = {s_fp8_lut[(word >> 16) & 0xffu], s_fp8_lut[word >> 24]};
            asm volatile("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(acc[d * 2 + 0]) : "v"(f01), "v"(wk), "v"(acc[d * 2 + 0]));
            asm volatile("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(acc[d * 2 + 1]) : "v"(f23), "v"(wk), "v"(acc[d * 2 + 1]));
        }
    }
}

__device__ __forceinline__ void k3_accum_bf16x16(
    float2_t (&acc)[8], const intx4& q0, const intx4& q1, float w)
{
    const float2_t wk = {w, w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2_t f0 = bf16x2_to_f32x2(static_cast<uint32_t>(q0[j]));
        const float2_t f1 = bf16x2_to_f32x2(static_cast<uint32_t>(q1[j]));
        asm volatile("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(acc[j])     : "v"(f0), "v"(wk), "v"(acc[j]));
        asm volatile("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(acc[4 + j]) : "v"(f1), "v"(wk), "v"(acc[4 + j]));
    }
}

__device__ __forceinline__ float gld_f32_vm(const float* p) {
    float v;
    const uint64_t a = reinterpret_cast<uint64_t>(p);
    asm volatile("global_load_dword %0, %1, off\n" : "=v"(v) : "v"(a) : "memory");
    return v;
}

__device__ __forceinline__ intx4 gld_i32x4_vm(const void* p) {
    intx4 v;
    const uint64_t a = reinterpret_cast<uint64_t>(p);
    asm volatile("global_load_dwordx4 %0, %1, off\n" : "=v"(v) : "v"(a) : "memory");
    return v;
}

template <int kH, int kTopk, CombineDtype kComb>
__launch_bounds__(256, 6)
__global__ void w4a8_gfx936_k3_combine_and_retire(
    LocalWorkHeader* __restrict__ loc,
    const UncachedIpcOffsets u_off,
    const uint64_t comb_sc_off,
    uint16_t* __restrict__ out_y,
    const int T)
{
    constexpr int kNBlk    = kH / 256;
    constexpr int kChunks  = kH / 16;  // 16 elements per thread

    __shared__ float s_fp8_lut[kComb == CombineDtype::Fp8 ? 256 : 1];

    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (kComb == CombineDtype::Fp8) {
        if (tid < 256) {
            const auto h2 = __hip_cvt_fp8x2_to_halfraw2(
                static_cast<__hip_fp8x2_storage_t>(tid), __HIP_E4M3);
            s_fp8_lut[tid] = __half2float(__half(h2.x));
        }
        __syncthreads();
    }

    const uint64_t ep = loc->device_epoch;
    const uint32_t slot = static_cast<uint32_t>((ep - 1ull) & 1ull);
    const uint8_t* my_c_base = loc->slot_my_c[slot];
    const uint8_t* my_u_base = loc->slot_my_u[slot];
    const float*   topk_w    = reinterpret_cast<const float*>(my_u_base + u_off.off_in_topk_w);
    const float*   my_sc     = reinterpret_cast<const float*>(my_c_base + comb_sc_off);

    const int total_items = T * kChunks;
    const int tid_g  = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);

    for (int idx = tid_g; idx < total_items; idx += stride) {
        const int tok = idx / kChunks;
        const int c   = idx - tok * kChunks;
        const int col = c * 16;
        const int blk = col >> 8;

        const float* tok_w = topk_w + int64_t(tok) * kTopk;
        float2_t acc[8] = {
            {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f},
            {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}
        };

        if constexpr (kComb == CombineDtype::Bf16) {
            const uint16_t* tok_bf = reinterpret_cast<const uint16_t*>(my_c_base)
                                   + int64_t(tok) * (int64_t(kTopk) * kH) + col;
            if constexpr (kTopk <= 6) {
                float ww[kTopk];
                intx4 q0[kTopk], q1[kTopk];
                #pragma unroll
                for (int k = 0; k < kTopk; ++k) {
                    ww[k] = tok_w[k];
                    q0[k] = *reinterpret_cast<const intx4*>(tok_bf + int64_t(k) * kH);
                    q1[k] = *reinterpret_cast<const intx4*>(tok_bf + int64_t(k) * kH + 8);
                }
                #pragma unroll
                for (int k = 0; k < kTopk; ++k) {
                    asm volatile("" : "+v"(ww[k]), "+v"(q0[k]), "+v"(q1[k]) :: "memory");
                }
                #pragma unroll
                for (int k = 0; k < kTopk; ++k) {
                    if (ww[k] != 0.0f) {
                        k3_accum_bf16x16(acc, q0[k], q1[k], ww[k]);
                    }
                }
            } else {
                for (int k0 = 0; k0 < kTopk; k0 += 4) {
                    float ww[4];
                    intx4 q0[4], q1[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int k = k0 + i;
                        ww[i] = tok_w[k];
                        q0[i] = *reinterpret_cast<const intx4*>(tok_bf + int64_t(k) * kH);
                        q1[i] = *reinterpret_cast<const intx4*>(tok_bf + int64_t(k) * kH + 8);
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        asm volatile("" : "+v"(ww[i]), "+v"(q0[i]), "+v"(q1[i]) :: "memory");
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (ww[i] != 0.0f) {
                            k3_accum_bf16x16(acc, q0[i], q1[i], ww[i]);
                        }
                    }
                }
            }
        } else {
            const int8_t* tok_q  = reinterpret_cast<const int8_t*>(my_c_base)
                                 + int64_t(tok) * (int64_t(kTopk) * kH) + col;
            const float*  tok_sc = my_sc + int64_t(tok) * (int64_t(kTopk) * kNBlk) + blk;
            if constexpr (kTopk <= 6) {
                float ww[kTopk], sc[kTopk];
                intx4 qv[kTopk];
                #pragma unroll
                for (int k = 0; k < kTopk; ++k) {
                    ww[k] = tok_w[k];
                    sc[k] = tok_sc[k * kNBlk];
                    qv[k] = *reinterpret_cast<const intx4*>(tok_q + int64_t(k) * kH);
                }
                #pragma unroll
                for (int k = 0; k < kTopk; ++k) {
                    asm volatile("" : "+v"(ww[k]), "+v"(sc[k]), "+v"(qv[k]) :: "memory");
                }
                #pragma unroll
                for (int k = 0; k < kTopk; ++k) {
                    if (ww[k] != 0.0f) {
                        k3_accum_quant16<kComb>(acc, qv[k], ww[k] * sc[k], s_fp8_lut);
                    }
                }
            } else {
                float wA[4], wB[4], scA[4], scB[4];
                intx4 qA[4], qB[4];
                #pragma unroll
                for (int k0 = 0; k0 < kTopk; k0 += 8) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int k = k0 + i;
                        wA[i]  = gld_f32_vm(tok_w + k);
                        scA[i] = gld_f32_vm(tok_sc + k * kNBlk);
                        qA[i]  = gld_i32x4_vm(tok_q + int64_t(k) * kH);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int k = k0 + 4 + i;
                        wB[i]  = gld_f32_vm(tok_w + k);
                        scB[i] = gld_f32_vm(tok_sc + k * kNBlk);
                        qB[i]  = gld_i32x4_vm(tok_q + int64_t(k) * kH);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("s_waitcnt vmcnt(12)\n"
                                 : "+v"(wA[0]),  "+v"(wA[1]),  "+v"(wA[2]),  "+v"(wA[3]),
                                   "+v"(scA[0]), "+v"(scA[1]), "+v"(scA[2]), "+v"(scA[3]),
                                   "+v"(qA[0]),  "+v"(qA[1]),  "+v"(qA[2]),  "+v"(qA[3]) :: "memory");
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (wA[i] != 0.0f) {
                            k3_accum_quant16<kComb>(acc, qA[i], wA[i] * scA[i], s_fp8_lut);
                        }
                    }
                    asm volatile("s_waitcnt vmcnt(0)\n"
                                 : "+v"(wB[0]),  "+v"(wB[1]),  "+v"(wB[2]),  "+v"(wB[3]),
                                   "+v"(scB[0]), "+v"(scB[1]), "+v"(scB[2]), "+v"(scB[3]),
                                   "+v"(qB[0]),  "+v"(qB[1]),  "+v"(qB[2]),  "+v"(qB[3]) :: "memory");
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (wB[i] != 0.0f) {
                            k3_accum_quant16<kComb>(acc, qB[i], wB[i] * scB[i], s_fp8_lut);
                        }
                    }
                }
            }
        }

        intx4 y0, y1;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            y0[j] = static_cast<int>(f32x2_to_bf16x2_rne(acc[j][0], acc[j][1]));
            y1[j] = static_cast<int>(f32x2_to_bf16x2_rne(acc[j + 4][0], acc[j + 4][1]));
        }
        uint16_t* tok_y = out_y + int64_t(tok) * kH + col;
        const uint64_t a0 = reinterpret_cast<uint64_t>(tok_y);
        const uint64_t a1 = reinterpret_cast<uint64_t>(tok_y + 8);
        asm volatile("global_store_dwordx4 %0, %1, off glc slc\n" :: "v"(a0), "v"(y0));
        asm volatile("global_store_dwordx4 %0, %1, off glc slc\n" :: "v"(a1), "v"(y1));
    }

    // Ensure all P2P reads from my_c_base and stores to out_y have retired across this CTA
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const uint32_t prev = __hip_atomic_fetch_add(
            &loc->hf_words[HF_K3_EXITED], 1u,
            __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev == static_cast<uint32_t>(gridDim.x - 1u)) {
            __threadfence_system();
            __hip_atomic_store(&loc->my_mb->retired_epoch, ep,
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

}  // namespace deep_gemm::mega::w4a8_gfx936
