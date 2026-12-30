// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Golden BK=64 double-buffered 1-barrier WFP4A8 GEMM core (BM=64, BN=512, 4 waves).
//
// Design properties (verified via ISA + 8-pass rocprofv2 PMC on gfx938):
//   1. B buffer resource uses 0x00800000 (bit-30 TCP swizzle OFF) to avoid L1/TCP
//      thrashing on contiguous 1024B N32 blocks.
//   2. BK=64 LDS swizzle uses c ^ ((row >> 1) & 3) for 0 LDS bank conflicts on
//      ds_read_b128.
//   3. Packed8 weights are unpacked in registers with a mask and bit reversal.
//   4. 16-bit ds_read_b128 immediate offsets fold double-buffer slot (CUR * 4096)
//      with zero extra VGPRs, split with lgkmcnt(2) / lgkmcnt(0).
//   5. Golden VMEM issue order: load_a(s+1) + load_b(s+1) issued before mma(0),
//      then s_waitcnt vmcnt(4) before s_barrier so all 4 load_b(s+1) stay
//      in-flight across s_barrier while load_a(s+1) drains into LDS[NXT].
//   6. K-outer MMA ordering maximizes accumulator reuse distance.
//   7. Linear 2-copy stage loop (0 scratch spill) + StageBoundary hook for L2
//      continuous-K groupwise fp32 rescaling.

#include <cstdint>
#include "fp4_decode.cuh"

namespace deep_gemm::mega::wfp4a8 {

struct NoStageBoundary {
    __device__ __forceinline__ void operator()(int) const {}
};

__device__ __forceinline__ vec4_uint wfp4a8_a_resource(const char* p, int stride, int rows) {
    const uint64_t ptr = reinterpret_cast<uint64_t>(p);
    vec4_uint r;
    r[0] = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(ptr));
    r[1] = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(ptr >> 32));
    r[2] = static_cast<uint32_t>(rows * stride);
    r[3] = 0x00020000u;
    if (((stride & (stride - 1)) == 0) || ((stride & 128) == 0)) {
        r[1] |= (1u << 30) | ((static_cast<uint32_t>(stride) & 0x3fffu) << 16);
    }
    return r;
}

__device__ __forceinline__ vec4_uint wfp4a8_b_resource(const char* p) {
    const uint64_t ptr = reinterpret_cast<uint64_t>(p);
    vec4_uint r;
    r[0] = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(ptr));
    // Bit-30 OFF (0x00800000): prevents L1/TCP thrashing on contiguous 1024B N32 blocks.
    r[1] = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(ptr >> 32)) + 0x00800000u;
    r[2] = 0x80000000u;
    r[3] = 0x00020000u;
    return r;
}

template <bool DirectA = false,
          typename StageBoundary = NoStageBoundary>
__device__ __forceinline__ void gemm_bm64_wfp4a8(
    const char* __restrict__ matrix_a,
    const char* __restrict__ matrix_b,
    char* lds,
    int valid_m,
    int size_k,
    int size_n,
    int wave,
    wfp4a8_acc_t c[4][8],
    StageBoundary boundary = StageBoundary{}) {
#if !defined(__gfx938__) && !defined(__gfx936__)
    (void)matrix_a; (void)matrix_b; (void)lds; (void)valid_m;
    (void)size_k; (void)size_n; (void)wave; (void)c; (void)boundary;
    return;
#else
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 63;
    const int row = lane & 15;
    const int cg = lane >> 4;


    // For M16 every N-wave reads the same active A fragment into VGPRs.
    // Use the same un-swizzled descriptor as the INT4 direct-A load.
    const vec4_uint ar = DirectA ? wfp4a8_b_resource(matrix_a)
                                : wfp4a8_a_resource(matrix_a, size_k, valid_m);
    const vec4_uint br = wfp4a8_b_resource(matrix_b);

    // G2S address for A (256 threads cover 64 rows x 64B = 4096B, 16B/thread).
    // BK=64 swizzle: c ^ ((row >> 1) & 3) => 0 LDS bank conflicts on ds_read_b128.
    const int dst_row = tid >> 2;
    const int src_row = (dst_row < valid_m) ? dst_row : (valid_m - 1);
    const int direct_row = (row < valid_m) ? row : (valid_m - 1);
    const uint32_t a_vaddr = DirectA
        ? static_cast<uint32_t>(direct_row * size_k + (cg << 4))
        : static_cast<uint32_t>(src_row * size_k + (((tid & 3) ^ ((dst_row >> 1) & 3)) << 4));
    const uint32_t lds_base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(lds));
    const uint32_t m0_buf0 = lds_base + static_cast<uint32_t>(wave << 10);
    const uint32_t m0_buf1 = m0_buf0 + 4096u;

    // LDS read base offset for this lane (row * 64 + (cg ^ ((row >> 1) & 3)) * 16).
    const uint32_t a_rd_off = lds_base + static_cast<uint32_t>((row << 6) + ((cg ^ ((row >> 1) & 3)) << 4));

    // Global B lane offset inside a 1024B N32 tile.
    const uint32_t b_vaddr = static_cast<uint32_t>((cg << 8) + (row << 4));

    uint32_t bf8_mask = kWfp4a8Bf8Mask;
#if defined(__gfx938__)
    asm("s_mov_b32 %0, 0x8e8e8e8e" : "=s"(bf8_mask));
#endif

    union BPacked {
        vec<int, 4> v;
        uint32_t u[4];
    };
    BPacked packed[2][4];

    union AReg {
        intx4 d;
        vec<char, 8> v[2];
    } a[4];

    union BReg {
        vec<uint32_t, 2> d;
        vec<char, 8> v;
    } b_k0[2], b_k1[2];

    auto load_a = [&]<int BUF>(int stage) {
        const uint32_t m0 = (BUF == 0) ? m0_buf0 : m0_buf1;
        const uint32_t k_off = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(stage << 6));
        const uint32_t va = a_vaddr;
        const vec4_uint rsrc = ar;
        if constexpr (DirectA) {
            AReg* slots = a;
            asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen"
                         : "=&v"(slots[BUF].d)
                         : "v"(va), "s"(rsrc), "s"(k_off)
                         : "memory");
        } else {
            asm volatile("s_mov_b32 m0, %1\n\t"
                         "buffer_load_dwordx4 %0, %2, %3 offen lds\n"
                         :
                         : "v"(va), "s"(m0), "s"(rsrc), "s"(k_off)
                         : "m0", "memory");
        }
    };

    auto load_b = [&]<int BUF>(int stage) {
        const uint32_t soff = __builtin_amdgcn_readfirstlane(
            static_cast<uint32_t>(stage * 32 * size_n + (wave << 10)));
        const uint32_t bv = b_vaddr;
        const vec4_uint rsrc = br;
        BPacked* r = packed[BUF];
        asm volatile("buffer_load_dwordx4 %0, %4, %5, %6 offen\n\t"
                     "buffer_load_dwordx4 %1, %4, %5, %7 offen\n\t"
                     "buffer_load_dwordx4 %2, %4, %5, %8 offen\n\t"
                     "buffer_load_dwordx4 %3, %4, %5, %9 offen\n"
                     : "=&v"(r[0].v), "=&v"(r[1].v), "=&v"(r[2].v), "=&v"(r[3].v)
                     : "v"(bv), "s"(rsrc),
                       "s"(soff), "s"(soff + 4096u), "s"(soff + 8192u), "s"(soff + 12288u)
                     : "memory");
    };

    auto read_a = [&]<int BUF>() {
        constexpr uint32_t base = BUF * 4096u;
        const uint32_t off = a_rd_off;
        AReg* r = a;
        asm volatile("ds_read_b128 %0, %4 offset:%5\n\t"
                     "ds_read_b128 %1, %4 offset:%6\n\t"
                     "ds_read_b128 %2, %4 offset:%7\n\t"
                     "ds_read_b128 %3, %4 offset:%8\n"
                     : "=&v"(r[0].d), "=&v"(r[1].d), "=&v"(r[2].d), "=&v"(r[3].d)
                     : "v"(off),
                       "i"(base + 0u), "i"(base + 1024u), "i"(base + 2048u), "i"(base + 3072u)
                     : "memory");
    };

    auto decode_pair = [&](uint32_t p0, uint32_t p1, uint32_t& f0, uint32_t& s0,
                           uint32_t& f1, uint32_t& s1) {
        f0 = p0 & bf8_mask;
        s0 = __builtin_bitreverse32(p0) & bf8_mask;
        f1 = p1 & bf8_mask;
        s1 = __builtin_bitreverse32(p1) & bf8_mask;
    };

    auto decode_n = [&]<int BUF, int N>() {
        const BPacked& p = packed[BUF][N];
        uint32_t f0, s0, f1, s1;
        decode_pair(p.u[0], p.u[1], f0, s0, f1, s1);
        b_k0[0].d = {f0, s0};
        b_k1[0].d = {f1, s1};
        uint32_t f2, s2, f3, s3;
        decode_pair(p.u[2], p.u[3], f2, s2, f3, s3);
        b_k0[1].d = {f2, s2};
        b_k1[1].d = {f3, s3};
    };

    // K-outer MMA for a range of m_tiles [M0, M1).
    auto mma_range = [&]<int N, int M0, int M1, int CUR>() {
        const AReg* rows = a + (DirectA ? CUR : 0);
        #pragma unroll
        for (int mi = M0; mi < M1; ++mi) {
            c[N][mi * 2 + 0] = mmac_fp8_bf8(rows[mi].v[0], b_k0[0].v, c[N][mi * 2 + 0]);
            c[N][mi * 2 + 1] = mmac_fp8_bf8(rows[mi].v[0], b_k0[1].v, c[N][mi * 2 + 1]);
        }
        #pragma unroll
        for (int mi = M0; mi < M1; ++mi) {
            c[N][mi * 2 + 0] = mmac_fp8_bf8(rows[mi].v[1], b_k1[0].v, c[N][mi * 2 + 0]);
            c[N][mi * 2 + 1] = mmac_fp8_bf8(rows[mi].v[1], b_k1[1].v, c[N][mi * 2 + 1]);
        }
    };

    const int stages = size_k >> 6;

    // Prologue: load stage 0 A into LDS[0] and stage 0 B into packed[0].
    load_a.template operator()<0>(0);
    load_b.template operator()<0>(0);
    if constexpr (!DirectA)
        asm volatile("s_waitcnt vmcnt(4)\n\ts_barrier" ::: "memory");

    auto step = [&]<int CUR>(int stage) {
        AReg* ar_ptr = a;
        BPacked* cur_b = packed[CUR];
        if constexpr (DirectA) {
            asm volatile("s_waitcnt vmcnt(0)"
                         : "+v"(ar_ptr[CUR].d),
                           "+v"(cur_b[0].v), "+v"(cur_b[1].v), "+v"(cur_b[2].v), "+v"(cur_b[3].v)
                         :: "memory");
        } else {
            read_a.template operator()<CUR>();
            asm volatile("s_waitcnt vmcnt(0)"
                         : "+v"(cur_b[0].v), "+v"(cur_b[1].v), "+v"(cur_b[2].v), "+v"(cur_b[3].v)
                         :: "memory");
        }
        __builtin_amdgcn_sched_barrier(0);

        // Optional L2 K-group fp32 rescale only on even stages (GROUP_SIZE % 128 == 0).
        if constexpr (CUR == 0) {
            boundary(stage);
        }

        decode_n.template operator()<CUR, 0>();
        if constexpr (!DirectA)
            asm volatile("s_waitcnt lgkmcnt(2)" : "+v"(ar_ptr[0].d), "+v"(ar_ptr[1].d) :: "memory");
        __builtin_amdgcn_sched_barrier(0);

        // Golden VMEM Issue Order: issue next A + next B BEFORE mma(0) so both
        // enjoy the full 64 v_mmac + 112 decode VALU (~960 clock) hiding window.
        if (stage + 1 < stages) {
            load_a.template operator()<CUR ^ 1>(stage + 1);
            load_b.template operator()<CUR ^ 1>(stage + 1);
        }
        __builtin_amdgcn_sched_barrier(0);

        if constexpr (DirectA) {
            mma_range.template operator()<0, 0, 1, CUR>();
        } else {
            mma_range.template operator()<0, 0, 2, CUR>();
            asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(ar_ptr[2].d), "+v"(ar_ptr[3].d) :: "memory");
            __builtin_amdgcn_sched_barrier(0);
            mma_range.template operator()<0, 2, 4, CUR>();
        }

        decode_n.template operator()<CUR, 1>();
        mma_range.template operator()<1, 0, DirectA ? 1 : 4, CUR>();

        decode_n.template operator()<CUR, 2>();
        mma_range.template operator()<2, 0, DirectA ? 1 : 4, CUR>();

        decode_n.template operator()<CUR, 3>();
        mma_range.template operator()<3, 0, DirectA ? 1 : 4, CUR>();

        // Drain next stage's load_a into LDS[NXT] while keeping all 4 load_b
        // in-flight across s_barrier.
        if constexpr (!DirectA) {
            if (stage + 1 < stages)
                asm volatile("s_waitcnt vmcnt(4)\n\ts_barrier" ::: "memory");
        }
    };

    #pragma unroll 1
    for (int stage = 0; stage < stages; stage += 2) {
        step.template operator()<0>(stage);
        if (stage + 1 < stages) {
            step.template operator()<1>(stage + 1);
        }
    }
#endif
}

}  // namespace deep_gemm::mega::wfp4a8
