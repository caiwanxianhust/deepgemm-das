// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/mega_moe_contract.h"
#include "gemm_device_wfp4a8.cuh"
#include "warp_reduce_wfp4a8.cuh"
#include "runtime_experiment_flags.cuh"

namespace deep_gemm::mega::wfp4a8 {

namespace w8 {
constexpr int kMaxM = 144;
constexpr int kM80 = 80;
// M80 and smaller kernels always read Packed8.
constexpr int kCacheMinRows = kM80 + 1;

// Only matrix tiles use K8 order. Producers and consumers must agree.
template <PrefillVariant Variant, bool Down>
constexpr bool kMatrixLayout =
#if defined(__gfx938__)
    uses_matrix(Variant) && (Down || (DG_W4A8_RUNTIME_OPT & 2) == 0);
#else
    false;
#endif

// Only the merged M129..144 tile uses these entry points. Keep its
// accumulator layout and G256 scale table independent of M128 lit/lts.
template <PrefillVariant Variant, bool Down>
constexpr bool kMlsNine = kMatrixLayout<Variant, Down>;
constexpr int kNineSpan = 9;
template <PrefillVariant Variant>
constexpr bool kWideTen = kMlsNine<Variant, false> && kMlsNine<Variant, true>;

// Materialize the lane index at the point of use so its VGPR need
// not remain live throughout the K loop.
template <bool Prefill>
__device__ __forceinline__ int local_thread() {
    unsigned tid = threadIdx.x;
    if constexpr (Prefill) {
        asm volatile("" : "+v"(tid) :: "memory");
        tid &= 511u;
    }
    return static_cast<int>(tid);
}
}

// L1 writes the scales that L2 reads. Storage reserves two floats per
// group and row. V4.1 keeps each group's M16 vector contiguous within
// that stride. The original layout packs rows within each M64 block.
template <bool Transposed, int Groups>
__device__ __forceinline__ int wfp4a8_scale_offset(int row, int group) {
    if constexpr (Transposed)
        return (row / 16) * (32 * Groups) + 16 * group + row % 16;
    return (row + 64 * (row / 64)) * Groups + group;
}

template <int Rows, typename Problem, typename Tile, bool kTuneV41>
__device__ __forceinline__ void wfp4a8_w8_l2_prepare_scales(
    const float* input_scale, float* ratios, int valid_m, const float* peak=nullptr,
    const uint64_t* desc=nullptr, const float* route=nullptr) {
    constexpr bool Prefill = uses_matrix(Tile::kVariant);
    using Layout = CombineLayout<Tile::kCombineType, Problem::kHidden>;
    constexpr int Groups = Problem::kIH / 256;
    const int tid = w8::local_thread<Prefill>();
    if (tid < Rows) {
        if (tid < valid_m) {
            float scales[Groups];
            #pragma unroll
            for (int group = 0; group < Groups; ++group)
                scales[group] = input_scale[wfp4a8_scale_offset<kTuneV41, Groups>(tid, group)];
            if constexpr (Groups == 9) asm volatile("" : "+v"(scales[0]), "+v"(scales[1]), "+v"(scales[2]),
                               "+v"(scales[3]), "+v"(scales[4]), "+v"(scales[5]),
                               "+v"(scales[6]), "+v"(scales[7]), "+v"(scales[8]) :: "memory");
            float restore = scales[Groups-1] * kWfp4a8Bf8Restore;
            if constexpr (Tile::kCombineType == CombineType::Fp8) {
                // Bound the absolute output from all nine G256 contributions.
                // All N tiles see the same scales. N0 alone publishes the
                // inverse normalization times the routing weight.
                const float sum8 = ((scales[0]+scales[1])+(scales[2]+scales[3]))
                    + ((scales[4]+scales[5])+(scales[6]+scales[7]));
                const float sum = Groups == 9 ? sum8 + scales[8] : sum8;
                const float scale = fmaxf(1.e-30f, sum * *peak);
                restore *= __frcp_rn(scale);
                if (desc) {
                    const float mult = route[tid] * scale;
                    using WireScale = float __attribute__((address_space(1)));
                    *reinterpret_cast<WireScale*>(desc[tid] + Layout::kScaleOffset) = mult;
                }
            }
            ratios[tid] = restore;
            #pragma unroll
            for (int group = 1; group < Groups; ++group)
                ratios[group * Rows + tid] = scales[group - 1] * __frcp_rn(scales[group]);
        } else {
            #pragma unroll
            for (int group = 0; group < Groups; ++group)
                ratios[group * Rows + tid] = 1.0f;
        }
    }
    __syncthreads();
}

template <int M16Tiles, bool Prefill>
__device__ __forceinline__ void wfp4a8_w8_l2_epilogue(
    const float* weight_scale, const float* ratios,
    const uint64_t* combine_rows, int valid_m,
    wfp4a8_acc_t (&c)[2][2 * M16Tiles]) {
    static_assert(M16Tiles >= 1 && M16Tiles <= 10);
    constexpr int HalfN = 256;
    const int tid = w8::local_thread<Prefill>();
    const int lane = tid & 63;
    const int wave = __builtin_amdgcn_readfirstlane(tid / 64);
    const int column = wave * 32 + (lane >> 4) * 8;

    float bscale[2][8];
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            bscale[n][i] = weight_scale[column + n * HalfN + i];
    }
    if constexpr (Prefill && M16Tiles >= 8) {
        // Keep all four scale loads before the shared readiness point.
        asm volatile("" ::: "memory");
        asm volatile("" : "+v"(bscale[0][0]), "+v"(bscale[0][1]), "+v"(bscale[0][2]), "+v"(bscale[0][3]),
                      "+v"(bscale[0][4]), "+v"(bscale[0][5]), "+v"(bscale[0][6]), "+v"(bscale[0][7]) :: "memory");
        asm volatile("" : "+v"(bscale[1][0]), "+v"(bscale[1][1]), "+v"(bscale[1][2]), "+v"(bscale[1][3]),
                      "+v"(bscale[1][4]), "+v"(bscale[1][5]), "+v"(bscale[1][6]), "+v"(bscale[1][7]) :: "memory");
    } else {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    }

    // Recompute the output row offsets here instead of carrying them through K.
    int row_id = lane & 15;
    asm volatile("" : "+v"(row_id) :: "memory");
    #pragma unroll
    for (int mi = 0; mi < M16Tiles; ++mi) {
        const int row = 16 * mi + row_id;
        if (row >= valid_m)
            continue;
        // Each descriptor is the address of this row in the current N512
        // tile of the destination rank's combine buffer.
        auto* dst = reinterpret_cast<hip_bfloat16*>(combine_rows[row]);
        const float a_scale = ratios[row];
        const auto a_scale2 = make_float2(a_scale, a_scale);
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            vec<uint32_t, 4> packed;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int tile = 2 * mi;
                const float2 acc = make_float2(c[n][tile][i], c[n][tile + 1][i]);
                const float2 bsc = make_float2(bscale[n][2 * i], bscale[n][2 * i + 1]);
                const auto val = wfp4a8_pk_mul_f32(wfp4a8_pk_mul_f32(acc, a_scale2), bsc);
                packed[i] = wfp4a8_cvt_pk_bf16_f32(val.x, val.y);
            }
            *reinterpret_cast<vec<uint32_t, 4>*>(dst + column + n * HalfN) = packed;
        }
    }
}

namespace w8 {

constexpr int kM = 128;
constexpr int kN = 512;
constexpr int kWaves = 8;
constexpr int kAStageBytes = kM * 64;
constexpr int kAStageBytesM144 = kMaxM * 64;
constexpr int kHalfN = kN / 2;

union AReg {
    intx4 dword4;
    vec<char, 8> fp8[2];
};
union Packed {
    vec<int, 4> dword4;
    uint32_t word[4];
};
union BReg {
    vec<uint32_t, 2> dword2;
    vec<char, 8> fp8;
};

struct Addresses {
    vec4_uint a_resource;
    vec4_uint b_resource;
    uint32_t a_global;
    uint32_t a_ninth_global;
    uint32_t b_global;
    uint32_t a_lds_write;
    uint32_t a_lds_read;
    int wave;
};

template <int Bank, int M16Tiles, int StageBytes>
__device__ __forceinline__ void load_a(const Addresses& p, int stage) {
    // This wave owns a 16-row staging segment. Fragments that the tile
    // never reads need no G2S, regardless of which wave computes the rows.
    if constexpr (M16Tiles < kWaves) {
        if (p.wave >= M16Tiles)
            return;
    }
    const auto m0 = p.a_lds_write + Bank * StageBytes;
    const auto k_offset = static_cast<uint32_t>(stage * 64);
    asm volatile("s_mov_b32 m0, %1\n\t"
                 "s_nop 0\n\t"
                 "buffer_load_dwordx4 %0, %2, %3 offen lds"
                 :
                 : "v"(p.a_global), "s"(m0), "s"(p.a_resource), "s"(k_offset)
                 : "m0", "memory");
    if constexpr (M16Tiles == 9 && StageBytes == kAStageBytesM144) {
        if (p.wave == 0) {
            // Wave 0's 64 lanes also cover the 16 rows of the ninth panel.
            const auto ninth_m0 = m0 + kAStageBytes;
            asm volatile("s_mov_b32 m0, %1\n\t"
                         "s_nop 0\n\t"
                         "buffer_load_dwordx4 %0, %2, %3 offen lds"
                         :
                         : "v"(p.a_ninth_global), "s"(ninth_m0),
                           "s"(p.a_resource), "s"(k_offset)
                         : "m0", "memory");
        }
    }
}

template <int FullN, bool Adjacent=false, bool AutoLane=false>
__device__ __forceinline__ void load_b(const Addresses& p, int stage, Packed* packed) {
    const uint32_t gate_offset = static_cast<uint32_t>(stage * (32 * FullN) + (p.wave << (Adjacent ? 11 : 10)));
    const uint32_t up_offset = gate_offset + 32 * (Adjacent ? 32 : kHalfN);
    if constexpr (AutoLane) {
        asm volatile("buffer_load_dwordx4 %0, off, %2, %3\n\t"
                     "buffer_load_dwordx4 %1, off, %2, %4"
                     : "=&v"(packed[0].dword4), "=&v"(packed[1].dword4)
                     : "s"(p.b_resource), "s"(gate_offset), "s"(up_offset)
                     : "memory");
    } else {
        asm volatile("buffer_load_dwordx4 %0, %2, %3, %4 offen\n\t"
                     "buffer_load_dwordx4 %1, %2, %3, %5 offen"
                     : "=&v"(packed[0].dword4), "=&v"(packed[1].dword4)
                     : "v"(p.b_global), "s"(p.b_resource), "s"(gate_offset), "s"(up_offset)
                     : "memory");
    }
}

template <int FullN, bool Adjacent=false, bool AutoLane=false>
__device__ __forceinline__ void refill_b(
    const Addresses& p, int stage, Packed* packed, BReg (&decoded)[2][2][2]) {
    const uint32_t gate_offset = static_cast<uint32_t>(stage * (32 * FullN) + (p.wave << (Adjacent ? 11 : 10)));
    const uint32_t up_offset = gate_offset + 32 * (Adjacent ? 32 : kHalfN);
    // Keep freshly decoded fragments live independently of the packed slots.
    if constexpr (AutoLane) {
        asm volatile("buffer_load_dwordx4 %0, off, %2, %3\n\t"
                     "buffer_load_dwordx4 %1, off, %2, %4"
                     : "+&v"(packed[0].dword4), "+&v"(packed[1].dword4)
                     : "s"(p.b_resource), "s"(gate_offset), "s"(up_offset),
                       "v"(decoded[0][0][0].dword2), "v"(decoded[0][0][1].dword2),
                       "v"(decoded[0][1][0].dword2), "v"(decoded[0][1][1].dword2),
                       "v"(decoded[1][0][0].dword2), "v"(decoded[1][0][1].dword2),
                       "v"(decoded[1][1][0].dword2), "v"(decoded[1][1][1].dword2)
                     : "memory");
    } else {
        asm volatile("buffer_load_dwordx4 %0, %2, %3, %4 offen\n\t"
                     "buffer_load_dwordx4 %1, %2, %3, %5 offen"
                     : "+&v"(packed[0].dword4), "+&v"(packed[1].dword4)
                     : "v"(p.b_global), "s"(p.b_resource), "s"(gate_offset), "s"(up_offset),
                       "v"(decoded[0][0][0].dword2), "v"(decoded[0][0][1].dword2),
                       "v"(decoded[0][1][0].dword2), "v"(decoded[0][1][1].dword2),
                       "v"(decoded[1][0][0].dword2), "v"(decoded[1][0][1].dword2),
                       "v"(decoded[1][1][0].dword2), "v"(decoded[1][1][1].dword2)
                     : "memory");
    }
}

template <int Bank, int Group, int M16Tiles, int StageBytes, bool K8Tail>
__device__ __forceinline__ void read_a(const Addresses& p, AReg* group) {
    // Unused M16 fragments have no consumers, even when their wave staged A.
    constexpr uint32_t base = Bank * StageBytes + 2 * Group * 1024;
    if constexpr (K8Tail) {
        if constexpr (2 * Group < M16Tiles) {
            // Each K8 pair is separated by 32 bytes in the staged row.
            const uint32_t addr = p.a_lds_read + base;
            asm volatile("ds_read2_b64 %0, %1 offset0:0 offset1:4"
                         : "=&v"(group[0].dword4) : "v"(addr) : "memory");
            if constexpr (2 * Group + 1 < M16Tiles)
                asm volatile("ds_read2_b64 %0, %1 offset0:128 offset1:132"
                             : "=&v"(group[1].dword4) : "v"(addr) : "memory");
        }
    } else if constexpr (2 * Group + 1 < M16Tiles) {
        asm volatile("ds_read_b128 %0, %2 offset:%3\n\t"
                     "ds_read_b128 %1, %2 offset:%4"
                     : "=&v"(group[0].dword4), "=&v"(group[1].dword4)
                     : "v"(p.a_lds_read), "i"(base), "i"(base + 1024)
                     : "memory");
    } else if constexpr (2 * Group < M16Tiles) {
        asm volatile("ds_read_b128 %0, %1 offset:%2"
                     : "=&v"(group[0].dword4)
                     : "v"(p.a_lds_read), "i"(base) : "memory");
    }
}

template <int Group, int YoungerReads, int M16Tiles>
__device__ __forceinline__ void accumulate(
    AReg* a, const BReg (&b)[2][2][2], wfp4a8_acc_t (&c)[2][2 * M16Tiles]) {
    constexpr int Rows = M16Tiles - 2 * Group >= 2 ? 2 : 1;
    if constexpr (Rows == 2) {
        asm volatile("s_waitcnt lgkmcnt(%2)"
                     : "+v"(a[0].dword4), "+v"(a[1].dword4)
                     : "i"(YoungerReads) : "memory");
    } else {
        asm volatile("s_waitcnt lgkmcnt(%1)"
                     : "+v"(a[0].dword4) : "i"(YoungerReads) : "memory");
    }
    __builtin_amdgcn_sched_barrier(0);
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            #pragma unroll
            for (int row = 0; row < Rows; ++row) {
                const int tile = Group * 4 + row * 2;
                c[n][tile] = mmac_fp8_bf8(a[row].fp8[k], b[n][k][0].fp8, c[n][tile]);
                c[n][tile + 1] = mmac_fp8_bf8(a[row].fp8[k], b[n][k][1].fp8, c[n][tile + 1]);
            }
        }
    }
}

template <int Bank, int Fragment, int StageBytes>
__device__ __forceinline__ void read_a_one(const Addresses& p, AReg& a) {
    constexpr uint32_t offset = Bank * StageBytes + Fragment * 1024;
    asm volatile("ds_read_b128 %0, %1 offset:%2"
                 : "=&v"(a.dword4) : "v"(p.a_lds_read), "i"(offset) : "memory");
}

#if defined(__gfx938__)
template <int Bank, int Fragment>
__device__ __forceinline__ void wide_fragment(AReg& dst) {
    asm volatile("ds_read_matrix_trans_format %0, m0 offset:%c1 element:0x1 row:0x3 col:0x1 alt:0x0"
                 : "=&v"(dst.dword4) : "n"((Bank * 8 + Fragment) * 1024) : "memory");
}

template <int I, int Half, bool Transposed, int Width>
__device__ __forceinline__ void rotate_half(
    AReg& a, const BReg (&b)[2][2][2], wfp4a8_acc_t (&c)[2][Width]) {
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        if constexpr (Transposed) {
            c[n][2 * I] = __builtin_hcu_mmac_f32_16x16x32_fp8_bf8_lit_lts(
                a.fp8[Half], b[n][Half][0].fp8, c[n][2 * I], 1, 1);
            c[n][2 * I + 1] = __builtin_hcu_mmac_f32_16x16x32_fp8_bf8_lit_lts(
                a.fp8[Half], b[n][Half][1].fp8, c[n][2 * I + 1], 1, 1);
        } else {
            c[n][2 * I] = mmac_fp8_bf8(a.fp8[Half], b[n][Half][0].fp8, c[n][2 * I]);
            c[n][2 * I + 1] = mmac_fp8_bf8(a.fp8[Half], b[n][Half][1].fp8, c[n][2 * I + 1]);
        }
    }
}

template <int Bank, bool Transposed, int Ring, int I = 0>
__device__ __forceinline__ void rotate_nine(
    AReg (&slots)[Ring], const BReg (&b)[2][2][2], wfp4a8_acc_t (&c)[2][18]) {
    constexpr int Ahead = Ring - 1;
    auto& a = slots[I % Ring];
    constexpr int young = (8-I < Ahead-1) ? 8-I : Ahead-1;
    asm volatile("s_waitcnt lgkmcnt(%1)" : "+v"(a.dword4) : "i"(young) : "memory");
    __builtin_amdgcn_sched_barrier(0);
    rotate_half<I, 0, Transposed>(a, b, c);
    if constexpr (I + Ahead < 9) {
        __builtin_amdgcn_sched_barrier(0);
        wide_fragment<0, Bank*kNineSpan + I + Ahead>(slots[(I+Ahead)%Ring]);
        __builtin_amdgcn_sched_barrier(0);
    }
    rotate_half<I, 1, Transposed>(a, b, c);
    if constexpr (I < 8)
        rotate_nine<Bank, Transposed, Ring, I+1>(slots,b,c);
}

template <int Bank, bool Transposed, int I = 0>
__device__ __forceinline__ void rotate_ten_head(
    AReg (&slots)[2], const BReg (&b)[2][2][2], wfp4a8_acc_t (&c)[2][20]) {
    auto& a = slots[I & 1];
    asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(a.dword4) :: "memory");
    __builtin_amdgcn_sched_barrier(0);
    rotate_half<I, 0, Transposed>(a, b, c);
    __builtin_amdgcn_sched_barrier(0);
    wide_fragment<0, Bank * 10 + I + 1>(slots[(I + 1) & 1]);
    __builtin_amdgcn_sched_barrier(0);
    rotate_half<I, 1, Transposed>(a, b, c);
    if constexpr (I < 8)
        rotate_ten_head<Bank, Transposed, I + 1>(slots, b, c);
}

template <int Bank, bool Transposed, int I = 0, class Load>
__device__ __forceinline__ void rotate_mac(Load load,
    AReg (&slots)[4], const BReg (&b)[2][2][2], wfp4a8_acc_t (&c)[2][16], int rows) {
    // Three fragments start in flight. Retire two at a time, leaving
    // one LDS read outstanding until the final pair. The fourth slot
    // allows the new read to issue between halves of an MMAC group.
    constexpr int kRing = 4;
    constexpr int kAhead = 3;
    auto& a = slots[I % kRing];
    if constexpr (I % 2 == 0) {
        constexpr int kYounger = I < 6 ? 1 : 0;
        asm volatile("s_waitcnt lgkmcnt(%2)"
                     : "+v"(a.dword4), "+v"(slots[I % kRing + 1].dword4)
                     : "i"(kYounger) : "memory");
        __builtin_amdgcn_sched_barrier(0);
    }
    // I == 6 retires the last LDS reads before either early exit.
    // No wave can bypass a barrier, and valid output rows keep the
    // same order of MMACs and groupwise rescaling as the full M128.
    if constexpr (I == 7) {
        if (rows <= 16 * I)
            return;
    }
    rotate_half<I, 0, Transposed>(a, b, c);
    if constexpr (I + kAhead < 8) {
        __builtin_amdgcn_sched_barrier(0);
        wide_fragment<Bank, I + kAhead>(slots[(I + kAhead) % kRing]);
        __builtin_amdgcn_sched_barrier(0);
    }
    rotate_half<I, 1, Transposed>(a, b, c);
    if constexpr (I == 0) {
        __builtin_amdgcn_sched_barrier(0);
        load();
        __builtin_amdgcn_sched_barrier(0);
    }
    if constexpr (I < 7)
        rotate_mac<Bank, Transposed, I + 1>(load, slots, b, c, rows);
}

template <int I, int Slots>
__device__ __forceinline__ void read_transition_ratio(
    uint32_t addr, wfp4a8_acc_t (&rs)[Slots]) {
    asm volatile("ds_read_b128 %0, %1 offset:%c2"
                 : "=&v"(rs[I % Slots]) : "v"(addr), "n"(64*I) : "memory");
}

template <int M, int N, int Slots>
__device__ __forceinline__ void rescale_transition(
    const wfp4a8_acc_t (&rs)[Slots], wfp4a8_acc_t (&c)[2][16]) {
    const auto& r = rs[M % Slots];
    const auto lo_r = make_float2(r[0], r[1]);
    const auto hi_r = make_float2(r[2], r[3]);
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        auto& acc = c[N][2*M+j];
        const auto lo = wfp4a8_pk_mul_f32(make_float2(acc[0], acc[1]), lo_r);
        const auto hi = wfp4a8_pk_mul_f32(make_float2(acc[2], acc[3]), hi_r);
        acc = {lo.x, lo.y, hi.x, hi.y};
    }
}

// Each 4-MMAC half operates on fragment I. Its VALU work targets a
// different M16 across the same G256 boundary.
template <int Bank, int I, int M, int Slots>
__device__ __forceinline__ void transition_fragment(
    AReg (&slots)[4], const BReg (&b)[2][2][2],
    wfp4a8_acc_t (&c)[2][16], const wfp4a8_acc_t (&rs)[Slots]) {
    static_assert(M < 0 || (Bank == 1 ? I-M >= 2 : I < M));
    rotate_half<I, 0, true>(slots[I % 4], b, c);
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (M >= 0)
        rescale_transition<M, 0>(rs, c);
    __builtin_amdgcn_sched_barrier(0);
    rotate_half<I, 1, true>(slots[I % 4], b, c);
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (M >= 0)
        rescale_transition<M, 1>(rs, c);
    __builtin_amdgcn_sched_barrier(0);
}

#endif

template <int Bank, int Fragment, int StagedTiles, bool Matrix9 = false>
__device__ __forceinline__ void accumulate_m144_lds(
    const Addresses& p, AReg (&slots)[2], const BReg (&b)[2][2][2],
    wfp4a8_acc_t (&c)[2][18]) {
    auto& ar = slots[Fragment & 1];
    constexpr int YoungerReads = Fragment + 1 < StagedTiles ? 1 : 0;
    asm volatile("s_waitcnt lgkmcnt(%1)"
                 : "+v"(ar.dword4) : "i"(YoungerReads) : "memory");
    __builtin_amdgcn_sched_barrier(0);
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int tile = 2 * Fragment;
            c[n][tile] = mmac_fp8_bf8(ar.fp8[k], b[n][k][0].fp8, c[n][tile]);
            c[n][tile + 1] = mmac_fp8_bf8(ar.fp8[k], b[n][k][1].fp8, c[n][tile + 1]);
        }
    }
    if constexpr (Fragment + 2 < StagedTiles) {
#if defined(__gfx938__)
        if constexpr (Matrix9)
            wide_fragment<0, Bank * kNineSpan + Fragment + 2>(ar);
        else
#endif
            read_a_one<Bank, Fragment + 2, StagedTiles * 1024>(p, ar);
    }
    if constexpr (Fragment + 1 < StagedTiles)
        accumulate_m144_lds<Bank, Fragment + 1, StagedTiles, Matrix9>(p, slots, b, c);
}

// Register layout shared by the hand-written K64 loops on gfx938.
// C uses v0..127 for M128 or v0..143 for M144. B128, B144
// and B160 name the first VGPR of each weight bank. Decode into
// one bank while the MMACs consume the other.

// Eight FP32 pairs per M16 panel. The same partition is used for zeroing and rescaling.
#define DG_W8_PAIRS0 v[0:1], v[2:3], v[4:5], v[6:7], v[8:9], v[10:11], v[12:13], v[14:15]
#define DG_W8_PAIRS1 v[16:17], v[18:19], v[20:21], v[22:23], v[24:25], v[26:27], v[28:29], v[30:31]
#define DG_W8_PAIRS2 v[32:33], v[34:35], v[36:37], v[38:39], v[40:41], v[42:43], v[44:45], v[46:47]
#define DG_W8_PAIRS3 v[48:49], v[50:51], v[52:53], v[54:55], v[56:57], v[58:59], v[60:61], v[62:63]
#define DG_W8_PAIRS4 v[64:65], v[66:67], v[68:69], v[70:71], v[72:73], v[74:75], v[76:77], v[78:79]
#define DG_W8_PAIRS5 v[80:81], v[82:83], v[84:85], v[86:87], v[88:89], v[90:91], v[92:93], v[94:95]
#define DG_W8_PAIRS6 v[96:97], v[98:99], v[100:101], v[102:103], v[104:105], v[106:107], v[108:109], v[110:111]
#define DG_W8_PAIRS7 v[112:113], v[114:115], v[116:117], v[118:119], v[120:121], v[122:123], v[124:125], v[126:127]
#define DG_W8_PAIRS8 v[128:129], v[130:131], v[132:133], v[134:135], v[136:137], v[138:139], v[140:141], v[142:143]
#define DG_W8_PAIRS9 v[144:145], v[146:147], v[148:149], v[150:151], v[152:153], v[154:155], v[156:157], v[158:159]
#define DG_W8_ZERO4(P0, P1, P2, P3) \
    "v_mov_b64 " #P0 ", 0\n\t" \
    "v_mov_b64 " #P1 ", 0\n\t" \
    "v_mov_b64 " #P2 ", 0\n\t" \
    "v_mov_b64 " #P3 ", 0\n\t"
#define DG_W8_ZERO8(P0, P1, P2, P3, P4, P5, P6, P7) \
    DG_W8_ZERO4(P0, P1, P2, P3) \
    DG_W8_ZERO4(P4, P5, P6, P7)
#define DG_W8_ZERO(PAIRS) DG_W8_ZERO8(PAIRS)
#define DG_W8_SCALE8(P0, P1, P2, P3, P4, P5, P6, P7, LO, HI) \
    "v_pk_mul_f32 " #P0 ", " #P0 ", " #LO "\n\t" \
    "v_pk_mul_f32 " #P1 ", " #P1 ", " #HI "\n\t" \
    "v_pk_mul_f32 " #P2 ", " #P2 ", " #LO "\n\t" \
    "v_pk_mul_f32 " #P3 ", " #P3 ", " #HI "\n\t" \
    "v_pk_mul_f32 " #P4 ", " #P4 ", " #LO "\n\t" \
    "v_pk_mul_f32 " #P5 ", " #P5 ", " #HI "\n\t" \
    "v_pk_mul_f32 " #P6 ", " #P6 ", " #LO "\n\t" \
    "v_pk_mul_f32 " #P7 ", " #P7 ", " #HI "\n\t"
#define DG_W8_SCALE(PAIRS, LO, HI) DG_W8_SCALE8(PAIRS, LO, HI)

// Each K32 half updates the same four C vectors. B is interleaved by N16 and K32.
#define DG_W8_C0 v[0:3], v[4:7], v[8:11], v[12:15]
#define DG_W8_C1 v[16:19], v[20:23], v[24:27], v[28:31]
#define DG_W8_C2 v[32:35], v[36:39], v[40:43], v[44:47]
#define DG_W8_C3 v[48:51], v[52:55], v[56:59], v[60:63]
#define DG_W8_C4 v[64:67], v[68:71], v[72:75], v[76:79]
#define DG_W8_C5 v[80:83], v[84:87], v[88:91], v[92:95]
#define DG_W8_C6 v[96:99], v[100:103], v[104:107], v[108:111]
#define DG_W8_C7 v[112:115], v[116:119], v[120:123], v[124:127]
#define DG_W8_C8 v[128:131], v[132:135], v[136:139], v[140:143]
#define DG_W8_B128_LO v[128:129], v[130:131], v[136:137], v[138:139]
#define DG_W8_B128_HI v[132:133], v[134:135], v[140:141], v[142:143]
#define DG_W8_B144_LO v[144:145], v[146:147], v[152:153], v[154:155]
#define DG_W8_B144_HI v[148:149], v[150:151], v[156:157], v[158:159]
#define DG_W8_B160_LO v[160:161], v[162:163], v[168:169], v[170:171]
#define DG_W8_B160_HI v[164:165], v[166:167], v[172:173], v[174:175]

// For a peeled K0, all low K32 instructions can read a single zero
// quartet. Use the final destination so its first write is its last read.
// The high half and subsequent K64 steps always accumulate into C.
#define DG_W8_ACC(C) C
#define DG_W8_INIT128(C) v[124:127]
#define DG_W8_INIT144(C) v[140:143]
#define DG_W8_MAC(C, A, B, D, FMT) "v_mmac_f32_16x16x32_fp8_bf8 " #C ", " #A ", " #B ", " #D FMT "\n\t"
#define DG_W8_MMAC(C, A, B, FMT) DG_W8_MAC(C, A, B, C, FMT)
#define DG_W8_APPLY(C, A, B, D, FMT) DG_W8_MAC(C, A, B, D, FMT)
#define DG_W8_MMAC4(C0, C1, C2, C3, A, B0, B1, B2, B3, FMT, MID, SRC) \
    DG_W8_APPLY(C0, A, B0, SRC(C0), FMT) \
    DG_W8_APPLY(C1, A, B1, SRC(C1), FMT) \
    MID \
    DG_W8_APPLY(C2, A, B2, SRC(C2), FMT) \
    DG_W8_APPLY(C3, A, B3, SRC(C3), FMT)
// Expand the C/B lists before MMAC4. MID runs after the first two MMACs.
#define DG_W8_LOW(C, A, B, FMT, MID, SRC) DG_W8_MMAC4(C, A, B, FMT, MID, SRC)
#define DG_W8_K32(C, A, B, FMT, MID) DG_W8_MMAC4(C, A, B, FMT, MID, DG_W8_ACC)
#define DG_W8_ROW_FROM(M, A0, A1, B, FMT, MASK0, MASK1, SRC) \
    DG_W8_LOW(DG_W8_C##M, A0, DG_W8_B##B##_LO, FMT, MASK0, SRC) \
    DG_W8_K32(DG_W8_C##M, A1, DG_W8_B##B##_HI, FMT, MASK1)
#define DG_W8_ROW_MASK(M, A0, A1, B, FMT, MASK0, MASK1) \
    DG_W8_ROW_FROM(M, A0, A1, B, FMT, MASK0, MASK1, DG_W8_ACC)
#define DG_W8_ROW(M, A0, A1, B, FMT) DG_W8_ROW_MASK(M, A0, A1, B, FMT, "", "")

#define DG_W8_MASK128(DST, SRC) "ds_read_mask_b32 " #DST ", v176, " #SRC ", v177\n\t"
#define DG_W8_MASK144(DST, SRC) "ds_read_mask_b32 " #DST ", v189, " #SRC ", v190\n\t"
#define DG_W8_UNPACK(LO, HI, SRC) \
    "v_bfrev_b32 " #HI ", " #SRC "\n\t" \
    "v_and_b32 " #LO ", s47, " #SRC "\n\t" \
    "v_and_b32 " #HI ", s47, " #HI "\n\t"
#define DG_W8_READ_A(DST, OFFSET) \
    "ds_read_matrix_trans_format " #DST ", m0 offset:" #OFFSET \
    " element:0x1 row:0x3 col:0x1 alt:0x0\n\t"

#if defined(__FAST_MATH__) && defined(__gfx938__)
template <PrefillVariant kVariant>
__device__ __forceinline__ void gemm_ten_activated(
    const int8_t* input, const int8_t* weight, char* lds, int valid_m,
    const float* q_input, const float* q_weight, float q_cap,
    wfp4a8_acc_t (&c)[2][20]) {
    constexpr int K=5120, FullN=4608, M16Tiles=10;
    constexpr bool Groupwise=false;
    static_assert(kWfp4a8Bf8Restore == 0x1p14f);
    static_assert(kWideTen<kVariant>);
    static_assert(M16Tiles > 0 && M16Tiles <= 10);
    uint32_t local_tid = threadIdx.x;
    if constexpr (uses_matrix(kVariant) && M16Tiles != 8)
        asm volatile("" : "+v"(local_tid) :: "memory");
    const uint32_t tid = uses_matrix(kVariant) ? local_tid & 511u : local_tid;
    const uint32_t lane = tid & 63u;
    const uint32_t row = lane & 15u;
    const uint32_t k_group = lane >> 4;
    const uint32_t a_row = tid >> 2;
    const uint32_t a_col = ((tid & 3u) ^ ((a_row >> 1) & 3u)) << 4;
    const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(tid >> 6));
    const uint32_t lds_base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(lds));
    const uint32_t staged_ninth_row = a_row + kM < valid_m ? a_row + kM : valid_m - 1;
    const uint32_t ninth_row = (kM + row < valid_m) ? kM + row : valid_m - 1;
    Addresses p{
        wfp4a8_a_resource(reinterpret_cast<const char*>(input), K, valid_m),
        wfp4a8_b_resource(reinterpret_cast<const char*>(weight)),
        (a_row < valid_m ? a_row : valid_m - 1) * K + a_col,
        staged_ninth_row * K + a_col,
        (k_group << 8) + (row << 4),
        lds_base + (static_cast<uint32_t>(wave) << 10),
        lds_base + (row << 6) + ((k_group ^ ((row >> 1) & 3u)) << 4),
        wave,
    };
#if defined(__gfx938__)
    if constexpr (M16Tiles == 10 && kWideTen<kVariant>) {
        static_assert(K == (Groupwise ? 2304 : 5120));
        static_assert(FullN == (Groupwise ? 5120 : 4608));
        const uint32_t w = static_cast<uint32_t>(wave);
        const uint32_t first = (w < 5 ? w : 0u)*32u;
        const uint64_t address = reinterpret_cast<uint64_t>(input+first*K);
        const uint64_t addr = uint64_t(uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(address)))) |
            (uint64_t(uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(address >> 32)))) << 32);
        const uint32_t base = __builtin_amdgcn_readfirstlane(lds_base) | 0x80000000u;
        const uint32_t d0 = base + first * 64u;
        const uint32_t d1 = d0 + 10240u;
        const uint32_t ctrl = __builtin_amdgcn_readfirstlane((3u << 16) |
             (w==4 ? uint32_t(160-valid_m)<<8 : 0u));
        using Gate = vec<float,8>;
        const uint32_t last = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(valid_m - 1));
        const uint32_t cap = __builtin_amdgcn_readfirstlane(__float_as_uint(q_cap));
        const uint64_t iq = reinterpret_cast<uintptr_t>(q_input);
        const uint64_t wq = reinterpret_cast<uintptr_t>(q_weight);
        Gate gate0, gate1, gate2, gate3, gate4, gate5, gate6, gate7, gate8, gate9;
            asm volatile(
                "s_waitcnt vmcnt(0) lgkmcnt(0)\n\t"
                "s_mov_b32 m0, %[base]\n\t"
                "s_mov_b64 s[40:41], %[addr]\n\t"
                "s_and_b32 s41, s41, 0xffff\n\t"
                "s_mov_b32 s42, 5120\n\t"
                "s_mov_b32 s43, %[ctrl]\n\t"
                "s_mov_b32 s44, 80\n\t"
                "s_lshl_b32 s45, %[wave], 10\n\t"
                "s_add_u32 s46, s45, 8192\n\t"
                "s_mov_b32 s47, 0x8e8e8e8e\n\t"
                "v_mbcnt_lo_u32_b32 v184, -1, 0\n\t"
                "v_mbcnt_hi_u32_b32 v184, -1, v184\n\t"
                "v_lshlrev_b32 v184, 4, v184\n\t"
                "s_cmp_ge_u32 %[wave], 5\n\t"
                "s_cbranch_scc1 1f\n\t"
                "s_nop 0\n\t"
                "matrix_load_64x32_b8 s[40:43], %[d0], moffset:0 t lds\n\t"
                "s_add_u32 s40, s40, 64\n\t"
                "s_addc_u32 s41, s41, 0\n\t"
                "1:\n\t"
                "buffer_load_dwordx4 v[160:163], v184, %[bres], s45 offen\n\t"
                "buffer_load_dwordx4 v[168:171], v184, %[bres], s46 offen\n\t"
                DG_W8_ZERO(DG_W8_PAIRS0)
                DG_W8_ZERO(DG_W8_PAIRS1)
                DG_W8_ZERO(DG_W8_PAIRS2)
                DG_W8_ZERO(DG_W8_PAIRS3)
                DG_W8_ZERO(DG_W8_PAIRS4)
                DG_W8_ZERO(DG_W8_PAIRS5)
                DG_W8_ZERO(DG_W8_PAIRS6)
                DG_W8_ZERO(DG_W8_PAIRS7)
                DG_W8_ZERO(DG_W8_PAIRS8)
                DG_W8_ZERO(DG_W8_PAIRS9)
                "s_waitcnt vmcnt(2)\n\t"
                "s_barrier\n\t"
                "2:\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:0 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:1024 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_cmp_ge_u32 %[wave], 5\n\t"
                "s_cbranch_scc1 1f\n\t"
                "s_nop 0\n\t"
                "matrix_load_64x32_b8 s[40:43], %[d1], moffset:0 t lds\n\t"
                "s_add_u32 s40, s40, 64\n\t"
                "s_addc_u32 s41, s41, 0\n\t"
                "1:\n\t"
                "s_add_u32 s45, s45, 147456\n\t"
                "s_add_u32 s46, s45, 8192\n\t"
                "v_bfrev_b32 v167, v163\n\t"
                "v_and_b32 v166, s47, v163\n\t"
                "v_and_b32 v167, s47, v167\n\t"
                "v_bfrev_b32 v165, v161\n\t"
                "v_and_b32 v164, s47, v161\n\t"
                "v_and_b32 v165, s47, v165\n\t"
                "v_bfrev_b32 v163, v162\n\t"
                "v_and_b32 v162, s47, v162\n\t"
                "v_and_b32 v163, s47, v163\n\t"
                "v_bfrev_b32 v161, v160\n\t"
                "v_and_b32 v160, s47, v160\n\t"
                "v_and_b32 v161, s47, v161\n\t"
                "v_bfrev_b32 v175, v171\n\t"
                "v_and_b32 v174, s47, v171\n\t"
                "v_and_b32 v175, s47, v175\n\t"
                "v_bfrev_b32 v173, v169\n\t"
                "v_and_b32 v172, s47, v169\n\t"
                "v_and_b32 v173, s47, v173\n\t"
                "v_bfrev_b32 v171, v170\n\t"
                "v_and_b32 v170, s47, v170\n\t"
                "v_and_b32 v171, s47, v171\n\t"
                "v_bfrev_b32 v169, v168\n\t"
                "v_and_b32 v168, s47, v168\n\t"
                "v_and_b32 v169, s47, v169\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[0:3], v[176:177], v[160:161], v[0:3]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[4:7], v[176:177], v[162:163], v[4:7]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[8:11], v[176:177], v[168:169], v[8:11]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[12:15], v[176:177], v[170:171], v[12:15]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[0:3], v[178:179], v[164:165], v[0:3]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[4:7], v[178:179], v[166:167], v[4:7]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[8:11], v[178:179], v[172:173], v[8:11]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[12:15], v[178:179], v[174:175], v[12:15]\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:2048 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[16:19], v[180:181], v[160:161], v[16:19]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[20:23], v[180:181], v[162:163], v[20:23]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[24:27], v[180:181], v[168:169], v[24:27]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[28:31], v[180:181], v[170:171], v[28:31]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[16:19], v[182:183], v[164:165], v[16:19]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[20:23], v[182:183], v[166:167], v[20:23]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[24:27], v[182:183], v[172:173], v[24:27]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[28:31], v[182:183], v[174:175], v[28:31]\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:3072 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[32:35], v[176:177], v[160:161], v[32:35]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[36:39], v[176:177], v[162:163], v[36:39]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[40:43], v[176:177], v[168:169], v[40:43]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[44:47], v[176:177], v[170:171], v[44:47]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[32:35], v[178:179], v[164:165], v[32:35]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[36:39], v[178:179], v[166:167], v[36:39]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[40:43], v[178:179], v[172:173], v[40:43]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[44:47], v[178:179], v[174:175], v[44:47]\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:4096 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[48:51], v[180:181], v[160:161], v[48:51]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[52:55], v[180:181], v[162:163], v[52:55]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[56:59], v[180:181], v[168:169], v[56:59]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[60:63], v[180:181], v[170:171], v[60:63]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[48:51], v[182:183], v[164:165], v[48:51]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[52:55], v[182:183], v[166:167], v[52:55]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[56:59], v[182:183], v[172:173], v[56:59]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[60:63], v[182:183], v[174:175], v[60:63]\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:5120 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[64:67], v[176:177], v[160:161], v[64:67]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[68:71], v[176:177], v[162:163], v[68:71]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[72:75], v[176:177], v[168:169], v[72:75]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[76:79], v[176:177], v[170:171], v[76:79]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[64:67], v[178:179], v[164:165], v[64:67]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[68:71], v[178:179], v[166:167], v[68:71]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[72:75], v[178:179], v[172:173], v[72:75]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[76:79], v[178:179], v[174:175], v[76:79]\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:6144 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[80:83], v[180:181], v[160:161], v[80:83]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[84:87], v[180:181], v[162:163], v[84:87]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[88:91], v[180:181], v[168:169], v[88:91]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[92:95], v[180:181], v[170:171], v[92:95]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[80:83], v[182:183], v[164:165], v[80:83]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[84:87], v[182:183], v[166:167], v[84:87]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[88:91], v[182:183], v[172:173], v[88:91]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[92:95], v[182:183], v[174:175], v[92:95]\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:7168 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[96:99], v[176:177], v[160:161], v[96:99]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[100:103], v[176:177], v[162:163], v[100:103]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[104:107], v[176:177], v[168:169], v[104:107]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[108:111], v[176:177], v[170:171], v[108:111]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[96:99], v[178:179], v[164:165], v[96:99]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[100:103], v[178:179], v[166:167], v[100:103]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[104:107], v[178:179], v[172:173], v[104:107]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[108:111], v[178:179], v[174:175], v[108:111]\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:8192 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[112:115], v[180:181], v[160:161], v[112:115]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[116:119], v[180:181], v[162:163], v[116:119]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[120:123], v[180:181], v[168:169], v[120:123]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[124:127], v[180:181], v[170:171], v[124:127]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[112:115], v[182:183], v[164:165], v[112:115]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[116:119], v[182:183], v[166:167], v[116:119]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[120:123], v[182:183], v[172:173], v[120:123]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[124:127], v[182:183], v[174:175], v[124:127]\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:9216 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[128:131], v[176:177], v[160:161], v[128:131]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[132:135], v[176:177], v[162:163], v[132:135]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[136:139], v[176:177], v[168:169], v[136:139]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[140:143], v[176:177], v[170:171], v[140:143]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[128:131], v[178:179], v[164:165], v[128:131]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[132:135], v[178:179], v[166:167], v[132:135]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[136:139], v[178:179], v[172:173], v[136:139]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[140:143], v[178:179], v[174:175], v[140:143]\n\t"
                "s_waitcnt lgkmcnt(0)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[144:147], v[180:181], v[160:161], v[144:147]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[148:151], v[180:181], v[162:163], v[148:151]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[152:155], v[180:181], v[168:169], v[152:155]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[156:159], v[180:181], v[170:171], v[156:159]\n\t"
                "buffer_load_dwordx4 v[160:163], v184, %[bres], s45 offen\n\t"
                "buffer_load_dwordx4 v[168:171], v184, %[bres], s46 offen\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[144:147], v[182:183], v[164:165], v[144:147]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[148:151], v[182:183], v[166:167], v[148:151]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[152:155], v[182:183], v[172:173], v[152:155]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[156:159], v[182:183], v[174:175], v[156:159]\n\t"
                "s_sub_u32 s44, s44, 1\n\t"
                "s_waitcnt vmcnt(2)\n\t"
                "s_barrier\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:10240 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:11264 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_cmp_eq_u32 s44, 1\n\t"
                "s_cbranch_scc1 4f\n\t"
                "s_cmp_ge_u32 %[wave], 5\n\t"
                "s_cbranch_scc1 1f\n\t"
                "s_nop 0\n\t"
                "matrix_load_64x32_b8 s[40:43], %[d0], moffset:0 t lds\n\t"
                "s_add_u32 s40, s40, 64\n\t"
                "s_addc_u32 s41, s41, 0\n\t"
                "1:\n\t"
                "s_add_u32 s45, s45, 147456\n\t"
                "s_add_u32 s46, s45, 8192\n\t"
                "4:\n\t"
                "v_bfrev_b32 v167, v163\n\t"
                "v_and_b32 v166, s47, v163\n\t"
                "v_and_b32 v167, s47, v167\n\t"
                "v_bfrev_b32 v165, v161\n\t"
                "v_and_b32 v164, s47, v161\n\t"
                "v_and_b32 v165, s47, v165\n\t"
                "v_bfrev_b32 v163, v162\n\t"
                "v_and_b32 v162, s47, v162\n\t"
                "v_and_b32 v163, s47, v163\n\t"
                "v_bfrev_b32 v161, v160\n\t"
                "v_and_b32 v160, s47, v160\n\t"
                "v_and_b32 v161, s47, v161\n\t"
                "v_bfrev_b32 v175, v171\n\t"
                "v_and_b32 v174, s47, v171\n\t"
                "v_and_b32 v175, s47, v175\n\t"
                "v_bfrev_b32 v173, v169\n\t"
                "v_and_b32 v172, s47, v169\n\t"
                "v_and_b32 v173, s47, v173\n\t"
                "v_bfrev_b32 v171, v170\n\t"
                "v_and_b32 v170, s47, v170\n\t"
                "v_and_b32 v171, s47, v171\n\t"
                "v_bfrev_b32 v169, v168\n\t"
                "v_and_b32 v168, s47, v168\n\t"
                "v_and_b32 v169, s47, v169\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[0:3], v[176:177], v[160:161], v[0:3]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[4:7], v[176:177], v[162:163], v[4:7]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[8:11], v[176:177], v[168:169], v[8:11]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[12:15], v[176:177], v[170:171], v[12:15]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[0:3], v[178:179], v[164:165], v[0:3]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[4:7], v[178:179], v[166:167], v[4:7]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[8:11], v[178:179], v[172:173], v[8:11]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[12:15], v[178:179], v[174:175], v[12:15]\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:12288 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[16:19], v[180:181], v[160:161], v[16:19]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[20:23], v[180:181], v[162:163], v[20:23]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[24:27], v[180:181], v[168:169], v[24:27]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[28:31], v[180:181], v[170:171], v[28:31]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[16:19], v[182:183], v[164:165], v[16:19]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[20:23], v[182:183], v[166:167], v[20:23]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[24:27], v[182:183], v[172:173], v[24:27]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[28:31], v[182:183], v[174:175], v[28:31]\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:13312 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[32:35], v[176:177], v[160:161], v[32:35]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[36:39], v[176:177], v[162:163], v[36:39]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[40:43], v[176:177], v[168:169], v[40:43]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[44:47], v[176:177], v[170:171], v[44:47]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[32:35], v[178:179], v[164:165], v[32:35]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[36:39], v[178:179], v[166:167], v[36:39]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[40:43], v[178:179], v[172:173], v[40:43]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[44:47], v[178:179], v[174:175], v[44:47]\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:14336 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[48:51], v[180:181], v[160:161], v[48:51]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[52:55], v[180:181], v[162:163], v[52:55]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[56:59], v[180:181], v[168:169], v[56:59]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[60:63], v[180:181], v[170:171], v[60:63]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[48:51], v[182:183], v[164:165], v[48:51]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[52:55], v[182:183], v[166:167], v[52:55]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[56:59], v[182:183], v[172:173], v[56:59]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[60:63], v[182:183], v[174:175], v[60:63]\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:15360 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[64:67], v[176:177], v[160:161], v[64:67]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[68:71], v[176:177], v[162:163], v[68:71]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[72:75], v[176:177], v[168:169], v[72:75]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[76:79], v[176:177], v[170:171], v[76:79]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[64:67], v[178:179], v[164:165], v[64:67]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[68:71], v[178:179], v[166:167], v[68:71]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[72:75], v[178:179], v[172:173], v[72:75]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[76:79], v[178:179], v[174:175], v[76:79]\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:16384 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[80:83], v[180:181], v[160:161], v[80:83]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[84:87], v[180:181], v[162:163], v[84:87]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[88:91], v[180:181], v[168:169], v[88:91]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[92:95], v[180:181], v[170:171], v[92:95]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[80:83], v[182:183], v[164:165], v[80:83]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[84:87], v[182:183], v[166:167], v[84:87]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[88:91], v[182:183], v[172:173], v[88:91]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[92:95], v[182:183], v[174:175], v[92:95]\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:17408 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[96:99], v[176:177], v[160:161], v[96:99]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[100:103], v[176:177], v[162:163], v[100:103]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[104:107], v[176:177], v[168:169], v[104:107]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[108:111], v[176:177], v[170:171], v[108:111]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[96:99], v[178:179], v[164:165], v[96:99]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[100:103], v[178:179], v[166:167], v[100:103]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[104:107], v[178:179], v[172:173], v[104:107]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[108:111], v[178:179], v[174:175], v[108:111]\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:18432 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[112:115], v[180:181], v[160:161], v[112:115]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[116:119], v[180:181], v[162:163], v[116:119]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[120:123], v[180:181], v[168:169], v[120:123]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[124:127], v[180:181], v[170:171], v[124:127]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[112:115], v[182:183], v[164:165], v[112:115]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[116:119], v[182:183], v[166:167], v[116:119]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[120:123], v[182:183], v[172:173], v[120:123]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[124:127], v[182:183], v[174:175], v[124:127]\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:19456 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[128:131], v[176:177], v[160:161], v[128:131]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[132:135], v[176:177], v[162:163], v[132:135]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[136:139], v[176:177], v[168:169], v[136:139]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[140:143], v[176:177], v[170:171], v[140:143]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[128:131], v[178:179], v[164:165], v[128:131]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[132:135], v[178:179], v[166:167], v[132:135]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[136:139], v[178:179], v[172:173], v[136:139]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[140:143], v[178:179], v[174:175], v[140:143]\n\t"
                "s_waitcnt lgkmcnt(0)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[144:147], v[180:181], v[160:161], v[144:147]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[148:151], v[180:181], v[162:163], v[148:151]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[152:155], v[180:181], v[168:169], v[152:155]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[156:159], v[180:181], v[170:171], v[156:159]\n\t"
                "s_cmp_eq_u32 s44, 1\n\t"
                "s_cbranch_scc1 6f\n\t"
                "buffer_load_dwordx4 v[160:163], v184, %[bres], s45 offen\n\t"
                "buffer_load_dwordx4 v[168:171], v184, %[bres], s46 offen\n\t"
                "6:\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[144:147], v[182:183], v[164:165], v[144:147]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[148:151], v[182:183], v[166:167], v[148:151]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[152:155], v[182:183], v[172:173], v[152:155]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[156:159], v[182:183], v[174:175], v[156:159]\n\t"
                "s_sub_u32 s44, s44, 1\n\t"
                "s_cmp_eq_u32 s44, 0\n\t"
                "s_cbranch_scc1 7f\n\t"
                "s_waitcnt vmcnt(2)\n\t"
                "s_barrier\n\t"
                "s_branch 2b\n\t"
                "7:\n\t"
                "s_waitcnt vmcnt(0) lgkmcnt(0)\n\t"
                "s_nop 1\n\t"
                "s_lshl_b32 s40, %[wave], 7\n\t"
                "s_lshl_b32 s41, %[last], 2\n\t"
                "v_lshrrev_b32 v176, 3, v184\n\t"
                "v_lshrrev_b32 v177, 2, v184\n\t"
                "v_and_b32 v176, 96, v176\n\t"
                "v_and_b32 v178, 60, v177\n\t"
                "v_or_b32 v176, s40, v176\n\t"
                "v_add_u32_e32 v179, 576, v178\n\t"
                "v_min_u32_e32 v179, s41, v179\n\t"
                "global_load_dwordx4 v[160:163], v176, %[wq] offset:0\n\t"
                "global_load_dwordx4 v[164:167], v176, %[wq] offset:16\n\t"
                "global_load_dwordx4 v[168:171], v176, %[wq] offset:1024\n\t"
                "global_load_dwordx4 v[172:175], v176, %[wq] offset:1040\n\t"
                "global_load_dword v180, v177, %[iq] offset:0\n\t"
                "global_load_dword v181, v177, %[iq] offset:256\n\t"
                "global_load_dword v182, v178, %[iq] offset:512\n\t"
                "global_load_dword v183, v179, %[iq] offset:0\n\t"
                "s_or_b32 s43, %[cap], 0x80000000\n\t"
                "v_mov_b32_e32 v184, s43\n\t"
                "v_mov_b32_e32 v179, %[cap]\n\t"
                "s_waitcnt vmcnt(4)\n\t"
                "v_mov_b32_e32 v176, v161\n\t"
                "v_mov_b32_e32 v177, v165\n\t"
                "v_mov_b32_e32 v161, v162\n\t"
                "v_mov_b32_e32 v165, v166\n\t"
                "v_mov_b32_e32 v162, v176\n\t"
                "v_mov_b32_e32 v166, v177\n\t"
                "v_mov_b32_e32 v176, v169\n\t"
                "v_mov_b32_e32 v177, v173\n\t"
                "v_mov_b32_e32 v169, v170\n\t"
                "v_mov_b32_e32 v173, v174\n\t"
                "v_mov_b32_e32 v170, v176\n\t"
                "v_mov_b32_e32 v174, v177\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "v_mul_f32_e32 v180, 0x46800000, v180\n\t"
                "v_mul_f32_e32 v181, 0x46800000, v181\n\t"
                "v_mul_f32_e32 v182, 0x46800000, v182\n\t"
                "v_mul_f32_e32 v183, 0x46800000, v183\n\t"
                "ds_bpermute_b32 v176, v178, v180 offset:0\n\t"
                "v_pk_mul_f32 v[0:1], v[0:1], v[160:161]\n\t"
                "v_pk_mul_f32 v[8:9], v[8:9], v[168:169]\n\t"
                "v_pk_mul_f32 v[2:3], v[2:3], v[164:165]\n\t"
                "v_pk_mul_f32 v[10:11], v[10:11], v[172:173]\n\t"
                "v_pk_mul_f32 v[4:5], v[4:5], v[162:163]\n\t"
                "v_pk_mul_f32 v[12:13], v[12:13], v[170:171]\n\t"
                "v_pk_mul_f32 v[6:7], v[6:7], v[166:167]\n\t"
                "v_pk_mul_f32 v[14:15], v[14:15], v[174:175]\n\t"
                "s_waitcnt lgkmcnt(0)\n\t"
                "v_mov_b32_e32 v177, v176\n\t"
                "v_pk_mul_f32 v[0:1], v[0:1], v[176:177]\n\t"
                "v_pk_mul_f32 v[8:9], v[8:9], v[176:177]\n\t"
                "v_pk_mul_f32 v[2:3], v[2:3], v[176:177]\n\t"
                "v_pk_mul_f32 v[10:11], v[10:11], v[176:177]\n\t"
                "v_pk_mul_f32 v[4:5], v[4:5], v[176:177]\n\t"
                "v_pk_mul_f32 v[12:13], v[12:13], v[176:177]\n\t"
                "v_pk_mul_f32 v[6:7], v[6:7], v[176:177]\n\t"
                "v_pk_mul_f32 v[14:15], v[14:15], v[176:177]\n\t"
                "v_mov_b32_e32 v176, 0xbfb8aa3b\n\t"
                "v_mov_b32_e32 v177, v176\n\t"
                "v_min_f32_e32 v0, %[cap], v0\n\t"
                "v_med3_f32 v8, v8, v184, v179\n\t"
                "v_min_f32_e32 v1, %[cap], v1\n\t"
                "v_med3_f32 v9, v9, v184, v179\n\t"
                "v_min_f32_e32 v2, %[cap], v2\n\t"
                "v_med3_f32 v10, v10, v184, v179\n\t"
                "v_min_f32_e32 v3, %[cap], v3\n\t"
                "v_med3_f32 v11, v11, v184, v179\n\t"
                "v_min_f32_e32 v4, %[cap], v4\n\t"
                "v_med3_f32 v12, v12, v184, v179\n\t"
                "v_min_f32_e32 v5, %[cap], v5\n\t"
                "v_med3_f32 v13, v13, v184, v179\n\t"
                "v_min_f32_e32 v6, %[cap], v6\n\t"
                "v_med3_f32 v14, v14, v184, v179\n\t"
                "v_min_f32_e32 v7, %[cap], v7\n\t"
                "v_med3_f32 v15, v15, v184, v179\n\t"
                "v_pk_mul_f32 v[8:9], v[0:1], v[8:9]\n\t"
                "v_pk_mul_f32 v[10:11], v[2:3], v[10:11]\n\t"
                "v_pk_mul_f32 v[12:13], v[4:5], v[12:13]\n\t"
                "v_pk_mul_f32 v[14:15], v[6:7], v[14:15]\n\t"
                "v_pk_mul_f32 v[0:1], v[176:177], v[0:1]\n\t"
                "v_pk_mul_f32 v[2:3], v[176:177], v[2:3]\n\t"
                "v_pk_mul_f32 v[4:5], v[176:177], v[4:5]\n\t"
                "v_pk_mul_f32 v[6:7], v[176:177], v[6:7]\n\t"
                "v_mov_b32_e32 v176, 1.0\n\t"
                "v_mov_b32_e32 v177, 1.0\n\t"
                "v_exp_f32_e32 v0, v0\n\t"
                "v_exp_f32_e32 v1, v1\n\t"
                "v_exp_f32_e32 v2, v2\n\t"
                "v_exp_f32_e32 v3, v3\n\t"
                "v_exp_f32_e32 v4, v4\n\t"
                "v_exp_f32_e32 v5, v5\n\t"
                "v_exp_f32_e32 v6, v6\n\t"
                "v_exp_f32_e32 v7, v7\n\t"
                "v_pk_add_f32 v[0:1], v[176:177], v[0:1]\n\t"
                "v_pk_add_f32 v[2:3], v[176:177], v[2:3]\n\t"
                "v_pk_add_f32 v[4:5], v[176:177], v[4:5]\n\t"
                "v_pk_add_f32 v[6:7], v[176:177], v[6:7]\n\t"
                "v_rcp_f32_e32 v0, v0\n\t"
                "v_rcp_f32_e32 v1, v1\n\t"
                "v_rcp_f32_e32 v2, v2\n\t"
                "v_rcp_f32_e32 v3, v3\n\t"
                "v_rcp_f32_e32 v4, v4\n\t"
                "v_rcp_f32_e32 v5, v5\n\t"
                "v_rcp_f32_e32 v6, v6\n\t"
                "v_rcp_f32_e32 v7, v7\n\t"
                "v_pk_mul_f32 v[0:1], v[8:9], v[0:1]\n\t"
                "v_pk_mul_f32 v[2:3], v[10:11], v[2:3]\n\t"
                "v_pk_mul_f32 v[4:5], v[12:13], v[4:5]\n\t"
                "v_pk_mul_f32 v[6:7], v[14:15], v[6:7]\n\t"
                "ds_bpermute_b32 v8, v178, v180 offset:64\n\t"
                "ds_bpermute_b32 v10, v178, v180 offset:128\n\t"
                "ds_bpermute_b32 v12, v178, v180 offset:192\n\t"
                "v_pk_mul_f32 v[16:17], v[16:17], v[160:161]\n\t"
                "v_pk_mul_f32 v[24:25], v[24:25], v[168:169]\n\t"
                "v_pk_mul_f32 v[18:19], v[18:19], v[164:165]\n\t"
                "v_pk_mul_f32 v[26:27], v[26:27], v[172:173]\n\t"
                "v_pk_mul_f32 v[20:21], v[20:21], v[162:163]\n\t"
                "v_pk_mul_f32 v[28:29], v[28:29], v[170:171]\n\t"
                "v_pk_mul_f32 v[22:23], v[22:23], v[166:167]\n\t"
                "v_pk_mul_f32 v[30:31], v[30:31], v[174:175]\n\t"
                "s_waitcnt lgkmcnt(0)\n\t"
                "v_mov_b32_e32 v9, v8\n\t"
                "v_pk_mul_f32 v[16:17], v[16:17], v[8:9]\n\t"
                "v_pk_mul_f32 v[24:25], v[24:25], v[8:9]\n\t"
                "v_pk_mul_f32 v[18:19], v[18:19], v[8:9]\n\t"
                "v_pk_mul_f32 v[26:27], v[26:27], v[8:9]\n\t"
                "v_pk_mul_f32 v[20:21], v[20:21], v[8:9]\n\t"
                "v_pk_mul_f32 v[28:29], v[28:29], v[8:9]\n\t"
                "v_pk_mul_f32 v[22:23], v[22:23], v[8:9]\n\t"
                "v_pk_mul_f32 v[30:31], v[30:31], v[8:9]\n\t"
                "v_mov_b32_e32 v176, 0xbfb8aa3b\n\t"
                "v_mov_b32_e32 v177, v176\n\t"
                "v_min_f32_e32 v16, %[cap], v16\n\t"
                "v_med3_f32 v24, v24, v184, v179\n\t"
                "v_min_f32_e32 v17, %[cap], v17\n\t"
                "v_med3_f32 v25, v25, v184, v179\n\t"
                "v_min_f32_e32 v18, %[cap], v18\n\t"
                "v_med3_f32 v26, v26, v184, v179\n\t"
                "v_min_f32_e32 v19, %[cap], v19\n\t"
                "v_med3_f32 v27, v27, v184, v179\n\t"
                "v_min_f32_e32 v20, %[cap], v20\n\t"
                "v_med3_f32 v28, v28, v184, v179\n\t"
                "v_min_f32_e32 v21, %[cap], v21\n\t"
                "v_med3_f32 v29, v29, v184, v179\n\t"
                "v_min_f32_e32 v22, %[cap], v22\n\t"
                "v_med3_f32 v30, v30, v184, v179\n\t"
                "v_min_f32_e32 v23, %[cap], v23\n\t"
                "v_med3_f32 v31, v31, v184, v179\n\t"
                "v_pk_mul_f32 v[24:25], v[16:17], v[24:25]\n\t"
                "v_pk_mul_f32 v[26:27], v[18:19], v[26:27]\n\t"
                "v_pk_mul_f32 v[28:29], v[20:21], v[28:29]\n\t"
                "v_pk_mul_f32 v[30:31], v[22:23], v[30:31]\n\t"
                "v_pk_mul_f32 v[16:17], v[176:177], v[16:17]\n\t"
                "v_pk_mul_f32 v[18:19], v[176:177], v[18:19]\n\t"
                "v_pk_mul_f32 v[20:21], v[176:177], v[20:21]\n\t"
                "v_pk_mul_f32 v[22:23], v[176:177], v[22:23]\n\t"
                "v_mov_b32_e32 v14, 1.0\n\t"
                "v_mov_b32_e32 v15, 1.0\n\t"
                "v_exp_f32_e32 v16, v16\n\t"
                "v_exp_f32_e32 v17, v17\n\t"
                "v_exp_f32_e32 v18, v18\n\t"
                "v_exp_f32_e32 v19, v19\n\t"
                "v_exp_f32_e32 v20, v20\n\t"
                "v_exp_f32_e32 v21, v21\n\t"
                "v_exp_f32_e32 v22, v22\n\t"
                "v_exp_f32_e32 v23, v23\n\t"
                "v_pk_add_f32 v[16:17], v[14:15], v[16:17]\n\t"
                "v_pk_add_f32 v[18:19], v[14:15], v[18:19]\n\t"
                "v_pk_add_f32 v[20:21], v[14:15], v[20:21]\n\t"
                "v_pk_add_f32 v[22:23], v[14:15], v[22:23]\n\t"
                "v_rcp_f32_e32 v16, v16\n\t"
                "v_rcp_f32_e32 v17, v17\n\t"
                "v_rcp_f32_e32 v18, v18\n\t"
                "v_rcp_f32_e32 v19, v19\n\t"
                "v_rcp_f32_e32 v20, v20\n\t"
                "v_rcp_f32_e32 v21, v21\n\t"
                "v_rcp_f32_e32 v22, v22\n\t"
                "v_rcp_f32_e32 v23, v23\n\t"
                "v_pk_mul_f32 v[16:17], v[24:25], v[16:17]\n\t"
                "v_pk_mul_f32 v[18:19], v[26:27], v[18:19]\n\t"
                "v_pk_mul_f32 v[20:21], v[28:29], v[20:21]\n\t"
                "v_pk_mul_f32 v[22:23], v[30:31], v[22:23]\n\t"
                "ds_bpermute_b32 v24, v178, v181 offset:0\n\t"
                "ds_bpermute_b32 v26, v178, v181 offset:64\n\t"
                "ds_bpermute_b32 v28, v178, v181 offset:128\n\t"
                "ds_bpermute_b32 v30, v178, v181 offset:192\n\t"
                "v_pk_mul_f32 v[32:33], v[32:33], v[160:161]\n\t"
                "v_pk_mul_f32 v[40:41], v[40:41], v[168:169]\n\t"
                "v_pk_mul_f32 v[34:35], v[34:35], v[164:165]\n\t"
                "v_pk_mul_f32 v[42:43], v[42:43], v[172:173]\n\t"
                "v_pk_mul_f32 v[36:37], v[36:37], v[162:163]\n\t"
                "v_pk_mul_f32 v[44:45], v[44:45], v[170:171]\n\t"
                "v_pk_mul_f32 v[38:39], v[38:39], v[166:167]\n\t"
                "v_pk_mul_f32 v[46:47], v[46:47], v[174:175]\n\t"
                "v_pk_mul_f32 v[48:49], v[48:49], v[160:161]\n\t"
                "v_pk_mul_f32 v[56:57], v[56:57], v[168:169]\n\t"
                "v_pk_mul_f32 v[50:51], v[50:51], v[164:165]\n\t"
                "v_pk_mul_f32 v[58:59], v[58:59], v[172:173]\n\t"
                "v_pk_mul_f32 v[52:53], v[52:53], v[162:163]\n\t"
                "v_pk_mul_f32 v[60:61], v[60:61], v[170:171]\n\t"
                "v_pk_mul_f32 v[54:55], v[54:55], v[166:167]\n\t"
                "v_pk_mul_f32 v[62:63], v[62:63], v[174:175]\n\t"
                "v_mov_b32_e32 v11, v10\n\t"
                "v_mov_b32_e32 v13, v12\n\t"
                "v_pk_mul_f32 v[32:33], v[32:33], v[10:11]\n\t"
                "v_pk_mul_f32 v[40:41], v[40:41], v[10:11]\n\t"
                "v_pk_mul_f32 v[34:35], v[34:35], v[10:11]\n\t"
                "v_pk_mul_f32 v[42:43], v[42:43], v[10:11]\n\t"
                "v_pk_mul_f32 v[36:37], v[36:37], v[10:11]\n\t"
                "v_pk_mul_f32 v[44:45], v[44:45], v[10:11]\n\t"
                "v_pk_mul_f32 v[38:39], v[38:39], v[10:11]\n\t"
                "v_pk_mul_f32 v[46:47], v[46:47], v[10:11]\n\t"
                "v_pk_mul_f32 v[48:49], v[48:49], v[12:13]\n\t"
                "v_pk_mul_f32 v[56:57], v[56:57], v[12:13]\n\t"
                "v_pk_mul_f32 v[50:51], v[50:51], v[12:13]\n\t"
                "v_pk_mul_f32 v[58:59], v[58:59], v[12:13]\n\t"
                "v_pk_mul_f32 v[52:53], v[52:53], v[12:13]\n\t"
                "v_pk_mul_f32 v[60:61], v[60:61], v[12:13]\n\t"
                "v_pk_mul_f32 v[54:55], v[54:55], v[12:13]\n\t"
                "v_pk_mul_f32 v[62:63], v[62:63], v[12:13]\n\t"
                "v_min_f32_e32 v32, %[cap], v32\n\t"
                "v_med3_f32 v40, v40, v184, v179\n\t"
                "v_min_f32_e32 v33, %[cap], v33\n\t"
                "v_med3_f32 v41, v41, v184, v179\n\t"
                "v_min_f32_e32 v34, %[cap], v34\n\t"
                "v_med3_f32 v42, v42, v184, v179\n\t"
                "v_min_f32_e32 v35, %[cap], v35\n\t"
                "v_med3_f32 v43, v43, v184, v179\n\t"
                "v_min_f32_e32 v36, %[cap], v36\n\t"
                "v_med3_f32 v44, v44, v184, v179\n\t"
                "v_min_f32_e32 v37, %[cap], v37\n\t"
                "v_med3_f32 v45, v45, v184, v179\n\t"
                "v_min_f32_e32 v38, %[cap], v38\n\t"
                "v_med3_f32 v46, v46, v184, v179\n\t"
                "v_min_f32_e32 v39, %[cap], v39\n\t"
                "v_med3_f32 v47, v47, v184, v179\n\t"
                "v_min_f32_e32 v48, %[cap], v48\n\t"
                "v_med3_f32 v56, v56, v184, v179\n\t"
                "v_min_f32_e32 v49, %[cap], v49\n\t"
                "v_med3_f32 v57, v57, v184, v179\n\t"
                "v_min_f32_e32 v50, %[cap], v50\n\t"
                "v_med3_f32 v58, v58, v184, v179\n\t"
                "v_min_f32_e32 v51, %[cap], v51\n\t"
                "v_med3_f32 v59, v59, v184, v179\n\t"
                "v_min_f32_e32 v52, %[cap], v52\n\t"
                "v_med3_f32 v60, v60, v184, v179\n\t"
                "v_min_f32_e32 v53, %[cap], v53\n\t"
                "v_med3_f32 v61, v61, v184, v179\n\t"
                "v_min_f32_e32 v54, %[cap], v54\n\t"
                "v_med3_f32 v62, v62, v184, v179\n\t"
                "v_min_f32_e32 v55, %[cap], v55\n\t"
                "v_med3_f32 v63, v63, v184, v179\n\t"
                "v_pk_mul_f32 v[40:41], v[32:33], v[40:41]\n\t"
                "v_pk_mul_f32 v[42:43], v[34:35], v[42:43]\n\t"
                "v_pk_mul_f32 v[44:45], v[36:37], v[44:45]\n\t"
                "v_pk_mul_f32 v[46:47], v[38:39], v[46:47]\n\t"
                "v_pk_mul_f32 v[56:57], v[48:49], v[56:57]\n\t"
                "v_pk_mul_f32 v[58:59], v[50:51], v[58:59]\n\t"
                "v_pk_mul_f32 v[60:61], v[52:53], v[60:61]\n\t"
                "v_pk_mul_f32 v[62:63], v[54:55], v[62:63]\n\t"
                "v_pk_mul_f32 v[32:33], v[176:177], v[32:33]\n\t"
                "v_pk_mul_f32 v[34:35], v[176:177], v[34:35]\n\t"
                "v_pk_mul_f32 v[36:37], v[176:177], v[36:37]\n\t"
                "v_pk_mul_f32 v[38:39], v[176:177], v[38:39]\n\t"
                "v_pk_mul_f32 v[48:49], v[176:177], v[48:49]\n\t"
                "v_pk_mul_f32 v[50:51], v[176:177], v[50:51]\n\t"
                "v_pk_mul_f32 v[52:53], v[176:177], v[52:53]\n\t"
                "v_pk_mul_f32 v[54:55], v[176:177], v[54:55]\n\t"
                "v_exp_f32_e32 v32, v32\n\t"
                "v_exp_f32_e32 v33, v33\n\t"
                "v_exp_f32_e32 v34, v34\n\t"
                "v_exp_f32_e32 v35, v35\n\t"
                "v_exp_f32_e32 v36, v36\n\t"
                "v_exp_f32_e32 v37, v37\n\t"
                "v_exp_f32_e32 v38, v38\n\t"
                "v_exp_f32_e32 v39, v39\n\t"
                "v_exp_f32_e32 v48, v48\n\t"
                "v_exp_f32_e32 v49, v49\n\t"
                "v_exp_f32_e32 v50, v50\n\t"
                "v_exp_f32_e32 v51, v51\n\t"
                "v_exp_f32_e32 v52, v52\n\t"
                "v_exp_f32_e32 v53, v53\n\t"
                "v_exp_f32_e32 v54, v54\n\t"
                "v_exp_f32_e32 v55, v55\n\t"
                "v_pk_add_f32 v[32:33], v[14:15], v[32:33]\n\t"
                "v_pk_add_f32 v[34:35], v[14:15], v[34:35]\n\t"
                "v_pk_add_f32 v[36:37], v[14:15], v[36:37]\n\t"
                "v_pk_add_f32 v[38:39], v[14:15], v[38:39]\n\t"
                "v_pk_add_f32 v[48:49], v[14:15], v[48:49]\n\t"
                "v_pk_add_f32 v[50:51], v[14:15], v[50:51]\n\t"
                "v_pk_add_f32 v[52:53], v[14:15], v[52:53]\n\t"
                "v_pk_add_f32 v[54:55], v[14:15], v[54:55]\n\t"
                "v_rcp_f32_e32 v32, v32\n\t"
                "v_rcp_f32_e32 v33, v33\n\t"
                "v_rcp_f32_e32 v34, v34\n\t"
                "v_rcp_f32_e32 v35, v35\n\t"
                "v_rcp_f32_e32 v36, v36\n\t"
                "v_rcp_f32_e32 v37, v37\n\t"
                "v_rcp_f32_e32 v38, v38\n\t"
                "v_rcp_f32_e32 v39, v39\n\t"
                "v_rcp_f32_e32 v48, v48\n\t"
                "v_rcp_f32_e32 v49, v49\n\t"
                "v_rcp_f32_e32 v50, v50\n\t"
                "v_rcp_f32_e32 v51, v51\n\t"
                "v_rcp_f32_e32 v52, v52\n\t"
                "v_rcp_f32_e32 v53, v53\n\t"
                "v_rcp_f32_e32 v54, v54\n\t"
                "v_rcp_f32_e32 v55, v55\n\t"
                "v_pk_mul_f32 v[32:33], v[40:41], v[32:33]\n\t"
                "v_pk_mul_f32 v[34:35], v[42:43], v[34:35]\n\t"
                "v_pk_mul_f32 v[36:37], v[44:45], v[36:37]\n\t"
                "v_pk_mul_f32 v[38:39], v[46:47], v[38:39]\n\t"
                "v_pk_mul_f32 v[48:49], v[56:57], v[48:49]\n\t"
                "v_pk_mul_f32 v[50:51], v[58:59], v[50:51]\n\t"
                "v_pk_mul_f32 v[52:53], v[60:61], v[52:53]\n\t"
                "v_pk_mul_f32 v[54:55], v[62:63], v[54:55]\n\t"
                "v_pk_mul_f32 v[64:65], v[64:65], v[160:161]\n\t"
                "v_pk_mul_f32 v[72:73], v[72:73], v[168:169]\n\t"
                "v_pk_mul_f32 v[66:67], v[66:67], v[164:165]\n\t"
                "v_pk_mul_f32 v[74:75], v[74:75], v[172:173]\n\t"
                "v_pk_mul_f32 v[68:69], v[68:69], v[162:163]\n\t"
                "v_pk_mul_f32 v[76:77], v[76:77], v[170:171]\n\t"
                "v_pk_mul_f32 v[70:71], v[70:71], v[166:167]\n\t"
                "v_pk_mul_f32 v[78:79], v[78:79], v[174:175]\n\t"
                "v_pk_mul_f32 v[80:81], v[80:81], v[160:161]\n\t"
                "v_pk_mul_f32 v[88:89], v[88:89], v[168:169]\n\t"
                "v_pk_mul_f32 v[82:83], v[82:83], v[164:165]\n\t"
                "v_pk_mul_f32 v[90:91], v[90:91], v[172:173]\n\t"
                "v_pk_mul_f32 v[84:85], v[84:85], v[162:163]\n\t"
                "v_pk_mul_f32 v[92:93], v[92:93], v[170:171]\n\t"
                "v_pk_mul_f32 v[86:87], v[86:87], v[166:167]\n\t"
                "v_pk_mul_f32 v[94:95], v[94:95], v[174:175]\n\t"
                "s_waitcnt lgkmcnt(0)\n\t"
                "v_mov_b32_e32 v25, v24\n\t"
                "v_mov_b32_e32 v27, v26\n\t"
                "v_pk_mul_f32 v[64:65], v[64:65], v[24:25]\n\t"
                "v_pk_mul_f32 v[72:73], v[72:73], v[24:25]\n\t"
                "v_pk_mul_f32 v[66:67], v[66:67], v[24:25]\n\t"
                "v_pk_mul_f32 v[74:75], v[74:75], v[24:25]\n\t"
                "v_pk_mul_f32 v[68:69], v[68:69], v[24:25]\n\t"
                "v_pk_mul_f32 v[76:77], v[76:77], v[24:25]\n\t"
                "v_pk_mul_f32 v[70:71], v[70:71], v[24:25]\n\t"
                "v_pk_mul_f32 v[78:79], v[78:79], v[24:25]\n\t"
                "v_pk_mul_f32 v[80:81], v[80:81], v[26:27]\n\t"
                "v_pk_mul_f32 v[88:89], v[88:89], v[26:27]\n\t"
                "v_pk_mul_f32 v[82:83], v[82:83], v[26:27]\n\t"
                "v_pk_mul_f32 v[90:91], v[90:91], v[26:27]\n\t"
                "v_pk_mul_f32 v[84:85], v[84:85], v[26:27]\n\t"
                "v_pk_mul_f32 v[92:93], v[92:93], v[26:27]\n\t"
                "v_pk_mul_f32 v[86:87], v[86:87], v[26:27]\n\t"
                "v_pk_mul_f32 v[94:95], v[94:95], v[26:27]\n\t"
                "v_min_f32_e32 v64, %[cap], v64\n\t"
                "v_med3_f32 v72, v72, v184, v179\n\t"
                "v_min_f32_e32 v65, %[cap], v65\n\t"
                "v_med3_f32 v73, v73, v184, v179\n\t"
                "v_min_f32_e32 v66, %[cap], v66\n\t"
                "v_med3_f32 v74, v74, v184, v179\n\t"
                "v_min_f32_e32 v67, %[cap], v67\n\t"
                "v_med3_f32 v75, v75, v184, v179\n\t"
                "v_min_f32_e32 v68, %[cap], v68\n\t"
                "v_med3_f32 v76, v76, v184, v179\n\t"
                "v_min_f32_e32 v69, %[cap], v69\n\t"
                "v_med3_f32 v77, v77, v184, v179\n\t"
                "v_min_f32_e32 v70, %[cap], v70\n\t"
                "v_med3_f32 v78, v78, v184, v179\n\t"
                "v_min_f32_e32 v71, %[cap], v71\n\t"
                "v_med3_f32 v79, v79, v184, v179\n\t"
                "v_min_f32_e32 v80, %[cap], v80\n\t"
                "v_med3_f32 v88, v88, v184, v179\n\t"
                "v_min_f32_e32 v81, %[cap], v81\n\t"
                "v_med3_f32 v89, v89, v184, v179\n\t"
                "v_min_f32_e32 v82, %[cap], v82\n\t"
                "v_med3_f32 v90, v90, v184, v179\n\t"
                "v_min_f32_e32 v83, %[cap], v83\n\t"
                "v_med3_f32 v91, v91, v184, v179\n\t"
                "v_min_f32_e32 v84, %[cap], v84\n\t"
                "v_med3_f32 v92, v92, v184, v179\n\t"
                "v_min_f32_e32 v85, %[cap], v85\n\t"
                "v_med3_f32 v93, v93, v184, v179\n\t"
                "v_min_f32_e32 v86, %[cap], v86\n\t"
                "v_med3_f32 v94, v94, v184, v179\n\t"
                "v_min_f32_e32 v87, %[cap], v87\n\t"
                "v_med3_f32 v95, v95, v184, v179\n\t"
                "v_pk_mul_f32 v[72:73], v[64:65], v[72:73]\n\t"
                "v_pk_mul_f32 v[74:75], v[66:67], v[74:75]\n\t"
                "v_pk_mul_f32 v[76:77], v[68:69], v[76:77]\n\t"
                "v_pk_mul_f32 v[78:79], v[70:71], v[78:79]\n\t"
                "v_pk_mul_f32 v[88:89], v[80:81], v[88:89]\n\t"
                "v_pk_mul_f32 v[90:91], v[82:83], v[90:91]\n\t"
                "v_pk_mul_f32 v[92:93], v[84:85], v[92:93]\n\t"
                "v_pk_mul_f32 v[94:95], v[86:87], v[94:95]\n\t"
                "v_pk_mul_f32 v[64:65], v[176:177], v[64:65]\n\t"
                "v_pk_mul_f32 v[66:67], v[176:177], v[66:67]\n\t"
                "v_pk_mul_f32 v[68:69], v[176:177], v[68:69]\n\t"
                "v_pk_mul_f32 v[70:71], v[176:177], v[70:71]\n\t"
                "v_pk_mul_f32 v[80:81], v[176:177], v[80:81]\n\t"
                "v_pk_mul_f32 v[82:83], v[176:177], v[82:83]\n\t"
                "v_pk_mul_f32 v[84:85], v[176:177], v[84:85]\n\t"
                "v_pk_mul_f32 v[86:87], v[176:177], v[86:87]\n\t"
                "v_exp_f32_e32 v64, v64\n\t"
                "v_exp_f32_e32 v65, v65\n\t"
                "v_exp_f32_e32 v66, v66\n\t"
                "v_exp_f32_e32 v67, v67\n\t"
                "v_exp_f32_e32 v68, v68\n\t"
                "v_exp_f32_e32 v69, v69\n\t"
                "v_exp_f32_e32 v70, v70\n\t"
                "v_exp_f32_e32 v71, v71\n\t"
                "v_exp_f32_e32 v80, v80\n\t"
                "v_exp_f32_e32 v81, v81\n\t"
                "v_exp_f32_e32 v82, v82\n\t"
                "v_exp_f32_e32 v83, v83\n\t"
                "v_exp_f32_e32 v84, v84\n\t"
                "v_exp_f32_e32 v85, v85\n\t"
                "v_exp_f32_e32 v86, v86\n\t"
                "v_exp_f32_e32 v87, v87\n\t"
                "v_pk_add_f32 v[64:65], v[14:15], v[64:65]\n\t"
                "v_pk_add_f32 v[66:67], v[14:15], v[66:67]\n\t"
                "v_pk_add_f32 v[68:69], v[14:15], v[68:69]\n\t"
                "v_pk_add_f32 v[70:71], v[14:15], v[70:71]\n\t"
                "v_pk_add_f32 v[80:81], v[14:15], v[80:81]\n\t"
                "v_pk_add_f32 v[82:83], v[14:15], v[82:83]\n\t"
                "v_pk_add_f32 v[84:85], v[14:15], v[84:85]\n\t"
                "v_pk_add_f32 v[86:87], v[14:15], v[86:87]\n\t"
                "v_rcp_f32_e32 v64, v64\n\t"
                "v_rcp_f32_e32 v65, v65\n\t"
                "v_rcp_f32_e32 v66, v66\n\t"
                "v_rcp_f32_e32 v67, v67\n\t"
                "v_rcp_f32_e32 v68, v68\n\t"
                "v_rcp_f32_e32 v69, v69\n\t"
                "v_rcp_f32_e32 v70, v70\n\t"
                "v_rcp_f32_e32 v71, v71\n\t"
                "v_rcp_f32_e32 v80, v80\n\t"
                "v_rcp_f32_e32 v81, v81\n\t"
                "v_rcp_f32_e32 v82, v82\n\t"
                "v_rcp_f32_e32 v83, v83\n\t"
                "v_rcp_f32_e32 v84, v84\n\t"
                "v_rcp_f32_e32 v85, v85\n\t"
                "v_rcp_f32_e32 v86, v86\n\t"
                "v_rcp_f32_e32 v87, v87\n\t"
                "v_pk_mul_f32 v[64:65], v[72:73], v[64:65]\n\t"
                "v_pk_mul_f32 v[66:67], v[74:75], v[66:67]\n\t"
                "v_pk_mul_f32 v[68:69], v[76:77], v[68:69]\n\t"
                "v_pk_mul_f32 v[70:71], v[78:79], v[70:71]\n\t"
                "v_pk_mul_f32 v[80:81], v[88:89], v[80:81]\n\t"
                "v_pk_mul_f32 v[82:83], v[90:91], v[82:83]\n\t"
                "v_pk_mul_f32 v[84:85], v[92:93], v[84:85]\n\t"
                "v_pk_mul_f32 v[86:87], v[94:95], v[86:87]\n\t"
                "v_pk_mul_f32 v[96:97], v[96:97], v[160:161]\n\t"
                "v_pk_mul_f32 v[104:105], v[104:105], v[168:169]\n\t"
                "v_pk_mul_f32 v[98:99], v[98:99], v[164:165]\n\t"
                "v_pk_mul_f32 v[106:107], v[106:107], v[172:173]\n\t"
                "v_pk_mul_f32 v[100:101], v[100:101], v[162:163]\n\t"
                "v_pk_mul_f32 v[108:109], v[108:109], v[170:171]\n\t"
                "v_pk_mul_f32 v[102:103], v[102:103], v[166:167]\n\t"
                "v_pk_mul_f32 v[110:111], v[110:111], v[174:175]\n\t"
                "v_pk_mul_f32 v[112:113], v[112:113], v[160:161]\n\t"
                "v_pk_mul_f32 v[120:121], v[120:121], v[168:169]\n\t"
                "v_pk_mul_f32 v[114:115], v[114:115], v[164:165]\n\t"
                "v_pk_mul_f32 v[122:123], v[122:123], v[172:173]\n\t"
                "v_pk_mul_f32 v[116:117], v[116:117], v[162:163]\n\t"
                "v_pk_mul_f32 v[124:125], v[124:125], v[170:171]\n\t"
                "v_pk_mul_f32 v[118:119], v[118:119], v[166:167]\n\t"
                "v_pk_mul_f32 v[126:127], v[126:127], v[174:175]\n\t"
                "v_mov_b32_e32 v29, v28\n\t"
                "v_mov_b32_e32 v31, v30\n\t"
                "v_pk_mul_f32 v[96:97], v[96:97], v[28:29]\n\t"
                "v_pk_mul_f32 v[104:105], v[104:105], v[28:29]\n\t"
                "v_pk_mul_f32 v[98:99], v[98:99], v[28:29]\n\t"
                "v_pk_mul_f32 v[106:107], v[106:107], v[28:29]\n\t"
                "v_pk_mul_f32 v[100:101], v[100:101], v[28:29]\n\t"
                "v_pk_mul_f32 v[108:109], v[108:109], v[28:29]\n\t"
                "v_pk_mul_f32 v[102:103], v[102:103], v[28:29]\n\t"
                "v_pk_mul_f32 v[110:111], v[110:111], v[28:29]\n\t"
                "v_pk_mul_f32 v[112:113], v[112:113], v[30:31]\n\t"
                "v_pk_mul_f32 v[120:121], v[120:121], v[30:31]\n\t"
                "v_pk_mul_f32 v[114:115], v[114:115], v[30:31]\n\t"
                "v_pk_mul_f32 v[122:123], v[122:123], v[30:31]\n\t"
                "v_pk_mul_f32 v[116:117], v[116:117], v[30:31]\n\t"
                "v_pk_mul_f32 v[124:125], v[124:125], v[30:31]\n\t"
                "v_pk_mul_f32 v[118:119], v[118:119], v[30:31]\n\t"
                "v_pk_mul_f32 v[126:127], v[126:127], v[30:31]\n\t"
                "v_min_f32_e32 v96, %[cap], v96\n\t"
                "v_med3_f32 v104, v104, v184, v179\n\t"
                "v_min_f32_e32 v97, %[cap], v97\n\t"
                "v_med3_f32 v105, v105, v184, v179\n\t"
                "v_min_f32_e32 v98, %[cap], v98\n\t"
                "v_med3_f32 v106, v106, v184, v179\n\t"
                "v_min_f32_e32 v99, %[cap], v99\n\t"
                "v_med3_f32 v107, v107, v184, v179\n\t"
                "v_min_f32_e32 v100, %[cap], v100\n\t"
                "v_med3_f32 v108, v108, v184, v179\n\t"
                "v_min_f32_e32 v101, %[cap], v101\n\t"
                "v_med3_f32 v109, v109, v184, v179\n\t"
                "v_min_f32_e32 v102, %[cap], v102\n\t"
                "v_med3_f32 v110, v110, v184, v179\n\t"
                "v_min_f32_e32 v103, %[cap], v103\n\t"
                "v_med3_f32 v111, v111, v184, v179\n\t"
                "v_min_f32_e32 v112, %[cap], v112\n\t"
                "v_med3_f32 v120, v120, v184, v179\n\t"
                "v_min_f32_e32 v113, %[cap], v113\n\t"
                "v_med3_f32 v121, v121, v184, v179\n\t"
                "v_min_f32_e32 v114, %[cap], v114\n\t"
                "v_med3_f32 v122, v122, v184, v179\n\t"
                "v_min_f32_e32 v115, %[cap], v115\n\t"
                "v_med3_f32 v123, v123, v184, v179\n\t"
                "v_min_f32_e32 v116, %[cap], v116\n\t"
                "v_med3_f32 v124, v124, v184, v179\n\t"
                "v_min_f32_e32 v117, %[cap], v117\n\t"
                "v_med3_f32 v125, v125, v184, v179\n\t"
                "v_min_f32_e32 v118, %[cap], v118\n\t"
                "v_med3_f32 v126, v126, v184, v179\n\t"
                "v_min_f32_e32 v119, %[cap], v119\n\t"
                "v_med3_f32 v127, v127, v184, v179\n\t"
                "v_pk_mul_f32 v[104:105], v[96:97], v[104:105]\n\t"
                "v_pk_mul_f32 v[106:107], v[98:99], v[106:107]\n\t"
                "v_pk_mul_f32 v[108:109], v[100:101], v[108:109]\n\t"
                "v_pk_mul_f32 v[110:111], v[102:103], v[110:111]\n\t"
                "v_pk_mul_f32 v[120:121], v[112:113], v[120:121]\n\t"
                "v_pk_mul_f32 v[122:123], v[114:115], v[122:123]\n\t"
                "v_pk_mul_f32 v[124:125], v[116:117], v[124:125]\n\t"
                "v_pk_mul_f32 v[126:127], v[118:119], v[126:127]\n\t"
                "v_pk_mul_f32 v[96:97], v[176:177], v[96:97]\n\t"
                "v_pk_mul_f32 v[98:99], v[176:177], v[98:99]\n\t"
                "v_pk_mul_f32 v[100:101], v[176:177], v[100:101]\n\t"
                "v_pk_mul_f32 v[102:103], v[176:177], v[102:103]\n\t"
                "v_pk_mul_f32 v[112:113], v[176:177], v[112:113]\n\t"
                "v_pk_mul_f32 v[114:115], v[176:177], v[114:115]\n\t"
                "v_pk_mul_f32 v[116:117], v[176:177], v[116:117]\n\t"
                "v_pk_mul_f32 v[118:119], v[176:177], v[118:119]\n\t"
                "v_exp_f32_e32 v96, v96\n\t"
                "v_exp_f32_e32 v97, v97\n\t"
                "v_exp_f32_e32 v98, v98\n\t"
                "v_exp_f32_e32 v99, v99\n\t"
                "v_exp_f32_e32 v100, v100\n\t"
                "v_exp_f32_e32 v101, v101\n\t"
                "v_exp_f32_e32 v102, v102\n\t"
                "v_exp_f32_e32 v103, v103\n\t"
                "v_exp_f32_e32 v112, v112\n\t"
                "v_exp_f32_e32 v113, v113\n\t"
                "v_exp_f32_e32 v114, v114\n\t"
                "v_exp_f32_e32 v115, v115\n\t"
                "v_exp_f32_e32 v116, v116\n\t"
                "v_exp_f32_e32 v117, v117\n\t"
                "v_exp_f32_e32 v118, v118\n\t"
                "v_exp_f32_e32 v119, v119\n\t"
                "v_pk_add_f32 v[96:97], v[14:15], v[96:97]\n\t"
                "v_pk_add_f32 v[98:99], v[14:15], v[98:99]\n\t"
                "v_pk_add_f32 v[100:101], v[14:15], v[100:101]\n\t"
                "v_pk_add_f32 v[102:103], v[14:15], v[102:103]\n\t"
                "v_pk_add_f32 v[112:113], v[14:15], v[112:113]\n\t"
                "v_pk_add_f32 v[114:115], v[14:15], v[114:115]\n\t"
                "v_pk_add_f32 v[116:117], v[14:15], v[116:117]\n\t"
                "v_pk_add_f32 v[118:119], v[14:15], v[118:119]\n\t"
                "v_rcp_f32_e32 v96, v96\n\t"
                "v_rcp_f32_e32 v97, v97\n\t"
                "v_rcp_f32_e32 v98, v98\n\t"
                "v_rcp_f32_e32 v99, v99\n\t"
                "v_rcp_f32_e32 v100, v100\n\t"
                "v_rcp_f32_e32 v101, v101\n\t"
                "v_rcp_f32_e32 v102, v102\n\t"
                "v_rcp_f32_e32 v103, v103\n\t"
                "v_rcp_f32_e32 v112, v112\n\t"
                "v_rcp_f32_e32 v113, v113\n\t"
                "v_rcp_f32_e32 v114, v114\n\t"
                "v_rcp_f32_e32 v115, v115\n\t"
                "v_rcp_f32_e32 v116, v116\n\t"
                "v_rcp_f32_e32 v117, v117\n\t"
                "v_rcp_f32_e32 v118, v118\n\t"
                "v_rcp_f32_e32 v119, v119\n\t"
                "v_pk_mul_f32 v[96:97], v[104:105], v[96:97]\n\t"
                "v_pk_mul_f32 v[98:99], v[106:107], v[98:99]\n\t"
                "v_pk_mul_f32 v[100:101], v[108:109], v[100:101]\n\t"
                "v_pk_mul_f32 v[102:103], v[110:111], v[102:103]\n\t"
                "v_pk_mul_f32 v[112:113], v[120:121], v[112:113]\n\t"
                "v_pk_mul_f32 v[114:115], v[122:123], v[114:115]\n\t"
                "v_pk_mul_f32 v[116:117], v[124:125], v[116:117]\n\t"
                "v_pk_mul_f32 v[118:119], v[126:127], v[118:119]\n\t"
                "v_mov_b32_e32 v8, v182\n\t"
                "v_mov_b32_e32 v10, v183\n\t"
                "v_pk_mul_f32 v[128:129], v[128:129], v[160:161]\n\t"
                "v_pk_mul_f32 v[136:137], v[136:137], v[168:169]\n\t"
                "v_pk_mul_f32 v[130:131], v[130:131], v[164:165]\n\t"
                "v_pk_mul_f32 v[138:139], v[138:139], v[172:173]\n\t"
                "v_pk_mul_f32 v[132:133], v[132:133], v[162:163]\n\t"
                "v_pk_mul_f32 v[140:141], v[140:141], v[170:171]\n\t"
                "v_pk_mul_f32 v[134:135], v[134:135], v[166:167]\n\t"
                "v_pk_mul_f32 v[142:143], v[142:143], v[174:175]\n\t"
                "v_pk_mul_f32 v[144:145], v[144:145], v[160:161]\n\t"
                "v_pk_mul_f32 v[152:153], v[152:153], v[168:169]\n\t"
                "v_pk_mul_f32 v[146:147], v[146:147], v[164:165]\n\t"
                "v_pk_mul_f32 v[154:155], v[154:155], v[172:173]\n\t"
                "v_pk_mul_f32 v[148:149], v[148:149], v[162:163]\n\t"
                "v_pk_mul_f32 v[156:157], v[156:157], v[170:171]\n\t"
                "v_pk_mul_f32 v[150:151], v[150:151], v[166:167]\n\t"
                "v_pk_mul_f32 v[158:159], v[158:159], v[174:175]\n\t"
                "v_mov_b32_e32 v9, v8\n\t"
                "v_mov_b32_e32 v11, v10\n\t"
                "v_pk_mul_f32 v[128:129], v[128:129], v[8:9]\n\t"
                "v_pk_mul_f32 v[136:137], v[136:137], v[8:9]\n\t"
                "v_pk_mul_f32 v[130:131], v[130:131], v[8:9]\n\t"
                "v_pk_mul_f32 v[138:139], v[138:139], v[8:9]\n\t"
                "v_pk_mul_f32 v[132:133], v[132:133], v[8:9]\n\t"
                "v_pk_mul_f32 v[140:141], v[140:141], v[8:9]\n\t"
                "v_pk_mul_f32 v[134:135], v[134:135], v[8:9]\n\t"
                "v_pk_mul_f32 v[142:143], v[142:143], v[8:9]\n\t"
                "v_pk_mul_f32 v[144:145], v[144:145], v[10:11]\n\t"
                "v_pk_mul_f32 v[152:153], v[152:153], v[10:11]\n\t"
                "v_pk_mul_f32 v[146:147], v[146:147], v[10:11]\n\t"
                "v_pk_mul_f32 v[154:155], v[154:155], v[10:11]\n\t"
                "v_pk_mul_f32 v[148:149], v[148:149], v[10:11]\n\t"
                "v_pk_mul_f32 v[156:157], v[156:157], v[10:11]\n\t"
                "v_pk_mul_f32 v[150:151], v[150:151], v[10:11]\n\t"
                "v_pk_mul_f32 v[158:159], v[158:159], v[10:11]\n\t"
                "v_min_f32_e32 v128, %[cap], v128\n\t"
                "v_med3_f32 v136, v136, v184, v179\n\t"
                "v_min_f32_e32 v129, %[cap], v129\n\t"
                "v_med3_f32 v137, v137, v184, v179\n\t"
                "v_min_f32_e32 v130, %[cap], v130\n\t"
                "v_med3_f32 v138, v138, v184, v179\n\t"
                "v_min_f32_e32 v131, %[cap], v131\n\t"
                "v_med3_f32 v139, v139, v184, v179\n\t"
                "v_min_f32_e32 v132, %[cap], v132\n\t"
                "v_med3_f32 v140, v140, v184, v179\n\t"
                "v_min_f32_e32 v133, %[cap], v133\n\t"
                "v_med3_f32 v141, v141, v184, v179\n\t"
                "v_min_f32_e32 v134, %[cap], v134\n\t"
                "v_med3_f32 v142, v142, v184, v179\n\t"
                "v_min_f32_e32 v135, %[cap], v135\n\t"
                "v_med3_f32 v143, v143, v184, v179\n\t"
                "v_min_f32_e32 v144, %[cap], v144\n\t"
                "v_med3_f32 v152, v152, v184, v179\n\t"
                "v_min_f32_e32 v145, %[cap], v145\n\t"
                "v_med3_f32 v153, v153, v184, v179\n\t"
                "v_min_f32_e32 v146, %[cap], v146\n\t"
                "v_med3_f32 v154, v154, v184, v179\n\t"
                "v_min_f32_e32 v147, %[cap], v147\n\t"
                "v_med3_f32 v155, v155, v184, v179\n\t"
                "v_min_f32_e32 v148, %[cap], v148\n\t"
                "v_med3_f32 v156, v156, v184, v179\n\t"
                "v_min_f32_e32 v149, %[cap], v149\n\t"
                "v_med3_f32 v157, v157, v184, v179\n\t"
                "v_min_f32_e32 v150, %[cap], v150\n\t"
                "v_med3_f32 v158, v158, v184, v179\n\t"
                "v_min_f32_e32 v151, %[cap], v151\n\t"
                "v_med3_f32 v159, v159, v184, v179\n\t"
                "v_pk_mul_f32 v[136:137], v[128:129], v[136:137]\n\t"
                "v_pk_mul_f32 v[138:139], v[130:131], v[138:139]\n\t"
                "v_pk_mul_f32 v[140:141], v[132:133], v[140:141]\n\t"
                "v_pk_mul_f32 v[142:143], v[134:135], v[142:143]\n\t"
                "v_pk_mul_f32 v[152:153], v[144:145], v[152:153]\n\t"
                "v_pk_mul_f32 v[154:155], v[146:147], v[154:155]\n\t"
                "v_pk_mul_f32 v[156:157], v[148:149], v[156:157]\n\t"
                "v_pk_mul_f32 v[158:159], v[150:151], v[158:159]\n\t"
                "v_pk_mul_f32 v[128:129], v[176:177], v[128:129]\n\t"
                "v_pk_mul_f32 v[130:131], v[176:177], v[130:131]\n\t"
                "v_pk_mul_f32 v[132:133], v[176:177], v[132:133]\n\t"
                "v_pk_mul_f32 v[134:135], v[176:177], v[134:135]\n\t"
                "v_pk_mul_f32 v[144:145], v[176:177], v[144:145]\n\t"
                "v_pk_mul_f32 v[146:147], v[176:177], v[146:147]\n\t"
                "v_pk_mul_f32 v[148:149], v[176:177], v[148:149]\n\t"
                "v_pk_mul_f32 v[150:151], v[176:177], v[150:151]\n\t"
                "v_exp_f32_e32 v128, v128\n\t"
                "v_exp_f32_e32 v129, v129\n\t"
                "v_exp_f32_e32 v130, v130\n\t"
                "v_exp_f32_e32 v131, v131\n\t"
                "v_exp_f32_e32 v132, v132\n\t"
                "v_exp_f32_e32 v133, v133\n\t"
                "v_exp_f32_e32 v134, v134\n\t"
                "v_exp_f32_e32 v135, v135\n\t"
                "v_exp_f32_e32 v144, v144\n\t"
                "v_exp_f32_e32 v145, v145\n\t"
                "v_exp_f32_e32 v146, v146\n\t"
                "v_exp_f32_e32 v147, v147\n\t"
                "v_exp_f32_e32 v148, v148\n\t"
                "v_exp_f32_e32 v149, v149\n\t"
                "v_exp_f32_e32 v150, v150\n\t"
                "v_exp_f32_e32 v151, v151\n\t"
                "v_pk_add_f32 v[128:129], v[14:15], v[128:129]\n\t"
                "v_pk_add_f32 v[130:131], v[14:15], v[130:131]\n\t"
                "v_pk_add_f32 v[132:133], v[14:15], v[132:133]\n\t"
                "v_pk_add_f32 v[134:135], v[14:15], v[134:135]\n\t"
                "v_pk_add_f32 v[144:145], v[14:15], v[144:145]\n\t"
                "v_pk_add_f32 v[146:147], v[14:15], v[146:147]\n\t"
                "v_pk_add_f32 v[148:149], v[14:15], v[148:149]\n\t"
                "v_pk_add_f32 v[150:151], v[14:15], v[150:151]\n\t"
                "v_rcp_f32_e32 v128, v128\n\t"
                "v_rcp_f32_e32 v129, v129\n\t"
                "v_rcp_f32_e32 v130, v130\n\t"
                "v_rcp_f32_e32 v131, v131\n\t"
                "v_rcp_f32_e32 v132, v132\n\t"
                "v_rcp_f32_e32 v133, v133\n\t"
                "v_rcp_f32_e32 v134, v134\n\t"
                "v_rcp_f32_e32 v135, v135\n\t"
                "v_rcp_f32_e32 v144, v144\n\t"
                "v_rcp_f32_e32 v145, v145\n\t"
                "v_rcp_f32_e32 v146, v146\n\t"
                "v_rcp_f32_e32 v147, v147\n\t"
                "v_rcp_f32_e32 v148, v148\n\t"
                "v_rcp_f32_e32 v149, v149\n\t"
                "v_rcp_f32_e32 v150, v150\n\t"
                "v_rcp_f32_e32 v151, v151\n\t"
                "v_pk_mul_f32 v[128:129], v[136:137], v[128:129]\n\t"
                "v_pk_mul_f32 v[130:131], v[138:139], v[130:131]\n\t"
                "v_pk_mul_f32 v[132:133], v[140:141], v[132:133]\n\t"
                "v_pk_mul_f32 v[134:135], v[142:143], v[134:135]\n\t"
                "v_pk_mul_f32 v[144:145], v[152:153], v[144:145]\n\t"
                "v_pk_mul_f32 v[146:147], v[154:155], v[146:147]\n\t"
                "v_pk_mul_f32 v[148:149], v[156:157], v[148:149]\n\t"
                "v_pk_mul_f32 v[150:151], v[158:159], v[150:151]\n\t"
                : "={v[0:7]}"(gate0), "={v[16:23]}"(gate1), "={v[32:39]}"(gate2), "={v[48:55]}"(gate3), "={v[64:71]}"(gate4), "={v[80:87]}"(gate5), "={v[96:103]}"(gate6), "={v[112:119]}"(gate7), "={v[128:135]}"(gate8), "={v[144:151]}"(gate9)
                : [addr] "s"(addr), [base] "s"(base), [ctrl] "s"(ctrl), [wave] "s"(w),
                  [d0] "s"(d0), [d1] "s"(d1), [bres] "s"(p.b_resource),
                  [iq] "s"(iq), [wq] "s"(wq), [cap] "s"(cap), [last] "s"(last)
                : "memory","scc","vcc","m0","s40", "s41", "s42", "s43", "s44", "s45", "s46", "s47", "s48", "s49", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v56", "v57", "v58", "v59", "v60", "v61", "v62", "v63", "v72", "v73", "v74", "v75", "v76", "v77", "v78", "v79", "v88", "v89", "v90", "v91", "v92", "v93", "v94", "v95", "v104", "v105", "v106", "v107", "v108", "v109", "v110", "v111", "v120", "v121", "v122", "v123", "v124", "v125", "v126", "v127", "v136", "v137", "v138", "v139", "v140", "v141", "v142", "v143", "v152", "v153", "v154", "v155", "v156", "v157", "v158", "v159", "v160", "v161", "v162", "v163", "v164", "v165", "v166", "v167", "v168", "v169", "v170", "v171", "v172", "v173", "v174", "v175", "v176", "v177", "v178", "v179", "v180", "v181", "v182", "v183", "v184");
        c[0][0] = {gate0[0], gate0[1], gate0[2], gate0[3]};
        c[0][1] = {gate0[4], gate0[5], gate0[6], gate0[7]};
        c[0][2] = {gate1[0], gate1[1], gate1[2], gate1[3]};
        c[0][3] = {gate1[4], gate1[5], gate1[6], gate1[7]};
        c[0][4] = {gate2[0], gate2[1], gate2[2], gate2[3]};
        c[0][5] = {gate2[4], gate2[5], gate2[6], gate2[7]};
        c[0][6] = {gate3[0], gate3[1], gate3[2], gate3[3]};
        c[0][7] = {gate3[4], gate3[5], gate3[6], gate3[7]};
        c[0][8] = {gate4[0], gate4[1], gate4[2], gate4[3]};
        c[0][9] = {gate4[4], gate4[5], gate4[6], gate4[7]};
        c[0][10] = {gate5[0], gate5[1], gate5[2], gate5[3]};
        c[0][11] = {gate5[4], gate5[5], gate5[6], gate5[7]};
        c[0][12] = {gate6[0], gate6[1], gate6[2], gate6[3]};
        c[0][13] = {gate6[4], gate6[5], gate6[6], gate6[7]};
        c[0][14] = {gate7[0], gate7[1], gate7[2], gate7[3]};
        c[0][15] = {gate7[4], gate7[5], gate7[6], gate7[7]};
        c[0][16] = {gate8[0], gate8[1], gate8[2], gate8[3]};
        c[0][17] = {gate8[4], gate8[5], gate8[6], gate8[7]};
        c[0][18] = {gate9[0], gate9[1], gate9[2], gate9[3]};
        c[0][19] = {gate9[4], gate9[5], gate9[6], gate9[7]};
    }
#endif
}
#endif

// Cached BF8, waves 4..7. Each K64 consumes one B bank and fills the
// other from four 1 KiB segments. The first even step reads the zero
// quartet, later steps accumulate into C. The final odd step skips all
// refills. Keep the G256 scale transitions and barriers in the callers.
#define DG_W8_CACHE_SYNC \
    "s_barrier\n\t" \
    "s_setprio 1\n\t"
#define DG_W8_CACHE_NEXT_B(K_STEP) \
    "s_add_u32 s45, s45, " #K_STEP "\n\t"

// M144 uses the B descriptor lane stride. Wave 4 also loads
// the last M32 stripe of A into the next 10 KiB LDS bank.
// Four private B requests follow the shared A stripe on wave 4.
#define DG_W8_M144_CACHE_SYNC \
    "s_waitcnt vmcnt(4)\n\t" \
    DG_W8_CACHE_SYNC
#define DG_W8_M144_CACHE_LOAD_A(NEXT) \
    "s_cmp_ge_u32 %[wave], 5\n\t" \
    "s_cbranch_scc1 1f\n\t" \
    "s_nop 0\n\t" \
    "matrix_load_64x32_b8 s[40:43], %[" #NEXT "], moffset:0 t lds\n\t" \
    "s_add_u32 s40, s40, 64\n\t" \
    "s_addc_u32 s41, s41, 0\n\t" \
    "1:\n\t"
#define DG_W8_M144_CACHE_B144_LO \
    "buffer_load_dwordx4 v[144:147], off, %[bres], s45 offset:0\n\t" \
    "buffer_load_dwordx4 v[148:151], off, %[bres], s45 offset:1024\n\t"
#define DG_W8_M144_CACHE_B144_HI \
    "buffer_load_dwordx4 v[152:155], off, %[bres], s45 offset:2048\n\t" \
    "buffer_load_dwordx4 v[156:159], off, %[bres], s45 offset:3072\n\t"
#define DG_W8_M144_CACHE_B160_LO \
    "buffer_load_dwordx4 v[160:163], off, %[bres], s45 offset:0\n\t" \
    "buffer_load_dwordx4 v[164:167], off, %[bres], s45 offset:1024\n\t"
#define DG_W8_M144_CACHE_B160_HI \
    "buffer_load_dwordx4 v[168:171], off, %[bres], s45 offset:2048\n\t" \
    "buffer_load_dwordx4 v[172:175], off, %[bres], s45 offset:3072\n\t"
#define DG_W8_M144_CACHE_INIT \
    DG_W8_M144_CACHE_LOAD_A(d0) \
    DG_W8_M144_CACHE_B144_LO \
    DG_W8_M144_CACHE_B144_HI \
    "v_mov_b64 v[140:141], 0\n\t" \
    "v_mov_b64 v[142:143], 0\n\t"

// Issue two B loads after panel 0 and two after panel 1.
#define DG_W8_M144_CACHE_K64(FMT, SRC, B, ADVANCE, LOAD_LO, LOAD_HI, \
                             OFF0, OFF1, OFF2, OFF3, OFF4, OFF5, OFF6, OFF7, OFF8) \
    DG_W8_READ_A(v[176:179], OFF0) \
    DG_W8_READ_A(v[180:183], OFF1) \
    "s_waitcnt vmcnt(0)\n\t" \
    ADVANCE \
    "s_waitcnt lgkmcnt(1)\n\t" \
    DG_W8_ROW_FROM(0, v[176:177], v[178:179], B, FMT, "", "", SRC) \
    LOAD_LO \
    DG_W8_READ_A(v[176:179], OFF2) \
    "s_waitcnt lgkmcnt(1)\n\t" \
    DG_W8_ROW_FROM(1, v[180:181], v[182:183], B, FMT, "", "", SRC) \
    LOAD_HI \
    DG_W8_READ_A(v[180:183], OFF3) \
    "s_waitcnt lgkmcnt(1)\n\t" \
    DG_W8_ROW_FROM(2, v[176:177], v[178:179], B, FMT, "", "", SRC) \
    DG_W8_READ_A(v[176:179], OFF4) \
    "s_waitcnt lgkmcnt(1)\n\t" \
    DG_W8_ROW_FROM(3, v[180:181], v[182:183], B, FMT, "", "", SRC) \
    DG_W8_READ_A(v[180:183], OFF5) \
    "s_waitcnt lgkmcnt(1)\n\t" \
    DG_W8_ROW_FROM(4, v[176:177], v[178:179], B, FMT, "", "", SRC) \
    DG_W8_READ_A(v[176:179], OFF6) \
    "s_waitcnt lgkmcnt(1)\n\t" \
    DG_W8_ROW_FROM(5, v[180:181], v[182:183], B, FMT, "", "", SRC) \
    DG_W8_READ_A(v[180:183], OFF7) \
    "s_waitcnt lgkmcnt(1)\n\t" \
    DG_W8_ROW_FROM(6, v[176:177], v[178:179], B, FMT, "", "", SRC) \
    DG_W8_READ_A(v[176:179], OFF8) \
    "s_waitcnt lgkmcnt(1)\n\t" \
    DG_W8_ROW_FROM(7, v[180:181], v[182:183], B, FMT, "", "", SRC) \
    "s_waitcnt lgkmcnt(0)\n\t" \
    "s_setprio 0\n\t" \
    DG_W8_ROW_FROM(8, v[176:177], v[178:179], B, FMT, "", "", SRC)
#define DG_W8_M144_CACHE_EVEN(FMT, K_STEP, SRC) \
    DG_W8_M144_CACHE_K64(FMT, SRC, 144, DG_W8_M144_CACHE_LOAD_A(d1) DG_W8_CACHE_NEXT_B(K_STEP), \
                         DG_W8_M144_CACHE_B160_LO, DG_W8_M144_CACHE_B160_HI, \
                         0, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192)
#define DG_W8_M144_CACHE_ODD(FMT, K_STEP) \
    DG_W8_M144_CACHE_K64(FMT, DG_W8_ACC, 160, DG_W8_M144_CACHE_LOAD_A(d0) DG_W8_CACHE_NEXT_B(K_STEP), \
                         DG_W8_M144_CACHE_B144_LO, DG_W8_M144_CACHE_B144_HI, \
                         10240, 11264, 12288, 13312, 14336, 15360, 16384, 17408, 18432)
#define DG_W8_M144_CACHE_TAIL(FMT) \
    DG_W8_M144_CACHE_K64(FMT, DG_W8_ACC, 160, "", "", "", \
                         10240, 11264, 12288, 13312, 14336, 15360, 16384, 17408, 18432)

// M128 waves 4..7 wait for private B only after issuing both A reads.
// Issue B by K32 half. Each half uses fragments from both N32 panels.
#define DG_W8_M128_CACHE_B128_LO \
    "buffer_load_dwordx4 v[128:131], off, %[bres], s45 offset:0\n\t" \
    "buffer_load_dwordx4 v[136:139], off, %[bres], s45 offset:2048\n\t"
#define DG_W8_M128_CACHE_B128_HI \
    "buffer_load_dwordx4 v[132:135], off, %[bres], s45 offset:1024\n\t" \
    "buffer_load_dwordx4 v[140:143], off, %[bres], s45 offset:3072\n\t"
#define DG_W8_M128_CACHE_B144_LO \
    "buffer_load_dwordx4 v[144:147], off, %[bres], s45 offset:0\n\t" \
    "buffer_load_dwordx4 v[152:155], off, %[bres], s45 offset:2048\n\t"
#define DG_W8_M128_CACHE_B144_HI \
    "buffer_load_dwordx4 v[148:151], off, %[bres], s45 offset:1024\n\t" \
    "buffer_load_dwordx4 v[156:159], off, %[bres], s45 offset:3072\n\t"
#define DG_W8_M128_CACHE_INIT \
    DG_W8_M128_CACHE_B128_LO \
    DG_W8_M128_CACHE_B128_HI \
    "v_mov_b64 v[124:125], 0\n\t" \
    "v_mov_b64 v[126:127], 0\n\t"

// M128, cached weights. A partial tile can skip all MMACs for a
// missing panel after K0 has initialized C. Both LDS mask reads must
// still issue, so the next B bank and the lgkmcnt sequence stay valid.
// The Packed8 loop requires 113+ rows, so all eight panels have live rows.
#define DG_W8_M128_FIRST_6 "96"
#define DG_W8_M128_FIRST_7 "112"
#define DG_W8_M128_ACTIVE_PANEL(M, A0, A1, B, FMT, MASK0, MASK1, SRC) \
    ".if %[weight_cache]\n\t" \
    MASK0 MASK1 \
    "s_cmp_le_u32 %[live_rows], " DG_W8_M128_FIRST_##M "\n\t" \
    "s_cbranch_scc1 41f\n\t" \
    DG_W8_ROW_FROM(M, A0, A1, B, FMT, "", "", SRC) \
    "41:\n\t" \
    ".else\n\t" \
    DG_W8_ROW_FROM(M, A0, A1, B, FMT, MASK0, MASK1, SRC) \
    ".endif\n\t"

// Issue two B loads after panel 0 and two after panel 1.
#define DG_W8_M128_CACHE_K64(FMT, SRC, PANEL, B, ADVANCE, LOAD_LO, LOAD_HI, \
                             OFF0, OFF1, OFF2, OFF3, OFF4, OFF5, OFF6, OFF7) \
    DG_W8_READ_A(v[160:163], OFF0) \
    DG_W8_READ_A(v[164:167], OFF1) \
    ADVANCE \
    "s_waitcnt vmcnt(2) lgkmcnt(1)\n\t" \
    DG_W8_LOW(DG_W8_C0, v[160:161], DG_W8_B##B##_LO, FMT, "", SRC) \
    "s_waitcnt vmcnt(0)\n\t" \
    DG_W8_K32(DG_W8_C0, v[162:163], DG_W8_B##B##_HI, FMT, "") \
    LOAD_LO \
    DG_W8_READ_A(v[160:163], OFF2) \
    "s_waitcnt lgkmcnt(1)\n\t" \
    DG_W8_ROW_FROM(1, v[164:165], v[166:167], B, FMT, "", "", SRC) \
    LOAD_HI \
    DG_W8_READ_A(v[164:167], OFF3) \
    "s_waitcnt lgkmcnt(1)\n\t" \
    DG_W8_ROW_FROM(2, v[160:161], v[162:163], B, FMT, "", "", SRC) \
    DG_W8_READ_A(v[160:163], OFF4) \
    "s_waitcnt lgkmcnt(1)\n\t" \
    DG_W8_ROW_FROM(3, v[164:165], v[166:167], B, FMT, "", "", SRC) \
    DG_W8_READ_A(v[164:167], OFF5) \
    "s_waitcnt lgkmcnt(1)\n\t" \
    DG_W8_ROW_FROM(4, v[160:161], v[162:163], B, FMT, "", "", SRC) \
    DG_W8_READ_A(v[160:163], OFF6) \
    "s_waitcnt lgkmcnt(1)\n\t" \
    DG_W8_ROW_FROM(5, v[164:165], v[166:167], B, FMT, "", "", SRC) \
    DG_W8_READ_A(v[164:167], OFF7) \
    "s_waitcnt lgkmcnt(1)\n\t" \
    PANEL(6, v[160:161], v[162:163], B, FMT, "", "", SRC) \
    "s_waitcnt lgkmcnt(0)\n\t" \
    "s_setprio 0\n\t" \
    PANEL(7, v[164:165], v[166:167], B, FMT, "", "", SRC)
#define DG_W8_M128_CACHE_EVEN(FMT, K_STEP, SRC, PANEL) \
    DG_W8_M128_CACHE_K64(FMT, SRC, PANEL, 128, DG_W8_CACHE_NEXT_B(K_STEP), \
                         DG_W8_M128_CACHE_B144_LO, DG_W8_M128_CACHE_B144_HI, \
                         0, 1024, 2048, 3072, 4096, 5120, 6144, 7168)
#define DG_W8_M128_CACHE_ODD(FMT, K_STEP) \
    DG_W8_M128_CACHE_K64(FMT, DG_W8_ACC, DG_W8_M128_ACTIVE_PANEL, 144, DG_W8_CACHE_NEXT_B(K_STEP), \
                         DG_W8_M128_CACHE_B128_LO, DG_W8_M128_CACHE_B128_HI, \
                         8192, 9216, 10240, 11264, 12288, 13312, 14336, 15360)
#define DG_W8_M128_CACHE_TAIL(FMT) \
    DG_W8_M128_CACHE_K64(FMT, DG_W8_ACC, DG_W8_ROW_FROM, 144, "", "", "", \
                         8192, 9216, 10240, 11264, 12288, 13312, 14336, 15360)

// The final-pair comparison must stay live in SCC through the even
// step. The later branches skip B prefetch and select the peeled tail.
// M144, waves 0..3. Both projections consume B144 on even K64
// steps and unpack the next weights into B160 with ds_read_mask.
// The callers schedule panel 8 and the priority reset separately.
// L1 gate/up panels are 8 KiB apart. L2 can encode its 1 KiB
// stride in the second buffer load instead of updating s46.
#define DG_W8_B_HI_ADD_8192 "s_add_u32 s46, s45, 8192\n\t"
#define DG_W8_B_HI_ADD_1024 ""
#define DG_W8_B_HI_ADDR_8192 "s46"
#define DG_W8_B_HI_ADDR_1024 "s45 offset:1024"

#define DG_W8_M144_EVEN_ROWS_0_7(FMT, K_STEP, N_STEP, SRC) \
    DG_W8_READ_A(v[184:187], 0) \
    DG_W8_READ_A(v[172:175], 1024) \
    "s_waitcnt vmcnt(1)\n\t" \
    "s_nop 0\n\t" \
    "matrix_load_64x32_b8 s[40:43], %[d1], moffset:0 t lds\n\t" \
    "s_add_u32 s40, s40, 64\n\t" \
    "s_addc_u32 s41, s41, 0\n\t" \
    "v_bfrev_b32 v161, v176\n\t" \
    "v_bfrev_b32 v165, v177\n\t" \
    "v_bfrev_b32 v163, v178\n\t" \
    "v_bfrev_b32 v167, v179\n\t" \
    "s_waitcnt lgkmcnt(1)\n\t" \
    DG_W8_ROW_FROM(0, v[184:185], v[186:187], 144, FMT, DG_W8_MASK144(v160, v176), DG_W8_MASK144(v164, v177), SRC) \
    DG_W8_READ_A(v[184:187], 2048) \
    "s_waitcnt lgkmcnt(3)\n\t" \
    DG_W8_ROW_FROM(1, v[172:173], v[174:175], 144, FMT, DG_W8_MASK144(v162, v178), DG_W8_MASK144(v166, v179), SRC) \
    DG_W8_READ_A(v[176:179], 3072) \
    "s_waitcnt vmcnt(1)\n\t" \
    "v_bfrev_b32 v169, v180\n\t" \
    "v_bfrev_b32 v173, v181\n\t" \
    "v_bfrev_b32 v171, v182\n\t" \
    "v_bfrev_b32 v175, v183\n\t" \
    "s_waitcnt lgkmcnt(3)\n\t" \
    DG_W8_ROW_FROM(2, v[184:185], v[186:187], 144, FMT, DG_W8_MASK144(v168, v180), DG_W8_MASK144(v172, v181), SRC) \
    DG_W8_READ_A(v[184:187], 4096) \
    "s_waitcnt lgkmcnt(3)\n\t" \
    DG_W8_LOW(DG_W8_C3, v[176:177], DG_W8_B144_LO, FMT, DG_W8_MASK144(v170, v182), SRC) \
    DG_W8_MMAC(v[48:51], v[178:179], v[148:149], FMT) \
    DG_W8_MMAC(v[52:55], v[178:179], v[150:151], FMT) \
    DG_W8_MASK144(v174, v183) \
    "s_add_u32 s45, s45, " #K_STEP "\n\t" \
    DG_W8_B_HI_ADD_##N_STEP \
    "s_cmp_eq_u32 s44, 2\n\t" \
    "s_cbranch_scc1 5f\n\t" \
    "buffer_load_dwordx4 v[180:183], off, %[bres], s45\n\t" \
    "5:\n\t" \
    DG_W8_MMAC(v[56:59], v[178:179], v[156:157], FMT) \
    DG_W8_MMAC(v[60:63], v[178:179], v[158:159], FMT) \
    DG_W8_READ_A(v[176:179], 5120) \
    "s_waitcnt lgkmcnt(3)\n\t" \
    DG_W8_ROW_FROM(4, v[184:185], v[186:187], 144, FMT, DG_W8_MASK144(v161, v161), DG_W8_MASK144(v165, v165), SRC) \
    DG_W8_READ_A(v[184:187], 6144) \
    "s_waitcnt lgkmcnt(3)\n\t" \
    DG_W8_ROW_FROM(5, v[176:177], v[178:179], 144, FMT, DG_W8_MASK144(v163, v163), DG_W8_MASK144(v167, v167), SRC) \
    DG_W8_READ_A(v[176:179], 7168) \
    "s_waitcnt lgkmcnt(3)\n\t" \
    DG_W8_ROW_FROM(6, v[184:185], v[186:187], 144, FMT, DG_W8_MASK144(v169, v169), DG_W8_MASK144(v173, v173), SRC) \
    DG_W8_READ_A(v[184:187], 8192) \
    "s_waitcnt lgkmcnt(3)\n\t" \
    DG_W8_ROW_FROM(7, v[176:177], v[178:179], 144, FMT, DG_W8_MASK144(v171, v171), DG_W8_MASK144(v175, v175), SRC)

// The M144 L2 mask path uses the same even step for K0 and later groups.
// Only the low K32 addend changes. Panel 8 writes the shared zero last.
#define DG_W8_M144_L2_MASK_EVEN(SRC) \
    DG_W8_M144_EVEN_ROWS_0_7(" lit lts", 163840, 1024, SRC) \
    "s_cbranch_scc1 5f\n\t" \
    "buffer_load_dwordx4 v[176:179], off, %[bres], s45 offset:1024\n\t" \
    "5:\n\t" \
    "s_waitcnt lgkmcnt(2)\n\t" \
    DG_W8_LOW(DG_W8_C8, v[184:185], DG_W8_B144_LO, " lit lts", "", SRC) \
    "s_setprio 0\n\t" \
    DG_W8_K32(DG_W8_C8, v[186:187], DG_W8_B144_HI, " lit lts", "")

// Odd K64 steps consume B160 and refill B144. This macro covers panels 0..3.
#define DG_W8_M144_ODD_ROWS_0_3(FMT, K_STEP, N_STEP) \
    DG_W8_READ_A(v[184:187], 10240) \
    DG_W8_READ_A(v[156:159], 11264) \
    "s_waitcnt vmcnt(1)\n\t" \
    "s_nop 0\n\t" \
    "matrix_load_64x32_b8 s[40:43], %[d0], moffset:0 t lds\n\t" \
    "s_add_u32 s40, s40, 64\n\t" \
    "s_addc_u32 s41, s41, 0\n\t" \
    "v_bfrev_b32 v145, v180\n\t" \
    "v_bfrev_b32 v149, v181\n\t" \
    "v_bfrev_b32 v147, v182\n\t" \
    "v_bfrev_b32 v151, v183\n\t" \
    "s_waitcnt lgkmcnt(1)\n\t" \
    DG_W8_ROW_MASK(0, v[184:185], v[186:187], 160, FMT, DG_W8_MASK144(v144, v180), DG_W8_MASK144(v148, v181)) \
    DG_W8_READ_A(v[184:187], 12288) \
    "s_waitcnt lgkmcnt(3)\n\t" \
    DG_W8_ROW_MASK(1, v[156:157], v[158:159], 160, FMT, DG_W8_MASK144(v146, v182), DG_W8_MASK144(v150, v183)) \
    DG_W8_READ_A(v[180:183], 13312) \
    "s_waitcnt vmcnt(1)\n\t" \
    "v_bfrev_b32 v153, v176\n\t" \
    "v_bfrev_b32 v157, v177\n\t" \
    "v_bfrev_b32 v155, v178\n\t" \
    "v_bfrev_b32 v159, v179\n\t" \
    "s_waitcnt lgkmcnt(3)\n\t" \
    DG_W8_ROW_MASK(2, v[184:185], v[186:187], 160, FMT, DG_W8_MASK144(v152, v176), DG_W8_MASK144(v156, v177)) \
    DG_W8_READ_A(v[184:187], 14336) \
    "s_waitcnt lgkmcnt(3)\n\t" \
    DG_W8_K32(DG_W8_C3, v[180:181], DG_W8_B160_LO, FMT, DG_W8_MASK144(v154, v178)) \
    DG_W8_MMAC(v[48:51], v[182:183], v[164:165], FMT) \
    DG_W8_MMAC(v[52:55], v[182:183], v[166:167], FMT) \
    DG_W8_MASK144(v158, v179) \
    "s_add_u32 s45, s45, " #K_STEP "\n\t" \
    DG_W8_B_HI_ADD_##N_STEP \
    "buffer_load_dwordx4 v[176:179], off, %[bres], s45\n\t" \
    DG_W8_MMAC(v[56:59], v[182:183], v[172:173], FMT) \
    DG_W8_MMAC(v[60:63], v[182:183], v[174:175], FMT)

#if defined(__FAST_MATH__) && defined(__gfx938__)
// M144 L1 uses 80 K64 steps. Waves 0..4 stage five M32 stripes
// into alternating 10 KiB A banks. Wave 4 masks rows past valid_m.
// Waves 0..3 use LDS masks, waves 4..7 use VALU or cached BF8. Both
// groups must execute the same K64 barriers before reusing a bank.
template <PrefillVariant kVariant, bool kCache>
__device__ __forceinline__ void gemm_nine_activated(
    const int8_t* input, const int8_t* weight, char* lds, int valid_m,
    const float* q_input, const float* q_weight, float q_cap,
    wfp4a8_acc_t (&c)[2][18], uint32_t boost) {
    constexpr int K=5120, FullN=4608, M16Tiles=9;
    constexpr bool Groupwise=false;
    static_assert(kWfp4a8Bf8Restore == 0x1p14f);
    static_assert(kWideTen<kVariant>);
    static_assert(M16Tiles > 0 && M16Tiles <= 10);
    uint32_t local_tid = threadIdx.x;
    if constexpr (uses_matrix(kVariant) && M16Tiles != 8)
        asm volatile("" : "+v"(local_tid) :: "memory");
    const uint32_t tid = uses_matrix(kVariant) ? local_tid & 511u : local_tid;
    const uint32_t lane = tid & 63u;
    const uint32_t row = lane & 15u;
    const uint32_t k_group = lane >> 4;
    const uint32_t a_row = tid >> 2;
    const uint32_t a_col = ((tid & 3u) ^ ((a_row >> 1) & 3u)) << 4;
    const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(tid >> 6));
    const uint32_t lds_base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(lds));
    const uint32_t staged_ninth_row = a_row + kM < valid_m ? a_row + kM : valid_m - 1;
    const uint32_t ninth_row = (kM + row < valid_m) ? kM + row : valid_m - 1;
    Addresses p{
        wfp4a8_a_resource(reinterpret_cast<const char*>(input), K, valid_m),
        wfp4a8_b_resource(reinterpret_cast<const char*>(weight)),
        (a_row < valid_m ? a_row : valid_m - 1) * K + a_col,
        staged_ninth_row * K + a_col,
        (k_group << 8) + (row << 4),
        lds_base + (static_cast<uint32_t>(wave) << 10),
        lds_base + (row << 6) + ((k_group ^ ((row >> 1) & 3u)) << 4),
        wave,
    };
#if defined(__gfx938__)
    if constexpr (M16Tiles == 9 && kWideTen<kVariant>) {
        static_assert(K == (Groupwise ? 2304 : 5120));
        static_assert(FullN == (Groupwise ? 5120 : 4608));
        const uint32_t w = static_cast<uint32_t>(wave);
        const uint32_t first = (w < 5 ? w : 0u)*32u;
        const uint64_t address = reinterpret_cast<uint64_t>(input+first*K);
        const uint64_t addr = uint64_t(uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(address)))) |
            (uint64_t(uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(address >> 32)))) << 32);
        const uint32_t base = __builtin_amdgcn_readfirstlane(lds_base) | 0x80000000u;
        const uint32_t d0 = base + first * 64u;
        const uint32_t d1 = d0 + 10240u;
        const uint32_t ctrl = __builtin_amdgcn_readfirstlane((3u << 16) |
             (w==4 ? uint32_t(160-valid_m)<<8 : 0u));
        p.b_resource[1] = (p.b_resource[1] & 0xffffu) | 0x00100000u;
        p.b_resource[3] = 0x00800000u;
        using Gate = vec<float,8>;
        const uint32_t last = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(valid_m - 1));
        const uint32_t cap = __builtin_amdgcn_readfirstlane(__float_as_uint(q_cap));
        const uint64_t iq = reinterpret_cast<uintptr_t>(q_input);
        const uint64_t wq = reinterpret_cast<uintptr_t>(q_weight);
        Gate gate0, gate1, gate2, gate3, gate4, gate5, gate6, gate7, gate8;
            asm volatile(
                "s_cmp_eq_u32 %[role], 0\n\t"
                "s_cbranch_scc1 8f\n\t"
                "s_waitcnt vmcnt(0) lgkmcnt(0)\n\t"
                "s_mov_b32 m0, %[base]\n\t"
                "s_mov_b64 s[40:41], %[addr]\n\t"
                "s_and_b32 s41, s41, 0xffff\n\t"
                "s_mov_b32 s42, 5120\n\t"
                "s_mov_b32 s43, %[ctrl]\n\t"
                "s_mov_b32 s44, 80\n\t"
                "s_lshl_b32 s45, %[wave], 10\n\t"
                "s_add_u32 s46, s45, 8192\n\t"
                "s_mov_b32 s47, 0x8e8e8e8e\n\t"
                "s_and_b32 s48, %[base], 0xffff\n\t"
                "s_add_u32 s48, s48, 20480\n\t"
                "v_mov_b32 v189, s48\n\t"
                "v_mov_b32 v190, 0\n\t"
                "s_cmp_eq_u32 %[wave], 0\n\t"
                "s_cbranch_scc0 6f\n\t"
                "s_mov_b64 s[48:49], exec\n\t"
                "s_mov_b64 exec, 1\n\t"
                "v_mov_b32 v160, s47\n\t"
                "ds_write_b32 v189, v160\n\t"
                "s_mov_b64 exec, s[48:49]\n\t"
                "6:\n\t"
                "s_cmp_ge_u32 %[wave], 5\n\t"
                "s_cbranch_scc1 1f\n\t"
                "s_nop 0\n\t"
                "matrix_load_64x32_b8 s[40:43], %[d0], moffset:0 t lds\n\t"
                "s_add_u32 s40, s40, 64\n\t"
                "s_addc_u32 s41, s41, 0\n\t"
                "1:\n\t"
                "s_add_u32 s46, s45, 8192\n\t"
                "buffer_load_dwordx4 v[180:183], off, %[bres], s45\n\t"
                "buffer_load_dwordx4 v[176:179], off, %[bres], s46\n\t"
                "v_mov_b64 v[140:141], 0\n\t"
                "v_mov_b64 v[142:143], 0\n\t"
                "s_waitcnt vmcnt(0) lgkmcnt(0)\n\t"
                DG_W8_UNPACK(v144, v145, v180)
                DG_W8_UNPACK(v148, v149, v181)
                DG_W8_UNPACK(v146, v147, v182)
                DG_W8_UNPACK(v150, v151, v183)
                DG_W8_UNPACK(v152, v153, v176)
                DG_W8_UNPACK(v156, v157, v177)
                DG_W8_UNPACK(v154, v155, v178)
                DG_W8_UNPACK(v158, v159, v179)
                "s_add_u32 s45, s45, 147456\n\t"
                "s_add_u32 s46, s45, 8192\n\t"
                "buffer_load_dwordx4 v[176:179], off, %[bres], s45\n\t"
                "buffer_load_dwordx4 v[180:183], off, %[bres], s46\n\t"
                "s_barrier\n\t"
                "s_setprio 1\n\t"
                DG_W8_M144_EVEN_ROWS_0_7("", 147456, 8192, DG_W8_INIT144)
                "s_setprio 0\n\t"
                "s_cbranch_scc1 5f\n\t"
                "buffer_load_dwordx4 v[176:179], off, %[bres], s46\n\t"
                "5:\n\t"
                "s_waitcnt lgkmcnt(2)\n\t"
                DG_W8_ROW_FROM(8, v[184:185], v[186:187], 144, "", "", "", DG_W8_INIT144)
                "s_branch 30f\n\t"
                "2:\n\t"
                DG_W8_M144_EVEN_ROWS_0_7("", 147456, 8192, DG_W8_ACC)
                "s_setprio 0\n\t"
                "s_cbranch_scc1 5f\n\t"
                "buffer_load_dwordx4 v[176:179], off, %[bres], s46\n\t"
                "5:\n\t"
                "s_waitcnt lgkmcnt(2)\n\t"
                DG_W8_ROW(8, v[184:185], v[186:187], 144, "")
                "30:\n\t"
                "s_cbranch_scc1 9f\n\t"
                "s_waitcnt vmcnt(2)\n\t"
                "s_barrier\n\t"
                "s_setprio 1\n\t"
                DG_W8_M144_ODD_ROWS_0_3("", 147456, 8192)
                DG_W8_READ_A(v[180:183], 15360)
                "s_waitcnt lgkmcnt(3)\n\t"
                DG_W8_ROW_MASK(4, v[184:185], v[186:187], 160, "", DG_W8_MASK144(v145, v145), DG_W8_MASK144(v149, v149))
                DG_W8_READ_A(v[184:187], 16384)
                "s_waitcnt lgkmcnt(3)\n\t"
                DG_W8_ROW_MASK(5, v[180:181], v[182:183], 160, "", DG_W8_MASK144(v147, v147), DG_W8_MASK144(v151, v151))
                DG_W8_READ_A(v[180:183], 17408)
                "s_waitcnt lgkmcnt(3)\n\t"
                DG_W8_ROW_MASK(6, v[184:185], v[186:187], 160, "", DG_W8_MASK144(v153, v153), DG_W8_MASK144(v157, v157))
                DG_W8_READ_A(v[184:187], 18432)
                "s_waitcnt lgkmcnt(3)\n\t"
                DG_W8_ROW_MASK(7, v[180:181], v[182:183], 160, "", DG_W8_MASK144(v155, v155), DG_W8_MASK144(v159, v159))
                "s_setprio 0\n\t"
                "buffer_load_dwordx4 v[180:183], off, %[bres], s46\n\t"
                "s_waitcnt lgkmcnt(2)\n\t"
                DG_W8_ROW(8, v[184:185], v[186:187], 160, "")
                "s_sub_u32 s44, s44, 2\n\t"
                "s_waitcnt vmcnt(2)\n\t"
                "s_barrier\n\t"
                "s_setprio 1\n\t"
                "s_branch 2b\n\t"
                "9:\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_barrier\n\t"
                "s_setprio 1\n\t"
                DG_W8_READ_A(v[184:187], 10240)
                DG_W8_READ_A(v[156:159], 11264)
                "s_waitcnt lgkmcnt(1)\n\t"
                DG_W8_ROW(0, v[184:185], v[186:187], 160, "")
                DG_W8_READ_A(v[184:187], 12288)
                "s_waitcnt lgkmcnt(1)\n\t"
                DG_W8_ROW(1, v[156:157], v[158:159], 160, "")
                DG_W8_READ_A(v[180:183], 13312)
                "s_waitcnt lgkmcnt(1)\n\t"
                DG_W8_ROW(2, v[184:185], v[186:187], 160, "")
                DG_W8_READ_A(v[184:187], 14336)
                "s_waitcnt lgkmcnt(1)\n\t"
                DG_W8_ROW(3, v[180:181], v[182:183], 160, "")
                DG_W8_READ_A(v[180:183], 15360)
                "s_waitcnt lgkmcnt(1)\n\t"
                DG_W8_ROW(4, v[184:185], v[186:187], 160, "")
                DG_W8_READ_A(v[184:187], 16384)
                "s_waitcnt lgkmcnt(1)\n\t"
                DG_W8_ROW(5, v[180:181], v[182:183], 160, "")
                DG_W8_READ_A(v[180:183], 17408)
                "s_waitcnt lgkmcnt(1)\n\t"
                DG_W8_ROW(6, v[184:185], v[186:187], 160, "")
                DG_W8_READ_A(v[184:187], 18432)
                "s_waitcnt lgkmcnt(1)\n\t"
                DG_W8_ROW(7, v[180:181], v[182:183], 160, "")
                "s_setprio 0\n\t"
                "s_waitcnt lgkmcnt(0)\n\t"
                DG_W8_ROW(8, v[184:185], v[186:187], 160, "")
                "v_mbcnt_lo_u32_b32 v180, -1, 0\n\t"
                "v_mbcnt_hi_u32_b32 v180, -1, v180\n\t"
                "v_lshlrev_b32 v180, 4, v180\n\t"
                "s_branch 7f\n\t"
                "8:\n\t"
                "s_waitcnt vmcnt(0) lgkmcnt(0)\n\t"
                "s_mov_b32 m0, %[base]\n\t"
                "s_mov_b64 s[40:41], %[addr]\n\t"
                "s_and_b32 s41, s41, 0xffff\n\t"
                "s_mov_b32 s42, 5120\n\t"
                "s_mov_b32 s43, %[ctrl]\n\t"
                "s_mov_b32 s44, 80\n\t"
                ".if %[weight_cache]\n\t"
                "s_lshl_b32 s45, %[wave], 12\n\t"
                DG_W8_M144_CACHE_INIT
                DG_W8_M144_CACHE_SYNC
                DG_W8_M144_CACHE_EVEN("", 147456, DG_W8_INIT144)
                DG_W8_M144_CACHE_SYNC
                "s_branch 30f\n\t"
                "2:\n\t"
                DG_W8_M144_CACHE_EVEN("", 147456, DG_W8_ACC)
                DG_W8_M144_CACHE_SYNC
                "30:\n\t"
                "s_cmp_eq_u32 s44, 2\n\t"
                "s_cbranch_scc1 9f\n\t"
                DG_W8_M144_CACHE_ODD("", 147456)
                DG_W8_M144_CACHE_SYNC
                "s_sub_u32 s44, s44, 2\n\t"
                "s_branch 2b\n\t"
                "9:\n\t"
                DG_W8_M144_CACHE_TAIL("")
                "v_mbcnt_lo_u32_b32 v180, -1, 0\n\t"
                "v_mbcnt_hi_u32_b32 v180, -1, v180\n\t"
                "v_lshlrev_b32 v180, 4, v180\n\t"
                ".else\n\t"
                "s_lshl_b32 s45, %[wave], 10\n\t"
                "s_add_u32 s46, s45, 8192\n\t"
                "s_mov_b32 s47, 0x8e8e8e8e\n\t"
                "v_mbcnt_lo_u32_b32 v180, -1, 0\n\t"
                "v_mbcnt_hi_u32_b32 v180, -1, v180\n\t"
                "v_lshlrev_b32 v180, 4, v180\n\t"
                "s_cmp_ge_u32 %[wave], 5\n\t"
                "s_cbranch_scc1 1f\n\t"
                "s_nop 0\n\t"
                "matrix_load_64x32_b8 s[40:43], %[d0], moffset:0 t lds\n\t"
                "s_add_u32 s40, s40, 64\n\t"
                "s_addc_u32 s41, s41, 0\n\t"
                "1:\n\t"
                "buffer_load_dwordx4 v[172:175], off, %[bres], s45\n\t"
                "buffer_load_dwordx4 v[176:179], off, %[bres], s46\n\t"
                DG_W8_ZERO(DG_W8_PAIRS0)
                DG_W8_ZERO(DG_W8_PAIRS1)
                DG_W8_ZERO(DG_W8_PAIRS2)
                DG_W8_ZERO(DG_W8_PAIRS3)
                DG_W8_ZERO(DG_W8_PAIRS4)
                DG_W8_ZERO(DG_W8_PAIRS5)
                DG_W8_ZERO(DG_W8_PAIRS6)
                DG_W8_ZERO(DG_W8_PAIRS7)
                DG_W8_ZERO(DG_W8_PAIRS8)
                "s_waitcnt vmcnt(2)\n\t"
                "s_barrier\n\t"
                "s_setprio 1\n\t"
                "2:\n\t"
                DG_W8_READ_A(v[160:163], 0)
                DG_W8_READ_A(v[164:167], 1024)
                DG_W8_READ_A(v[168:171], 2048)
                "s_waitcnt vmcnt(0)\n\t"
                "s_cmp_ge_u32 %[wave], 5\n\t"
                "s_cbranch_scc1 1f\n\t"
                "s_nop 0\n\t"
                "matrix_load_64x32_b8 s[40:43], %[d1], moffset:0 t lds\n\t"
                "s_add_u32 s40, s40, 64\n\t"
                "s_addc_u32 s41, s41, 0\n\t"
                "1:\n\t"
                "s_add_u32 s45, s45, 147456\n\t"
                "s_add_u32 s46, s45, 8192\n\t"
                DG_W8_UNPACK(v150, v151, v175)
                DG_W8_UNPACK(v148, v149, v173)
                DG_W8_UNPACK(v146, v147, v174)
                DG_W8_UNPACK(v144, v145, v172)
                "buffer_load_dwordx4 v[172:175], off, %[bres], s45\n\t"
                DG_W8_UNPACK(v158, v159, v179)
                DG_W8_UNPACK(v156, v157, v177)
                DG_W8_UNPACK(v154, v155, v178)
                DG_W8_UNPACK(v152, v153, v176)
                "buffer_load_dwordx4 v[176:179], off, %[bres], s46\n\t"
                "s_waitcnt lgkmcnt(2)\n\t"
                DG_W8_ROW(0, v[160:161], v[162:163], 144, "")
                DG_W8_READ_A(v[160:163], 3072)
                "s_waitcnt lgkmcnt(2)\n\t"
                DG_W8_ROW(1, v[164:165], v[166:167], 144, "")
                DG_W8_READ_A(v[164:167], 4096)
                "s_waitcnt lgkmcnt(2)\n\t"
                DG_W8_ROW(2, v[168:169], v[170:171], 144, "")
                DG_W8_READ_A(v[168:171], 5120)
                "s_waitcnt lgkmcnt(2)\n\t"
                DG_W8_ROW(3, v[160:161], v[162:163], 144, "")
                DG_W8_READ_A(v[160:163], 6144)
                "s_waitcnt lgkmcnt(2)\n\t"
                DG_W8_ROW(4, v[164:165], v[166:167], 144, "")
                DG_W8_READ_A(v[164:167], 7168)
                "s_waitcnt lgkmcnt(2)\n\t"
                DG_W8_ROW(5, v[168:169], v[170:171], 144, "")
                DG_W8_READ_A(v[168:171], 8192)
                "s_waitcnt lgkmcnt(2)\n\t"
                DG_W8_ROW(6, v[160:161], v[162:163], 144, "")
                "s_waitcnt lgkmcnt(1)\n\t"
                DG_W8_ROW(7, v[164:165], v[166:167], 144, "")
                "s_setprio 0\n\t"
                "s_waitcnt lgkmcnt(0)\n\t"
                DG_W8_ROW(8, v[168:169], v[170:171], 144, "")
                "s_sub_u32 s44, s44, 1\n\t"
                "s_waitcnt vmcnt(2)\n\t"
                "s_barrier\n\t"
                "s_setprio 1\n\t"
                DG_W8_READ_A(v[160:163], 10240)
                DG_W8_READ_A(v[164:167], 11264)
                DG_W8_READ_A(v[168:171], 12288)
                "s_waitcnt vmcnt(0)\n\t"
                "s_cmp_eq_u32 s44, 1\n\t"
                "s_cbranch_scc1 4f\n\t"
                "s_cmp_ge_u32 %[wave], 5\n\t"
                "s_cbranch_scc1 1f\n\t"
                "s_nop 0\n\t"
                "matrix_load_64x32_b8 s[40:43], %[d0], moffset:0 t lds\n\t"
                "s_add_u32 s40, s40, 64\n\t"
                "s_addc_u32 s41, s41, 0\n\t"
                "1:\n\t"
                "s_add_u32 s45, s45, 147456\n\t"
                "s_add_u32 s46, s45, 8192\n\t"
                "4:\n\t"
                DG_W8_UNPACK(v150, v151, v175)
                DG_W8_UNPACK(v148, v149, v173)
                DG_W8_UNPACK(v146, v147, v174)
                DG_W8_UNPACK(v144, v145, v172)
                "s_cmp_eq_u32 s44, 1\n\t"
                "s_cbranch_scc1 5f\n\t"
                "buffer_load_dwordx4 v[172:175], off, %[bres], s45\n\t"
                "5:\n\t"
                DG_W8_UNPACK(v158, v159, v179)
                DG_W8_UNPACK(v156, v157, v177)
                DG_W8_UNPACK(v154, v155, v178)
                DG_W8_UNPACK(v152, v153, v176)
                "s_cmp_eq_u32 s44, 1\n\t"
                "s_cbranch_scc1 6f\n\t"
                "buffer_load_dwordx4 v[176:179], off, %[bres], s46\n\t"
                "6:\n\t"
                "s_waitcnt lgkmcnt(2)\n\t"
                DG_W8_ROW(0, v[160:161], v[162:163], 144, "")
                DG_W8_READ_A(v[160:163], 13312)
                "s_waitcnt lgkmcnt(2)\n\t"
                DG_W8_ROW(1, v[164:165], v[166:167], 144, "")
                DG_W8_READ_A(v[164:167], 14336)
                "s_waitcnt lgkmcnt(2)\n\t"
                DG_W8_ROW(2, v[168:169], v[170:171], 144, "")
                DG_W8_READ_A(v[168:171], 15360)
                "s_waitcnt lgkmcnt(2)\n\t"
                DG_W8_ROW(3, v[160:161], v[162:163], 144, "")
                DG_W8_READ_A(v[160:163], 16384)
                "s_waitcnt lgkmcnt(2)\n\t"
                DG_W8_ROW(4, v[164:165], v[166:167], 144, "")
                DG_W8_READ_A(v[164:167], 17408)
                "s_waitcnt lgkmcnt(2)\n\t"
                DG_W8_ROW(5, v[168:169], v[170:171], 144, "")
                DG_W8_READ_A(v[168:171], 18432)
                "s_waitcnt lgkmcnt(2)\n\t"
                DG_W8_ROW(6, v[160:161], v[162:163], 144, "")
                "s_waitcnt lgkmcnt(1)\n\t"
                DG_W8_ROW(7, v[164:165], v[166:167], 144, "")
                "s_setprio 0\n\t"
                "s_waitcnt lgkmcnt(0)\n\t"
                DG_W8_ROW(8, v[168:169], v[170:171], 144, "")
                "s_sub_u32 s44, s44, 1\n\t"
                "s_cmp_eq_u32 s44, 0\n\t"
                "s_cbranch_scc1 7f\n\t"
                "s_waitcnt vmcnt(2)\n\t"
                "s_barrier\n\t"
                "s_setprio 1\n\t"
                "s_branch 2b\n\t"
                ".endif\n\t"
                "7:\n\t"
                "s_setprio 0\n\t"
                "s_waitcnt vmcnt(0) lgkmcnt(0)\n\t"
                "s_cmp_eq_u32 %[boost], 0\n\t"
                "s_cbranch_scc1 81f\n\t"
                "s_setprio 1\n\t"
                "81:\n\t"
                "s_nop 1\n\t"
                "s_lshl_b32 s40, %[wave], 7\n\t"
                "s_lshl_b32 s41, %[last], 2\n\t"
                "v_lshrrev_b32 v160, 3, v180\n\t"
                "v_lshrrev_b32 v161, 2, v180\n\t"
                "v_and_b32 v160, 96, v160\n\t"
                "v_and_b32 v162, 60, v161\n\t"
                "v_or_b32 v160, s40, v160\n\t"
                "v_add_u32_e32 v163, 512, v162\n\t"
                "v_min_u32_e32 v163, s41, v163\n\t"
                "global_load_dwordx4 v[144:147], v160, %[wq] offset:0\n\t"
                "global_load_dwordx4 v[148:151], v160, %[wq] offset:16\n\t"
                "global_load_dwordx4 v[152:155], v160, %[wq] offset:1024\n\t"
                "global_load_dwordx4 v[156:159], v160, %[wq] offset:1040\n\t"
                "global_load_dword v164, v161, %[iq] offset:0\n\t"
                "global_load_dword v165, v161, %[iq] offset:256\n\t"
                "global_load_dword v166, v163, %[iq] offset:0\n\t"
                "s_or_b32 s43, %[cap], 0x80000000\n\t"
                "v_mov_b32_e32 v180, s43\n\t"
                "v_mov_b32_e32 v163, %[cap]\n\t"
                "s_waitcnt vmcnt(3)\n\t"
                "v_mov_b32_e32 v160, v145\n\t"
                "v_mov_b32_e32 v161, v149\n\t"
                "v_mov_b32_e32 v145, v146\n\t"
                "v_mov_b32_e32 v149, v150\n\t"
                "v_mov_b32_e32 v146, v160\n\t"
                "v_mov_b32_e32 v150, v161\n\t"
                "v_mov_b32_e32 v160, v153\n\t"
                "v_mov_b32_e32 v161, v157\n\t"
                "v_mov_b32_e32 v153, v154\n\t"
                "v_mov_b32_e32 v157, v158\n\t"
                "v_mov_b32_e32 v154, v160\n\t"
                "v_mov_b32_e32 v158, v161\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "v_mul_f32_e32 v164, 0x46800000, v164\n\t"
                "v_mul_f32_e32 v165, 0x46800000, v165\n\t"
                "v_mul_f32_e32 v166, 0x46800000, v166\n\t"
                "ds_bpermute_b32 v160, v162, v164 offset:0\n\t"
                "v_pk_mul_f32 v[0:1], v[0:1], v[144:145]\n\t"
                "v_pk_mul_f32 v[8:9], v[8:9], v[152:153]\n\t"
                "v_pk_mul_f32 v[2:3], v[2:3], v[148:149]\n\t"
                "v_pk_mul_f32 v[10:11], v[10:11], v[156:157]\n\t"
                "v_pk_mul_f32 v[4:5], v[4:5], v[146:147]\n\t"
                "v_pk_mul_f32 v[12:13], v[12:13], v[154:155]\n\t"
                "v_pk_mul_f32 v[6:7], v[6:7], v[150:151]\n\t"
                "v_pk_mul_f32 v[14:15], v[14:15], v[158:159]\n\t"
                "s_waitcnt lgkmcnt(0)\n\t"
                "v_mov_b32_e32 v161, v160\n\t"
                "v_pk_mul_f32 v[0:1], v[0:1], v[160:161]\n\t"
                "v_pk_mul_f32 v[8:9], v[8:9], v[160:161]\n\t"
                "v_pk_mul_f32 v[2:3], v[2:3], v[160:161]\n\t"
                "v_pk_mul_f32 v[10:11], v[10:11], v[160:161]\n\t"
                "v_pk_mul_f32 v[4:5], v[4:5], v[160:161]\n\t"
                "v_pk_mul_f32 v[12:13], v[12:13], v[160:161]\n\t"
                "v_pk_mul_f32 v[6:7], v[6:7], v[160:161]\n\t"
                "v_pk_mul_f32 v[14:15], v[14:15], v[160:161]\n\t"
                "v_mov_b32_e32 v160, 0xbfb8aa3b\n\t"
                "v_mov_b32_e32 v161, v160\n\t"
                "v_min_f32_e32 v0, %[cap], v0\n\t"
                "v_med3_f32 v8, v8, v180, v163\n\t"
                "v_min_f32_e32 v1, %[cap], v1\n\t"
                "v_med3_f32 v9, v9, v180, v163\n\t"
                "v_min_f32_e32 v2, %[cap], v2\n\t"
                "v_med3_f32 v10, v10, v180, v163\n\t"
                "v_min_f32_e32 v3, %[cap], v3\n\t"
                "v_med3_f32 v11, v11, v180, v163\n\t"
                "v_min_f32_e32 v4, %[cap], v4\n\t"
                "v_med3_f32 v12, v12, v180, v163\n\t"
                "v_min_f32_e32 v5, %[cap], v5\n\t"
                "v_med3_f32 v13, v13, v180, v163\n\t"
                "v_min_f32_e32 v6, %[cap], v6\n\t"
                "v_med3_f32 v14, v14, v180, v163\n\t"
                "v_min_f32_e32 v7, %[cap], v7\n\t"
                "v_med3_f32 v15, v15, v180, v163\n\t"
                "v_pk_mul_f32 v[8:9], v[0:1], v[8:9]\n\t"
                "v_pk_mul_f32 v[10:11], v[2:3], v[10:11]\n\t"
                "v_pk_mul_f32 v[12:13], v[4:5], v[12:13]\n\t"
                "v_pk_mul_f32 v[14:15], v[6:7], v[14:15]\n\t"
                "v_pk_mul_f32 v[0:1], v[160:161], v[0:1]\n\t"
                "v_pk_mul_f32 v[2:3], v[160:161], v[2:3]\n\t"
                "v_pk_mul_f32 v[4:5], v[160:161], v[4:5]\n\t"
                "v_pk_mul_f32 v[6:7], v[160:161], v[6:7]\n\t"
                "v_mov_b32_e32 v160, 1.0\n\t"
                "v_mov_b32_e32 v161, 1.0\n\t"
                "v_exp_f32_e32 v0, v0\n\t"
                "v_exp_f32_e32 v1, v1\n\t"
                "v_exp_f32_e32 v2, v2\n\t"
                "v_exp_f32_e32 v3, v3\n\t"
                "v_exp_f32_e32 v4, v4\n\t"
                "v_exp_f32_e32 v5, v5\n\t"
                "v_exp_f32_e32 v6, v6\n\t"
                "v_exp_f32_e32 v7, v7\n\t"
                "v_pk_add_f32 v[0:1], v[160:161], v[0:1]\n\t"
                "v_pk_add_f32 v[2:3], v[160:161], v[2:3]\n\t"
                "v_pk_add_f32 v[4:5], v[160:161], v[4:5]\n\t"
                "v_pk_add_f32 v[6:7], v[160:161], v[6:7]\n\t"
                "v_rcp_f32_e32 v0, v0\n\t"
                "v_rcp_f32_e32 v1, v1\n\t"
                "v_rcp_f32_e32 v2, v2\n\t"
                "v_rcp_f32_e32 v3, v3\n\t"
                "v_rcp_f32_e32 v4, v4\n\t"
                "v_rcp_f32_e32 v5, v5\n\t"
                "v_rcp_f32_e32 v6, v6\n\t"
                "v_rcp_f32_e32 v7, v7\n\t"
                "v_pk_mul_f32 v[0:1], v[8:9], v[0:1]\n\t"
                "v_pk_mul_f32 v[2:3], v[10:11], v[2:3]\n\t"
                "v_pk_mul_f32 v[4:5], v[12:13], v[4:5]\n\t"
                "v_pk_mul_f32 v[6:7], v[14:15], v[6:7]\n\t"
                "ds_bpermute_b32 v8, v162, v164 offset:64\n\t"
                "ds_bpermute_b32 v10, v162, v164 offset:128\n\t"
                "ds_bpermute_b32 v12, v162, v164 offset:192\n\t"
                "v_pk_mul_f32 v[16:17], v[16:17], v[144:145]\n\t"
                "v_pk_mul_f32 v[24:25], v[24:25], v[152:153]\n\t"
                "v_pk_mul_f32 v[18:19], v[18:19], v[148:149]\n\t"
                "v_pk_mul_f32 v[26:27], v[26:27], v[156:157]\n\t"
                "v_pk_mul_f32 v[20:21], v[20:21], v[146:147]\n\t"
                "v_pk_mul_f32 v[28:29], v[28:29], v[154:155]\n\t"
                "v_pk_mul_f32 v[22:23], v[22:23], v[150:151]\n\t"
                "v_pk_mul_f32 v[30:31], v[30:31], v[158:159]\n\t"
                "s_waitcnt lgkmcnt(0)\n\t"
                "v_mov_b32_e32 v9, v8\n\t"
                "v_pk_mul_f32 v[16:17], v[16:17], v[8:9]\n\t"
                "v_pk_mul_f32 v[24:25], v[24:25], v[8:9]\n\t"
                "v_pk_mul_f32 v[18:19], v[18:19], v[8:9]\n\t"
                "v_pk_mul_f32 v[26:27], v[26:27], v[8:9]\n\t"
                "v_pk_mul_f32 v[20:21], v[20:21], v[8:9]\n\t"
                "v_pk_mul_f32 v[28:29], v[28:29], v[8:9]\n\t"
                "v_pk_mul_f32 v[22:23], v[22:23], v[8:9]\n\t"
                "v_pk_mul_f32 v[30:31], v[30:31], v[8:9]\n\t"
                "v_mov_b32_e32 v160, 0xbfb8aa3b\n\t"
                "v_mov_b32_e32 v161, v160\n\t"
                "v_min_f32_e32 v16, %[cap], v16\n\t"
                "v_med3_f32 v24, v24, v180, v163\n\t"
                "v_min_f32_e32 v17, %[cap], v17\n\t"
                "v_med3_f32 v25, v25, v180, v163\n\t"
                "v_min_f32_e32 v18, %[cap], v18\n\t"
                "v_med3_f32 v26, v26, v180, v163\n\t"
                "v_min_f32_e32 v19, %[cap], v19\n\t"
                "v_med3_f32 v27, v27, v180, v163\n\t"
                "v_min_f32_e32 v20, %[cap], v20\n\t"
                "v_med3_f32 v28, v28, v180, v163\n\t"
                "v_min_f32_e32 v21, %[cap], v21\n\t"
                "v_med3_f32 v29, v29, v180, v163\n\t"
                "v_min_f32_e32 v22, %[cap], v22\n\t"
                "v_med3_f32 v30, v30, v180, v163\n\t"
                "v_min_f32_e32 v23, %[cap], v23\n\t"
                "v_med3_f32 v31, v31, v180, v163\n\t"
                "v_pk_mul_f32 v[24:25], v[16:17], v[24:25]\n\t"
                "v_pk_mul_f32 v[26:27], v[18:19], v[26:27]\n\t"
                "v_pk_mul_f32 v[28:29], v[20:21], v[28:29]\n\t"
                "v_pk_mul_f32 v[30:31], v[22:23], v[30:31]\n\t"
                "v_pk_mul_f32 v[16:17], v[160:161], v[16:17]\n\t"
                "v_pk_mul_f32 v[18:19], v[160:161], v[18:19]\n\t"
                "v_pk_mul_f32 v[20:21], v[160:161], v[20:21]\n\t"
                "v_pk_mul_f32 v[22:23], v[160:161], v[22:23]\n\t"
                "v_mov_b32_e32 v14, 1.0\n\t"
                "v_mov_b32_e32 v15, 1.0\n\t"
                "v_exp_f32_e32 v16, v16\n\t"
                "v_exp_f32_e32 v17, v17\n\t"
                "v_exp_f32_e32 v18, v18\n\t"
                "v_exp_f32_e32 v19, v19\n\t"
                "v_exp_f32_e32 v20, v20\n\t"
                "v_exp_f32_e32 v21, v21\n\t"
                "v_exp_f32_e32 v22, v22\n\t"
                "v_exp_f32_e32 v23, v23\n\t"
                "v_pk_add_f32 v[16:17], v[14:15], v[16:17]\n\t"
                "v_pk_add_f32 v[18:19], v[14:15], v[18:19]\n\t"
                "v_pk_add_f32 v[20:21], v[14:15], v[20:21]\n\t"
                "v_pk_add_f32 v[22:23], v[14:15], v[22:23]\n\t"
                "v_rcp_f32_e32 v16, v16\n\t"
                "v_rcp_f32_e32 v17, v17\n\t"
                "v_rcp_f32_e32 v18, v18\n\t"
                "v_rcp_f32_e32 v19, v19\n\t"
                "v_rcp_f32_e32 v20, v20\n\t"
                "v_rcp_f32_e32 v21, v21\n\t"
                "v_rcp_f32_e32 v22, v22\n\t"
                "v_rcp_f32_e32 v23, v23\n\t"
                "v_pk_mul_f32 v[16:17], v[24:25], v[16:17]\n\t"
                "v_pk_mul_f32 v[18:19], v[26:27], v[18:19]\n\t"
                "v_pk_mul_f32 v[20:21], v[28:29], v[20:21]\n\t"
                "v_pk_mul_f32 v[22:23], v[30:31], v[22:23]\n\t"
                "ds_bpermute_b32 v24, v162, v165 offset:0\n\t"
                "ds_bpermute_b32 v26, v162, v165 offset:64\n\t"
                "ds_bpermute_b32 v28, v162, v165 offset:128\n\t"
                "ds_bpermute_b32 v30, v162, v165 offset:192\n\t"
                "v_pk_mul_f32 v[32:33], v[32:33], v[144:145]\n\t"
                "v_pk_mul_f32 v[40:41], v[40:41], v[152:153]\n\t"
                "v_pk_mul_f32 v[34:35], v[34:35], v[148:149]\n\t"
                "v_pk_mul_f32 v[42:43], v[42:43], v[156:157]\n\t"
                "v_pk_mul_f32 v[36:37], v[36:37], v[146:147]\n\t"
                "v_pk_mul_f32 v[44:45], v[44:45], v[154:155]\n\t"
                "v_pk_mul_f32 v[38:39], v[38:39], v[150:151]\n\t"
                "v_pk_mul_f32 v[46:47], v[46:47], v[158:159]\n\t"
                "v_pk_mul_f32 v[48:49], v[48:49], v[144:145]\n\t"
                "v_pk_mul_f32 v[56:57], v[56:57], v[152:153]\n\t"
                "v_pk_mul_f32 v[50:51], v[50:51], v[148:149]\n\t"
                "v_pk_mul_f32 v[58:59], v[58:59], v[156:157]\n\t"
                "v_pk_mul_f32 v[52:53], v[52:53], v[146:147]\n\t"
                "v_pk_mul_f32 v[60:61], v[60:61], v[154:155]\n\t"
                "v_pk_mul_f32 v[54:55], v[54:55], v[150:151]\n\t"
                "v_pk_mul_f32 v[62:63], v[62:63], v[158:159]\n\t"
                "v_mov_b32_e32 v11, v10\n\t"
                "v_mov_b32_e32 v13, v12\n\t"
                "v_pk_mul_f32 v[32:33], v[32:33], v[10:11]\n\t"
                "v_pk_mul_f32 v[40:41], v[40:41], v[10:11]\n\t"
                "v_pk_mul_f32 v[34:35], v[34:35], v[10:11]\n\t"
                "v_pk_mul_f32 v[42:43], v[42:43], v[10:11]\n\t"
                "v_pk_mul_f32 v[36:37], v[36:37], v[10:11]\n\t"
                "v_pk_mul_f32 v[44:45], v[44:45], v[10:11]\n\t"
                "v_pk_mul_f32 v[38:39], v[38:39], v[10:11]\n\t"
                "v_pk_mul_f32 v[46:47], v[46:47], v[10:11]\n\t"
                "v_pk_mul_f32 v[48:49], v[48:49], v[12:13]\n\t"
                "v_pk_mul_f32 v[56:57], v[56:57], v[12:13]\n\t"
                "v_pk_mul_f32 v[50:51], v[50:51], v[12:13]\n\t"
                "v_pk_mul_f32 v[58:59], v[58:59], v[12:13]\n\t"
                "v_pk_mul_f32 v[52:53], v[52:53], v[12:13]\n\t"
                "v_pk_mul_f32 v[60:61], v[60:61], v[12:13]\n\t"
                "v_pk_mul_f32 v[54:55], v[54:55], v[12:13]\n\t"
                "v_pk_mul_f32 v[62:63], v[62:63], v[12:13]\n\t"
                "v_min_f32_e32 v32, %[cap], v32\n\t"
                "v_med3_f32 v40, v40, v180, v163\n\t"
                "v_min_f32_e32 v33, %[cap], v33\n\t"
                "v_med3_f32 v41, v41, v180, v163\n\t"
                "v_min_f32_e32 v34, %[cap], v34\n\t"
                "v_med3_f32 v42, v42, v180, v163\n\t"
                "v_min_f32_e32 v35, %[cap], v35\n\t"
                "v_med3_f32 v43, v43, v180, v163\n\t"
                "v_min_f32_e32 v36, %[cap], v36\n\t"
                "v_med3_f32 v44, v44, v180, v163\n\t"
                "v_min_f32_e32 v37, %[cap], v37\n\t"
                "v_med3_f32 v45, v45, v180, v163\n\t"
                "v_min_f32_e32 v38, %[cap], v38\n\t"
                "v_med3_f32 v46, v46, v180, v163\n\t"
                "v_min_f32_e32 v39, %[cap], v39\n\t"
                "v_med3_f32 v47, v47, v180, v163\n\t"
                "v_min_f32_e32 v48, %[cap], v48\n\t"
                "v_med3_f32 v56, v56, v180, v163\n\t"
                "v_min_f32_e32 v49, %[cap], v49\n\t"
                "v_med3_f32 v57, v57, v180, v163\n\t"
                "v_min_f32_e32 v50, %[cap], v50\n\t"
                "v_med3_f32 v58, v58, v180, v163\n\t"
                "v_min_f32_e32 v51, %[cap], v51\n\t"
                "v_med3_f32 v59, v59, v180, v163\n\t"
                "v_min_f32_e32 v52, %[cap], v52\n\t"
                "v_med3_f32 v60, v60, v180, v163\n\t"
                "v_min_f32_e32 v53, %[cap], v53\n\t"
                "v_med3_f32 v61, v61, v180, v163\n\t"
                "v_min_f32_e32 v54, %[cap], v54\n\t"
                "v_med3_f32 v62, v62, v180, v163\n\t"
                "v_min_f32_e32 v55, %[cap], v55\n\t"
                "v_med3_f32 v63, v63, v180, v163\n\t"
                "v_pk_mul_f32 v[40:41], v[32:33], v[40:41]\n\t"
                "v_pk_mul_f32 v[42:43], v[34:35], v[42:43]\n\t"
                "v_pk_mul_f32 v[44:45], v[36:37], v[44:45]\n\t"
                "v_pk_mul_f32 v[46:47], v[38:39], v[46:47]\n\t"
                "v_pk_mul_f32 v[56:57], v[48:49], v[56:57]\n\t"
                "v_pk_mul_f32 v[58:59], v[50:51], v[58:59]\n\t"
                "v_pk_mul_f32 v[60:61], v[52:53], v[60:61]\n\t"
                "v_pk_mul_f32 v[62:63], v[54:55], v[62:63]\n\t"
                "v_pk_mul_f32 v[32:33], v[160:161], v[32:33]\n\t"
                "v_pk_mul_f32 v[34:35], v[160:161], v[34:35]\n\t"
                "v_pk_mul_f32 v[36:37], v[160:161], v[36:37]\n\t"
                "v_pk_mul_f32 v[38:39], v[160:161], v[38:39]\n\t"
                "v_pk_mul_f32 v[48:49], v[160:161], v[48:49]\n\t"
                "v_pk_mul_f32 v[50:51], v[160:161], v[50:51]\n\t"
                "v_pk_mul_f32 v[52:53], v[160:161], v[52:53]\n\t"
                "v_pk_mul_f32 v[54:55], v[160:161], v[54:55]\n\t"
                "v_exp_f32_e32 v32, v32\n\t"
                "v_exp_f32_e32 v33, v33\n\t"
                "v_exp_f32_e32 v34, v34\n\t"
                "v_exp_f32_e32 v35, v35\n\t"
                "v_exp_f32_e32 v36, v36\n\t"
                "v_exp_f32_e32 v37, v37\n\t"
                "v_exp_f32_e32 v38, v38\n\t"
                "v_exp_f32_e32 v39, v39\n\t"
                "v_exp_f32_e32 v48, v48\n\t"
                "v_exp_f32_e32 v49, v49\n\t"
                "v_exp_f32_e32 v50, v50\n\t"
                "v_exp_f32_e32 v51, v51\n\t"
                "v_exp_f32_e32 v52, v52\n\t"
                "v_exp_f32_e32 v53, v53\n\t"
                "v_exp_f32_e32 v54, v54\n\t"
                "v_exp_f32_e32 v55, v55\n\t"
                "v_pk_add_f32 v[32:33], v[14:15], v[32:33]\n\t"
                "v_pk_add_f32 v[34:35], v[14:15], v[34:35]\n\t"
                "v_pk_add_f32 v[36:37], v[14:15], v[36:37]\n\t"
                "v_pk_add_f32 v[38:39], v[14:15], v[38:39]\n\t"
                "v_pk_add_f32 v[48:49], v[14:15], v[48:49]\n\t"
                "v_pk_add_f32 v[50:51], v[14:15], v[50:51]\n\t"
                "v_pk_add_f32 v[52:53], v[14:15], v[52:53]\n\t"
                "v_pk_add_f32 v[54:55], v[14:15], v[54:55]\n\t"
                "v_rcp_f32_e32 v32, v32\n\t"
                "v_rcp_f32_e32 v33, v33\n\t"
                "v_rcp_f32_e32 v34, v34\n\t"
                "v_rcp_f32_e32 v35, v35\n\t"
                "v_rcp_f32_e32 v36, v36\n\t"
                "v_rcp_f32_e32 v37, v37\n\t"
                "v_rcp_f32_e32 v38, v38\n\t"
                "v_rcp_f32_e32 v39, v39\n\t"
                "v_rcp_f32_e32 v48, v48\n\t"
                "v_rcp_f32_e32 v49, v49\n\t"
                "v_rcp_f32_e32 v50, v50\n\t"
                "v_rcp_f32_e32 v51, v51\n\t"
                "v_rcp_f32_e32 v52, v52\n\t"
                "v_rcp_f32_e32 v53, v53\n\t"
                "v_rcp_f32_e32 v54, v54\n\t"
                "v_rcp_f32_e32 v55, v55\n\t"
                "v_pk_mul_f32 v[32:33], v[40:41], v[32:33]\n\t"
                "v_pk_mul_f32 v[34:35], v[42:43], v[34:35]\n\t"
                "v_pk_mul_f32 v[36:37], v[44:45], v[36:37]\n\t"
                "v_pk_mul_f32 v[38:39], v[46:47], v[38:39]\n\t"
                "v_pk_mul_f32 v[48:49], v[56:57], v[48:49]\n\t"
                "v_pk_mul_f32 v[50:51], v[58:59], v[50:51]\n\t"
                "v_pk_mul_f32 v[52:53], v[60:61], v[52:53]\n\t"
                "v_pk_mul_f32 v[54:55], v[62:63], v[54:55]\n\t"
                "v_pk_mul_f32 v[64:65], v[64:65], v[144:145]\n\t"
                "v_pk_mul_f32 v[72:73], v[72:73], v[152:153]\n\t"
                "v_pk_mul_f32 v[66:67], v[66:67], v[148:149]\n\t"
                "v_pk_mul_f32 v[74:75], v[74:75], v[156:157]\n\t"
                "v_pk_mul_f32 v[68:69], v[68:69], v[146:147]\n\t"
                "v_pk_mul_f32 v[76:77], v[76:77], v[154:155]\n\t"
                "v_pk_mul_f32 v[70:71], v[70:71], v[150:151]\n\t"
                "v_pk_mul_f32 v[78:79], v[78:79], v[158:159]\n\t"
                "v_pk_mul_f32 v[80:81], v[80:81], v[144:145]\n\t"
                "v_pk_mul_f32 v[88:89], v[88:89], v[152:153]\n\t"
                "v_pk_mul_f32 v[82:83], v[82:83], v[148:149]\n\t"
                "v_pk_mul_f32 v[90:91], v[90:91], v[156:157]\n\t"
                "v_pk_mul_f32 v[84:85], v[84:85], v[146:147]\n\t"
                "v_pk_mul_f32 v[92:93], v[92:93], v[154:155]\n\t"
                "v_pk_mul_f32 v[86:87], v[86:87], v[150:151]\n\t"
                "v_pk_mul_f32 v[94:95], v[94:95], v[158:159]\n\t"
                "s_waitcnt lgkmcnt(0)\n\t"
                "v_mov_b32_e32 v25, v24\n\t"
                "v_mov_b32_e32 v27, v26\n\t"
                "v_pk_mul_f32 v[64:65], v[64:65], v[24:25]\n\t"
                "v_pk_mul_f32 v[72:73], v[72:73], v[24:25]\n\t"
                "v_pk_mul_f32 v[66:67], v[66:67], v[24:25]\n\t"
                "v_pk_mul_f32 v[74:75], v[74:75], v[24:25]\n\t"
                "v_pk_mul_f32 v[68:69], v[68:69], v[24:25]\n\t"
                "v_pk_mul_f32 v[76:77], v[76:77], v[24:25]\n\t"
                "v_pk_mul_f32 v[70:71], v[70:71], v[24:25]\n\t"
                "v_pk_mul_f32 v[78:79], v[78:79], v[24:25]\n\t"
                "v_pk_mul_f32 v[80:81], v[80:81], v[26:27]\n\t"
                "v_pk_mul_f32 v[88:89], v[88:89], v[26:27]\n\t"
                "v_pk_mul_f32 v[82:83], v[82:83], v[26:27]\n\t"
                "v_pk_mul_f32 v[90:91], v[90:91], v[26:27]\n\t"
                "v_pk_mul_f32 v[84:85], v[84:85], v[26:27]\n\t"
                "v_pk_mul_f32 v[92:93], v[92:93], v[26:27]\n\t"
                "v_pk_mul_f32 v[86:87], v[86:87], v[26:27]\n\t"
                "v_pk_mul_f32 v[94:95], v[94:95], v[26:27]\n\t"
                "v_min_f32_e32 v64, %[cap], v64\n\t"
                "v_med3_f32 v72, v72, v180, v163\n\t"
                "v_min_f32_e32 v65, %[cap], v65\n\t"
                "v_med3_f32 v73, v73, v180, v163\n\t"
                "v_min_f32_e32 v66, %[cap], v66\n\t"
                "v_med3_f32 v74, v74, v180, v163\n\t"
                "v_min_f32_e32 v67, %[cap], v67\n\t"
                "v_med3_f32 v75, v75, v180, v163\n\t"
                "v_min_f32_e32 v68, %[cap], v68\n\t"
                "v_med3_f32 v76, v76, v180, v163\n\t"
                "v_min_f32_e32 v69, %[cap], v69\n\t"
                "v_med3_f32 v77, v77, v180, v163\n\t"
                "v_min_f32_e32 v70, %[cap], v70\n\t"
                "v_med3_f32 v78, v78, v180, v163\n\t"
                "v_min_f32_e32 v71, %[cap], v71\n\t"
                "v_med3_f32 v79, v79, v180, v163\n\t"
                "v_min_f32_e32 v80, %[cap], v80\n\t"
                "v_med3_f32 v88, v88, v180, v163\n\t"
                "v_min_f32_e32 v81, %[cap], v81\n\t"
                "v_med3_f32 v89, v89, v180, v163\n\t"
                "v_min_f32_e32 v82, %[cap], v82\n\t"
                "v_med3_f32 v90, v90, v180, v163\n\t"
                "v_min_f32_e32 v83, %[cap], v83\n\t"
                "v_med3_f32 v91, v91, v180, v163\n\t"
                "v_min_f32_e32 v84, %[cap], v84\n\t"
                "v_med3_f32 v92, v92, v180, v163\n\t"
                "v_min_f32_e32 v85, %[cap], v85\n\t"
                "v_med3_f32 v93, v93, v180, v163\n\t"
                "v_min_f32_e32 v86, %[cap], v86\n\t"
                "v_med3_f32 v94, v94, v180, v163\n\t"
                "v_min_f32_e32 v87, %[cap], v87\n\t"
                "v_med3_f32 v95, v95, v180, v163\n\t"
                "v_pk_mul_f32 v[72:73], v[64:65], v[72:73]\n\t"
                "v_pk_mul_f32 v[74:75], v[66:67], v[74:75]\n\t"
                "v_pk_mul_f32 v[76:77], v[68:69], v[76:77]\n\t"
                "v_pk_mul_f32 v[78:79], v[70:71], v[78:79]\n\t"
                "v_pk_mul_f32 v[88:89], v[80:81], v[88:89]\n\t"
                "v_pk_mul_f32 v[90:91], v[82:83], v[90:91]\n\t"
                "v_pk_mul_f32 v[92:93], v[84:85], v[92:93]\n\t"
                "v_pk_mul_f32 v[94:95], v[86:87], v[94:95]\n\t"
                "v_pk_mul_f32 v[64:65], v[160:161], v[64:65]\n\t"
                "v_pk_mul_f32 v[66:67], v[160:161], v[66:67]\n\t"
                "v_pk_mul_f32 v[68:69], v[160:161], v[68:69]\n\t"
                "v_pk_mul_f32 v[70:71], v[160:161], v[70:71]\n\t"
                "v_pk_mul_f32 v[80:81], v[160:161], v[80:81]\n\t"
                "v_pk_mul_f32 v[82:83], v[160:161], v[82:83]\n\t"
                "v_pk_mul_f32 v[84:85], v[160:161], v[84:85]\n\t"
                "v_pk_mul_f32 v[86:87], v[160:161], v[86:87]\n\t"
                "v_exp_f32_e32 v64, v64\n\t"
                "v_exp_f32_e32 v65, v65\n\t"
                "v_exp_f32_e32 v66, v66\n\t"
                "v_exp_f32_e32 v67, v67\n\t"
                "v_exp_f32_e32 v68, v68\n\t"
                "v_exp_f32_e32 v69, v69\n\t"
                "v_exp_f32_e32 v70, v70\n\t"
                "v_exp_f32_e32 v71, v71\n\t"
                "v_exp_f32_e32 v80, v80\n\t"
                "v_exp_f32_e32 v81, v81\n\t"
                "v_exp_f32_e32 v82, v82\n\t"
                "v_exp_f32_e32 v83, v83\n\t"
                "v_exp_f32_e32 v84, v84\n\t"
                "v_exp_f32_e32 v85, v85\n\t"
                "v_exp_f32_e32 v86, v86\n\t"
                "v_exp_f32_e32 v87, v87\n\t"
                "v_pk_add_f32 v[64:65], v[14:15], v[64:65]\n\t"
                "v_pk_add_f32 v[66:67], v[14:15], v[66:67]\n\t"
                "v_pk_add_f32 v[68:69], v[14:15], v[68:69]\n\t"
                "v_pk_add_f32 v[70:71], v[14:15], v[70:71]\n\t"
                "v_pk_add_f32 v[80:81], v[14:15], v[80:81]\n\t"
                "v_pk_add_f32 v[82:83], v[14:15], v[82:83]\n\t"
                "v_pk_add_f32 v[84:85], v[14:15], v[84:85]\n\t"
                "v_pk_add_f32 v[86:87], v[14:15], v[86:87]\n\t"
                "v_rcp_f32_e32 v64, v64\n\t"
                "v_rcp_f32_e32 v65, v65\n\t"
                "v_rcp_f32_e32 v66, v66\n\t"
                "v_rcp_f32_e32 v67, v67\n\t"
                "v_rcp_f32_e32 v68, v68\n\t"
                "v_rcp_f32_e32 v69, v69\n\t"
                "v_rcp_f32_e32 v70, v70\n\t"
                "v_rcp_f32_e32 v71, v71\n\t"
                "v_rcp_f32_e32 v80, v80\n\t"
                "v_rcp_f32_e32 v81, v81\n\t"
                "v_rcp_f32_e32 v82, v82\n\t"
                "v_rcp_f32_e32 v83, v83\n\t"
                "v_rcp_f32_e32 v84, v84\n\t"
                "v_rcp_f32_e32 v85, v85\n\t"
                "v_rcp_f32_e32 v86, v86\n\t"
                "v_rcp_f32_e32 v87, v87\n\t"
                "v_pk_mul_f32 v[64:65], v[72:73], v[64:65]\n\t"
                "v_pk_mul_f32 v[66:67], v[74:75], v[66:67]\n\t"
                "v_pk_mul_f32 v[68:69], v[76:77], v[68:69]\n\t"
                "v_pk_mul_f32 v[70:71], v[78:79], v[70:71]\n\t"
                "v_pk_mul_f32 v[80:81], v[88:89], v[80:81]\n\t"
                "v_pk_mul_f32 v[82:83], v[90:91], v[82:83]\n\t"
                "v_pk_mul_f32 v[84:85], v[92:93], v[84:85]\n\t"
                "v_pk_mul_f32 v[86:87], v[94:95], v[86:87]\n\t"
                "v_pk_mul_f32 v[96:97], v[96:97], v[144:145]\n\t"
                "v_pk_mul_f32 v[104:105], v[104:105], v[152:153]\n\t"
                "v_pk_mul_f32 v[98:99], v[98:99], v[148:149]\n\t"
                "v_pk_mul_f32 v[106:107], v[106:107], v[156:157]\n\t"
                "v_pk_mul_f32 v[100:101], v[100:101], v[146:147]\n\t"
                "v_pk_mul_f32 v[108:109], v[108:109], v[154:155]\n\t"
                "v_pk_mul_f32 v[102:103], v[102:103], v[150:151]\n\t"
                "v_pk_mul_f32 v[110:111], v[110:111], v[158:159]\n\t"
                "v_pk_mul_f32 v[112:113], v[112:113], v[144:145]\n\t"
                "v_pk_mul_f32 v[120:121], v[120:121], v[152:153]\n\t"
                "v_pk_mul_f32 v[114:115], v[114:115], v[148:149]\n\t"
                "v_pk_mul_f32 v[122:123], v[122:123], v[156:157]\n\t"
                "v_pk_mul_f32 v[116:117], v[116:117], v[146:147]\n\t"
                "v_pk_mul_f32 v[124:125], v[124:125], v[154:155]\n\t"
                "v_pk_mul_f32 v[118:119], v[118:119], v[150:151]\n\t"
                "v_pk_mul_f32 v[126:127], v[126:127], v[158:159]\n\t"
                "v_mov_b32_e32 v29, v28\n\t"
                "v_mov_b32_e32 v31, v30\n\t"
                "v_pk_mul_f32 v[96:97], v[96:97], v[28:29]\n\t"
                "v_pk_mul_f32 v[104:105], v[104:105], v[28:29]\n\t"
                "v_pk_mul_f32 v[98:99], v[98:99], v[28:29]\n\t"
                "v_pk_mul_f32 v[106:107], v[106:107], v[28:29]\n\t"
                "v_pk_mul_f32 v[100:101], v[100:101], v[28:29]\n\t"
                "v_pk_mul_f32 v[108:109], v[108:109], v[28:29]\n\t"
                "v_pk_mul_f32 v[102:103], v[102:103], v[28:29]\n\t"
                "v_pk_mul_f32 v[110:111], v[110:111], v[28:29]\n\t"
                "v_pk_mul_f32 v[112:113], v[112:113], v[30:31]\n\t"
                "v_pk_mul_f32 v[120:121], v[120:121], v[30:31]\n\t"
                "v_pk_mul_f32 v[114:115], v[114:115], v[30:31]\n\t"
                "v_pk_mul_f32 v[122:123], v[122:123], v[30:31]\n\t"
                "v_pk_mul_f32 v[116:117], v[116:117], v[30:31]\n\t"
                "v_pk_mul_f32 v[124:125], v[124:125], v[30:31]\n\t"
                "v_pk_mul_f32 v[118:119], v[118:119], v[30:31]\n\t"
                "v_pk_mul_f32 v[126:127], v[126:127], v[30:31]\n\t"
                "v_min_f32_e32 v96, %[cap], v96\n\t"
                "v_med3_f32 v104, v104, v180, v163\n\t"
                "v_min_f32_e32 v97, %[cap], v97\n\t"
                "v_med3_f32 v105, v105, v180, v163\n\t"
                "v_min_f32_e32 v98, %[cap], v98\n\t"
                "v_med3_f32 v106, v106, v180, v163\n\t"
                "v_min_f32_e32 v99, %[cap], v99\n\t"
                "v_med3_f32 v107, v107, v180, v163\n\t"
                "v_min_f32_e32 v100, %[cap], v100\n\t"
                "v_med3_f32 v108, v108, v180, v163\n\t"
                "v_min_f32_e32 v101, %[cap], v101\n\t"
                "v_med3_f32 v109, v109, v180, v163\n\t"
                "v_min_f32_e32 v102, %[cap], v102\n\t"
                "v_med3_f32 v110, v110, v180, v163\n\t"
                "v_min_f32_e32 v103, %[cap], v103\n\t"
                "v_med3_f32 v111, v111, v180, v163\n\t"
                "v_min_f32_e32 v112, %[cap], v112\n\t"
                "v_med3_f32 v120, v120, v180, v163\n\t"
                "v_min_f32_e32 v113, %[cap], v113\n\t"
                "v_med3_f32 v121, v121, v180, v163\n\t"
                "v_min_f32_e32 v114, %[cap], v114\n\t"
                "v_med3_f32 v122, v122, v180, v163\n\t"
                "v_min_f32_e32 v115, %[cap], v115\n\t"
                "v_med3_f32 v123, v123, v180, v163\n\t"
                "v_min_f32_e32 v116, %[cap], v116\n\t"
                "v_med3_f32 v124, v124, v180, v163\n\t"
                "v_min_f32_e32 v117, %[cap], v117\n\t"
                "v_med3_f32 v125, v125, v180, v163\n\t"
                "v_min_f32_e32 v118, %[cap], v118\n\t"
                "v_med3_f32 v126, v126, v180, v163\n\t"
                "v_min_f32_e32 v119, %[cap], v119\n\t"
                "v_med3_f32 v127, v127, v180, v163\n\t"
                "v_pk_mul_f32 v[104:105], v[96:97], v[104:105]\n\t"
                "v_pk_mul_f32 v[106:107], v[98:99], v[106:107]\n\t"
                "v_pk_mul_f32 v[108:109], v[100:101], v[108:109]\n\t"
                "v_pk_mul_f32 v[110:111], v[102:103], v[110:111]\n\t"
                "v_pk_mul_f32 v[120:121], v[112:113], v[120:121]\n\t"
                "v_pk_mul_f32 v[122:123], v[114:115], v[122:123]\n\t"
                "v_pk_mul_f32 v[124:125], v[116:117], v[124:125]\n\t"
                "v_pk_mul_f32 v[126:127], v[118:119], v[126:127]\n\t"
                "v_pk_mul_f32 v[96:97], v[160:161], v[96:97]\n\t"
                "v_pk_mul_f32 v[98:99], v[160:161], v[98:99]\n\t"
                "v_pk_mul_f32 v[100:101], v[160:161], v[100:101]\n\t"
                "v_pk_mul_f32 v[102:103], v[160:161], v[102:103]\n\t"
                "v_pk_mul_f32 v[112:113], v[160:161], v[112:113]\n\t"
                "v_pk_mul_f32 v[114:115], v[160:161], v[114:115]\n\t"
                "v_pk_mul_f32 v[116:117], v[160:161], v[116:117]\n\t"
                "v_pk_mul_f32 v[118:119], v[160:161], v[118:119]\n\t"
                "v_exp_f32_e32 v96, v96\n\t"
                "v_exp_f32_e32 v97, v97\n\t"
                "v_exp_f32_e32 v98, v98\n\t"
                "v_exp_f32_e32 v99, v99\n\t"
                "v_exp_f32_e32 v100, v100\n\t"
                "v_exp_f32_e32 v101, v101\n\t"
                "v_exp_f32_e32 v102, v102\n\t"
                "v_exp_f32_e32 v103, v103\n\t"
                "v_exp_f32_e32 v112, v112\n\t"
                "v_exp_f32_e32 v113, v113\n\t"
                "v_exp_f32_e32 v114, v114\n\t"
                "v_exp_f32_e32 v115, v115\n\t"
                "v_exp_f32_e32 v116, v116\n\t"
                "v_exp_f32_e32 v117, v117\n\t"
                "v_exp_f32_e32 v118, v118\n\t"
                "v_exp_f32_e32 v119, v119\n\t"
                "v_pk_add_f32 v[96:97], v[14:15], v[96:97]\n\t"
                "v_pk_add_f32 v[98:99], v[14:15], v[98:99]\n\t"
                "v_pk_add_f32 v[100:101], v[14:15], v[100:101]\n\t"
                "v_pk_add_f32 v[102:103], v[14:15], v[102:103]\n\t"
                "v_pk_add_f32 v[112:113], v[14:15], v[112:113]\n\t"
                "v_pk_add_f32 v[114:115], v[14:15], v[114:115]\n\t"
                "v_pk_add_f32 v[116:117], v[14:15], v[116:117]\n\t"
                "v_pk_add_f32 v[118:119], v[14:15], v[118:119]\n\t"
                "v_rcp_f32_e32 v96, v96\n\t"
                "v_rcp_f32_e32 v97, v97\n\t"
                "v_rcp_f32_e32 v98, v98\n\t"
                "v_rcp_f32_e32 v99, v99\n\t"
                "v_rcp_f32_e32 v100, v100\n\t"
                "v_rcp_f32_e32 v101, v101\n\t"
                "v_rcp_f32_e32 v102, v102\n\t"
                "v_rcp_f32_e32 v103, v103\n\t"
                "v_rcp_f32_e32 v112, v112\n\t"
                "v_rcp_f32_e32 v113, v113\n\t"
                "v_rcp_f32_e32 v114, v114\n\t"
                "v_rcp_f32_e32 v115, v115\n\t"
                "v_rcp_f32_e32 v116, v116\n\t"
                "v_rcp_f32_e32 v117, v117\n\t"
                "v_rcp_f32_e32 v118, v118\n\t"
                "v_rcp_f32_e32 v119, v119\n\t"
                "v_pk_mul_f32 v[96:97], v[104:105], v[96:97]\n\t"
                "v_pk_mul_f32 v[98:99], v[106:107], v[98:99]\n\t"
                "v_pk_mul_f32 v[100:101], v[108:109], v[100:101]\n\t"
                "v_pk_mul_f32 v[102:103], v[110:111], v[102:103]\n\t"
                "v_pk_mul_f32 v[112:113], v[120:121], v[112:113]\n\t"
                "v_pk_mul_f32 v[114:115], v[122:123], v[114:115]\n\t"
                "v_pk_mul_f32 v[116:117], v[124:125], v[116:117]\n\t"
                "v_pk_mul_f32 v[118:119], v[126:127], v[118:119]\n\t"
                "v_mov_b32_e32 v8, v166\n\t"
                "v_pk_mul_f32 v[128:129], v[128:129], v[144:145]\n\t"
                "v_pk_mul_f32 v[136:137], v[136:137], v[152:153]\n\t"
                "v_pk_mul_f32 v[130:131], v[130:131], v[148:149]\n\t"
                "v_pk_mul_f32 v[138:139], v[138:139], v[156:157]\n\t"
                "v_pk_mul_f32 v[132:133], v[132:133], v[146:147]\n\t"
                "v_pk_mul_f32 v[140:141], v[140:141], v[154:155]\n\t"
                "v_pk_mul_f32 v[134:135], v[134:135], v[150:151]\n\t"
                "v_pk_mul_f32 v[142:143], v[142:143], v[158:159]\n\t"
                "v_mov_b32_e32 v9, v8\n\t"
                "v_pk_mul_f32 v[128:129], v[128:129], v[8:9]\n\t"
                "v_pk_mul_f32 v[136:137], v[136:137], v[8:9]\n\t"
                "v_pk_mul_f32 v[130:131], v[130:131], v[8:9]\n\t"
                "v_pk_mul_f32 v[138:139], v[138:139], v[8:9]\n\t"
                "v_pk_mul_f32 v[132:133], v[132:133], v[8:9]\n\t"
                "v_pk_mul_f32 v[140:141], v[140:141], v[8:9]\n\t"
                "v_pk_mul_f32 v[134:135], v[134:135], v[8:9]\n\t"
                "v_pk_mul_f32 v[142:143], v[142:143], v[8:9]\n\t"
                "v_min_f32_e32 v128, %[cap], v128\n\t"
                "v_med3_f32 v136, v136, v180, v163\n\t"
                "v_min_f32_e32 v129, %[cap], v129\n\t"
                "v_med3_f32 v137, v137, v180, v163\n\t"
                "v_min_f32_e32 v130, %[cap], v130\n\t"
                "v_med3_f32 v138, v138, v180, v163\n\t"
                "v_min_f32_e32 v131, %[cap], v131\n\t"
                "v_med3_f32 v139, v139, v180, v163\n\t"
                "v_min_f32_e32 v132, %[cap], v132\n\t"
                "v_med3_f32 v140, v140, v180, v163\n\t"
                "v_min_f32_e32 v133, %[cap], v133\n\t"
                "v_med3_f32 v141, v141, v180, v163\n\t"
                "v_min_f32_e32 v134, %[cap], v134\n\t"
                "v_med3_f32 v142, v142, v180, v163\n\t"
                "v_min_f32_e32 v135, %[cap], v135\n\t"
                "v_med3_f32 v143, v143, v180, v163\n\t"
                "v_pk_mul_f32 v[136:137], v[128:129], v[136:137]\n\t"
                "v_pk_mul_f32 v[138:139], v[130:131], v[138:139]\n\t"
                "v_pk_mul_f32 v[140:141], v[132:133], v[140:141]\n\t"
                "v_pk_mul_f32 v[142:143], v[134:135], v[142:143]\n\t"
                "v_pk_mul_f32 v[128:129], v[160:161], v[128:129]\n\t"
                "v_pk_mul_f32 v[130:131], v[160:161], v[130:131]\n\t"
                "v_pk_mul_f32 v[132:133], v[160:161], v[132:133]\n\t"
                "v_pk_mul_f32 v[134:135], v[160:161], v[134:135]\n\t"
                "v_exp_f32_e32 v128, v128\n\t"
                "v_exp_f32_e32 v129, v129\n\t"
                "v_exp_f32_e32 v130, v130\n\t"
                "v_exp_f32_e32 v131, v131\n\t"
                "v_exp_f32_e32 v132, v132\n\t"
                "v_exp_f32_e32 v133, v133\n\t"
                "v_exp_f32_e32 v134, v134\n\t"
                "v_exp_f32_e32 v135, v135\n\t"
                "v_pk_add_f32 v[128:129], v[14:15], v[128:129]\n\t"
                "v_pk_add_f32 v[130:131], v[14:15], v[130:131]\n\t"
                "v_pk_add_f32 v[132:133], v[14:15], v[132:133]\n\t"
                "v_pk_add_f32 v[134:135], v[14:15], v[134:135]\n\t"
                "v_rcp_f32_e32 v128, v128\n\t"
                "v_rcp_f32_e32 v129, v129\n\t"
                "v_rcp_f32_e32 v130, v130\n\t"
                "v_rcp_f32_e32 v131, v131\n\t"
                "v_rcp_f32_e32 v132, v132\n\t"
                "v_rcp_f32_e32 v133, v133\n\t"
                "v_rcp_f32_e32 v134, v134\n\t"
                "v_rcp_f32_e32 v135, v135\n\t"
                "v_pk_mul_f32 v[128:129], v[136:137], v[128:129]\n\t"
                "v_pk_mul_f32 v[130:131], v[138:139], v[130:131]\n\t"
                "v_pk_mul_f32 v[132:133], v[140:141], v[132:133]\n\t"
                "v_pk_mul_f32 v[134:135], v[142:143], v[134:135]\n\t"
                : "={v[0:7]}"(gate0), "={v[16:23]}"(gate1), "={v[32:39]}"(gate2), "={v[48:55]}"(gate3), "={v[64:71]}"(gate4), "={v[80:87]}"(gate5), "={v[96:103]}"(gate6), "={v[112:119]}"(gate7), "={v[128:135]}"(gate8)
                : [weight_cache] "i"(int(kCache)), [role] "s"(__builtin_amdgcn_readfirstlane(uint32_t(w < 4u))),
                  [addr] "s"(addr), [base] "s"(base), [ctrl] "s"(ctrl), [wave] "s"(w),
                  [d0] "s"(d0), [d1] "s"(d1), [bres] "s"(p.b_resource),
                  [iq] "s"(iq), [wq] "s"(wq), [cap] "s"(cap), [last] "s"(last), [boost] "s"(boost)
                : "memory","scc","vcc","m0","s40", "s41", "s42", "s43", "s44", "s45", "s46", "s47", "s48", "s49", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v56", "v57", "v58", "v59", "v60", "v61", "v62", "v63", "v72", "v73", "v74", "v75", "v76", "v77", "v78", "v79", "v88", "v89", "v90", "v91", "v92", "v93", "v94", "v95", "v104", "v105", "v106", "v107", "v108", "v109", "v110", "v111", "v120", "v121", "v122", "v123", "v124", "v125", "v126", "v127", "v136", "v137", "v138", "v139", "v140", "v141", "v142", "v143", "v144", "v145", "v146", "v147", "v148", "v149", "v150", "v151", "v152", "v153", "v154", "v155", "v156", "v157", "v158", "v159", "v160", "v161", "v162", "v163", "v164", "v165", "v166", "v167", "v168", "v169", "v170", "v171", "v172", "v173", "v174", "v175", "v176", "v177", "v178", "v179", "v180", "v181", "v182", "v183", "v184", "v185", "v186", "v187", "v189", "v190");
        c[0][0] = {gate0[0], gate0[1], gate0[2], gate0[3]};
        c[0][1] = {gate0[4], gate0[5], gate0[6], gate0[7]};
        c[0][2] = {gate1[0], gate1[1], gate1[2], gate1[3]};
        c[0][3] = {gate1[4], gate1[5], gate1[6], gate1[7]};
        c[0][4] = {gate2[0], gate2[1], gate2[2], gate2[3]};
        c[0][5] = {gate2[4], gate2[5], gate2[6], gate2[7]};
        c[0][6] = {gate3[0], gate3[1], gate3[2], gate3[3]};
        c[0][7] = {gate3[4], gate3[5], gate3[6], gate3[7]};
        c[0][8] = {gate4[0], gate4[1], gate4[2], gate4[3]};
        c[0][9] = {gate4[4], gate4[5], gate4[6], gate4[7]};
        c[0][10] = {gate5[0], gate5[1], gate5[2], gate5[3]};
        c[0][11] = {gate5[4], gate5[5], gate5[6], gate5[7]};
        c[0][12] = {gate6[0], gate6[1], gate6[2], gate6[3]};
        c[0][13] = {gate6[4], gate6[5], gate6[6], gate6[7]};
        c[0][14] = {gate7[0], gate7[1], gate7[2], gate7[3]};
        c[0][15] = {gate7[4], gate7[5], gate7[6], gate7[7]};
        c[0][16] = {gate8[0], gate8[1], gate8[2], gate8[3]};
        c[0][17] = {gate8[4], gate8[5], gate8[6], gate8[7]};
    }
#endif
}
#endif

// M144 L2, waves 4..7. Decode B with VALU while rotating the nine
// M16 panels through three A slots. The caller handles rescaling
// at G256 boundaries and the final K64 without a prefetch.
#define DG_W8_M144_L2_K64(NEXT, OFF0, OFF1, OFF2, OFF3, OFF4, OFF5, OFF6, OFF7, OFF8) \
    DG_W8_READ_A(v[168:171], OFF0) \
    DG_W8_READ_A(v[172:175], OFF1) \
    DG_W8_READ_A(v[176:179], OFF2) \
    "s_waitcnt vmcnt(0)\n\t" \
    "s_cmp_ge_u32 %[wave], 5\n\t" \
    "s_cbranch_scc1 1f\n\t" \
    "s_nop 0\n\t" \
    "matrix_load_64x32_b8 s[40:43], %[" #NEXT "], moffset:0 t lds\n\t" \
    "s_add_u32 s40, s40, 64\n\t" \
    "s_addc_u32 s41, s41, 0\n\t" \
    "1:\n\t" \
    DG_W8_UNPACK(v150, v151, v163) \
    DG_W8_UNPACK(v148, v149, v161) \
    DG_W8_UNPACK(v146, v147, v162) \
    DG_W8_UNPACK(v144, v145, v160) \
    DG_W8_UNPACK(v158, v159, v167) \
    DG_W8_UNPACK(v156, v157, v165) \
    DG_W8_UNPACK(v154, v155, v166) \
    DG_W8_UNPACK(v152, v153, v164) \
    "s_add_u32 s45, s45, 163840\n\t" \
    "s_add_u32 s46, s45, 1024\n\t" \
    "buffer_load_dwordx4 v[160:163], off, %[bres], s45\n\t" \
    "buffer_load_dwordx4 v[164:167], off, %[bres], s46\n\t" \
    "s_waitcnt lgkmcnt(2)\n\t" \
    DG_W8_ROW(0, v[168:169], v[170:171], 144, " lit lts") \
    DG_W8_READ_A(v[168:171], OFF3) \
    "s_waitcnt lgkmcnt(2)\n\t" \
    DG_W8_ROW(1, v[172:173], v[174:175], 144, " lit lts") \
    DG_W8_READ_A(v[172:175], OFF4) \
    "s_waitcnt lgkmcnt(2)\n\t" \
    DG_W8_ROW(2, v[176:177], v[178:179], 144, " lit lts") \
    DG_W8_READ_A(v[176:179], OFF5) \
    "s_waitcnt lgkmcnt(2)\n\t" \
    DG_W8_ROW(3, v[168:169], v[170:171], 144, " lit lts") \
    DG_W8_READ_A(v[168:171], OFF6) \
    "s_waitcnt lgkmcnt(2)\n\t" \
    DG_W8_ROW(4, v[172:173], v[174:175], 144, " lit lts") \
    DG_W8_READ_A(v[172:175], OFF7) \
    "s_waitcnt lgkmcnt(2)\n\t" \
    DG_W8_ROW(5, v[176:177], v[178:179], 144, " lit lts") \
    DG_W8_READ_A(v[176:179], OFF8) \
    "s_waitcnt lgkmcnt(2)\n\t" \
    DG_W8_ROW(6, v[168:169], v[170:171], 144, " lit lts") \
    "s_waitcnt lgkmcnt(1)\n\t" \
    DG_W8_ROW(7, v[172:173], v[174:175], 144, " lit lts") \
    "s_setprio 0\n\t" \
    "s_waitcnt lgkmcnt(0)\n\t" \
    DG_W8_ROW(8, v[176:177], v[178:179], 144, " lit lts")
#define DG_W8_M144_L2_EVEN DG_W8_M144_L2_K64(d1, 0, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192)
#define DG_W8_M144_L2_ODD DG_W8_M144_L2_K64(d0, 10240, 11264, 12288, 13312, 14336, 15360, 16384, 17408, 18432)

// M128, waves 0..3. Consume B128 while unpacking the next K64
// into B144. After panel 3 reads the last packed operand, issue
// both weight loads together. The final even step skips this refill.
#define DG_W8_M128_EVEN(FMT, K_STEP, N_STEP, SRC, PANEL) \
    DG_W8_READ_A(v[160:163], 0) \
    DG_W8_READ_A(v[164:167], 1024) \
    "s_waitcnt vmcnt(1)\n\t" \
    "s_nop 0\n\t" \
    "matrix_load_64x32_b8 s[40:43], %[d1], moffset:0 t lds\n\t" \
    "s_add_u32 s40, s40, 64\n\t" \
    "s_addc_u32 s41, s41, 0\n\t" \
    "v_bfrev_b32 v145, v168\n\t" \
    "v_bfrev_b32 v149, v169\n\t" \
    "v_bfrev_b32 v147, v170\n\t" \
    "v_bfrev_b32 v151, v171\n\t" \
    "s_waitcnt lgkmcnt(1)\n\t" \
    DG_W8_ROW_FROM(0, v[160:161], v[162:163], 128, FMT, DG_W8_MASK128(v144, v168), DG_W8_MASK128(v148, v169), SRC) \
    DG_W8_READ_A(v[160:163], 2048) \
    "s_waitcnt lgkmcnt(3)\n\t" \
    DG_W8_ROW_FROM(1, v[164:165], v[166:167], 128, FMT, DG_W8_MASK128(v146, v170), DG_W8_MASK128(v150, v171), SRC) \
    DG_W8_READ_A(v[164:167], 3072) \
    "s_waitcnt vmcnt(1)\n\t" \
    "v_bfrev_b32 v153, v172\n\t" \
    "v_bfrev_b32 v157, v173\n\t" \
    "v_bfrev_b32 v155, v174\n\t" \
    "v_bfrev_b32 v159, v175\n\t" \
    "s_waitcnt lgkmcnt(3)\n\t" \
    DG_W8_ROW_FROM(2, v[160:161], v[162:163], 128, FMT, DG_W8_MASK128(v152, v172), DG_W8_MASK128(v156, v173), SRC) \
    DG_W8_READ_A(v[160:163], 4096) \
    "s_waitcnt lgkmcnt(3)\n\t" \
    DG_W8_LOW(DG_W8_C3, v[164:165], DG_W8_B128_LO, FMT, DG_W8_MASK128(v154, v174), SRC) \
    DG_W8_MMAC(v[48:51], v[166:167], v[132:133], FMT) \
    DG_W8_MMAC(v[52:55], v[166:167], v[134:135], FMT) \
    DG_W8_MASK128(v158, v175) \
    "s_cmp_eq_u32 s44, 2\n\t" \
    "s_cbranch_scc1 5f\n\t" \
    "s_add_u32 s45, s45, " #K_STEP "\n\t" \
    DG_W8_B_HI_ADD_##N_STEP \
    "buffer_load_dwordx4 v[168:171], off, %[bres], s45\n\t" \
    "buffer_load_dwordx4 v[172:175], off, %[bres], " DG_W8_B_HI_ADDR_##N_STEP "\n\t" \
    "5:\n\t" \
    DG_W8_MMAC(v[56:59], v[166:167], v[140:141], FMT) \
    DG_W8_MMAC(v[60:63], v[166:167], v[142:143], FMT) \
    DG_W8_READ_A(v[164:167], 5120) \
    "s_waitcnt lgkmcnt(3)\n\t" \
    DG_W8_ROW_FROM(4, v[160:161], v[162:163], 128, FMT, DG_W8_MASK128(v145, v145), DG_W8_MASK128(v149, v149), SRC) \
    DG_W8_READ_A(v[160:163], 6144) \
    "s_waitcnt lgkmcnt(3)\n\t" \
    DG_W8_ROW_FROM(5, v[164:165], v[166:167], 128, FMT, DG_W8_MASK128(v147, v147), DG_W8_MASK128(v151, v151), SRC) \
    DG_W8_READ_A(v[164:167], 7168) \
    "s_waitcnt lgkmcnt(3)\n\t" \
    PANEL(6, v[160:161], v[162:163], 128, FMT, DG_W8_MASK128(v153, v153), DG_W8_MASK128(v157, v157), SRC) \
    "s_setprio 0\n\t" \
    "s_waitcnt lgkmcnt(2)\n\t" \
    PANEL(7, v[164:165], v[166:167], 128, FMT, DG_W8_MASK128(v155, v155), DG_W8_MASK128(v159, v159), SRC)

// Odd K64 steps consume B144 and refill B128. The caller owns the CTA barrier.
#define DG_W8_M128_ODD(FMT, K_STEP, N_STEP) \
    DG_W8_READ_A(v[160:163], 8192) \
    DG_W8_READ_A(v[164:167], 9216) \
    "s_waitcnt vmcnt(1)\n\t" \
    "s_nop 0\n\t" \
    "matrix_load_64x32_b8 s[40:43], %[d0], moffset:0 t lds\n\t" \
    "s_add_u32 s40, s40, 64\n\t" \
    "s_addc_u32 s41, s41, 0\n\t" \
    "v_bfrev_b32 v129, v168\n\t" \
    "v_bfrev_b32 v133, v169\n\t" \
    "v_bfrev_b32 v131, v170\n\t" \
    "v_bfrev_b32 v135, v171\n\t" \
    "s_waitcnt lgkmcnt(1)\n\t" \
    DG_W8_ROW_MASK(0, v[160:161], v[162:163], 144, FMT, DG_W8_MASK128(v128, v168), DG_W8_MASK128(v132, v169)) \
    DG_W8_READ_A(v[160:163], 10240) \
    "s_waitcnt lgkmcnt(3)\n\t" \
    DG_W8_ROW_MASK(1, v[164:165], v[166:167], 144, FMT, DG_W8_MASK128(v130, v170), DG_W8_MASK128(v134, v171)) \
    DG_W8_READ_A(v[164:167], 11264) \
    "s_waitcnt vmcnt(1)\n\t" \
    "v_bfrev_b32 v137, v172\n\t" \
    "v_bfrev_b32 v141, v173\n\t" \
    "v_bfrev_b32 v139, v174\n\t" \
    "v_bfrev_b32 v143, v175\n\t" \
    "s_waitcnt lgkmcnt(3)\n\t" \
    DG_W8_ROW_MASK(2, v[160:161], v[162:163], 144, FMT, DG_W8_MASK128(v136, v172), DG_W8_MASK128(v140, v173)) \
    DG_W8_READ_A(v[160:163], 12288) \
    "s_waitcnt lgkmcnt(3)\n\t" \
    DG_W8_K32(DG_W8_C3, v[164:165], DG_W8_B144_LO, FMT, DG_W8_MASK128(v138, v174)) \
    DG_W8_MMAC(v[48:51], v[166:167], v[148:149], FMT) \
    DG_W8_MMAC(v[52:55], v[166:167], v[150:151], FMT) \
    DG_W8_MASK128(v142, v175) \
    "s_add_u32 s45, s45, " #K_STEP "\n\t" \
    DG_W8_B_HI_ADD_##N_STEP \
    "buffer_load_dwordx4 v[168:171], off, %[bres], s45\n\t" \
    "buffer_load_dwordx4 v[172:175], off, %[bres], " DG_W8_B_HI_ADDR_##N_STEP "\n\t" \
    DG_W8_MMAC(v[56:59], v[166:167], v[156:157], FMT) \
    DG_W8_MMAC(v[60:63], v[166:167], v[158:159], FMT) \
    DG_W8_READ_A(v[164:167], 13312) \
    "s_waitcnt lgkmcnt(3)\n\t" \
    DG_W8_ROW_MASK(4, v[160:161], v[162:163], 144, FMT, DG_W8_MASK128(v129, v129), DG_W8_MASK128(v133, v133)) \
    DG_W8_READ_A(v[160:163], 14336) \
    "s_waitcnt lgkmcnt(3)\n\t" \
    DG_W8_ROW_MASK(5, v[164:165], v[166:167], 144, FMT, DG_W8_MASK128(v131, v131), DG_W8_MASK128(v135, v135)) \
    DG_W8_READ_A(v[164:167], 15360) \
    "s_waitcnt lgkmcnt(3)\n\t" \
    DG_W8_M128_ACTIVE_PANEL(6, v[160:161], v[162:163], 144, FMT, DG_W8_MASK128(v137, v137), DG_W8_MASK128(v141, v141), DG_W8_ACC) \
    "s_setprio 0\n\t" \
    "s_waitcnt lgkmcnt(2)\n\t" \
    DG_W8_M128_ACTIVE_PANEL(7, v[164:165], v[166:167], 144, FMT, DG_W8_MASK128(v139, v139), DG_W8_MASK128(v143, v143), DG_W8_ACC)

// The last K64 consumes B144 without any speculative prefetch.
#define DG_W8_M128_TAIL(FMT) \
    DG_W8_READ_A(v[160:163], 8192) \
    DG_W8_READ_A(v[164:167], 9216) \
    "s_waitcnt lgkmcnt(1)\n\t" \
    DG_W8_ROW(0, v[160:161], v[162:163], 144, FMT) \
    DG_W8_READ_A(v[160:163], 10240) \
    "s_waitcnt lgkmcnt(1)\n\t" \
    DG_W8_ROW(1, v[164:165], v[166:167], 144, FMT) \
    DG_W8_READ_A(v[164:167], 11264) \
    "s_waitcnt lgkmcnt(1)\n\t" \
    DG_W8_ROW(2, v[160:161], v[162:163], 144, FMT) \
    DG_W8_READ_A(v[160:163], 12288) \
    "s_waitcnt lgkmcnt(1)\n\t" \
    DG_W8_ROW(3, v[164:165], v[166:167], 144, FMT) \
    DG_W8_READ_A(v[164:167], 13312) \
    "s_waitcnt lgkmcnt(1)\n\t" \
    DG_W8_ROW(4, v[160:161], v[162:163], 144, FMT) \
    DG_W8_READ_A(v[160:163], 14336) \
    "s_waitcnt lgkmcnt(1)\n\t" \
    DG_W8_ROW(5, v[164:165], v[166:167], 144, FMT) \
    DG_W8_READ_A(v[164:167], 15360) \
    "s_waitcnt lgkmcnt(1)\n\t" \
    DG_W8_ROW(6, v[160:161], v[162:163], 144, FMT) \
    "s_setprio 0\n\t" \
    "s_waitcnt lgkmcnt(0)\n\t" \
    DG_W8_ROW(7, v[164:165], v[166:167], 144, FMT)

template <int K, int FullN, int M16Tiles, bool Groupwise, typename Tile,
          bool kTuneV41, bool kCache>
__device__ __forceinline__ void gemm(
    const int8_t* input, const int8_t* weight, char* lds, int valid_m,
    const float* ratios, wfp4a8_acc_t (&c)[2][2 * M16Tiles]) {
    constexpr PrefillVariant kVariant = Tile::kVariant;
    // FP8 and INT8 share the same GEMM schedule and accumulator layout.
    constexpr auto kCombine = Tile::kCombineType;
    static_assert(!kTuneV41 || kCombine != CombineType::Bf16);
    static_assert(M16Tiles > 0 && M16Tiles <= 10);
    uint32_t local_tid = threadIdx.x;
    if constexpr (uses_matrix(kVariant) && M16Tiles != 8)
        asm volatile("" : "+v"(local_tid) :: "memory");
    const uint32_t tid = uses_matrix(kVariant) ? local_tid & 511u : local_tid;
    const uint32_t lane = tid & 63u;
    const uint32_t row = lane & 15u;
    const uint32_t k_group = lane >> 4;
    const uint32_t a_row = tid >> 2;
    constexpr bool kK8Tail = kCombine != CombineType::Bf16 && !Groupwise && M16Tiles <= 5 && kMatrixLayout<kVariant, false>;
    const uint32_t a_col = ((tid & 3u) ^ ((a_row >> 1) & (kK8Tail ? 1u : 3u))) << 4;
    const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(tid >> 6));
    const uint32_t lds_base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(lds));
    const uint32_t staged_ninth_row = a_row + kM < valid_m ? a_row + kM : valid_m - 1;
    const uint32_t ninth_row = (kM + row < valid_m) ? kM + row : valid_m - 1;
    Addresses p{
        wfp4a8_a_resource(reinterpret_cast<const char*>(input), K, valid_m),
        wfp4a8_b_resource(reinterpret_cast<const char*>(weight)),
        (a_row < valid_m ? a_row : valid_m - 1) * K + a_col,
        staged_ninth_row * K + a_col,
        (k_group << 8) + (row << 4),
        lds_base + (static_cast<uint32_t>(wave) << 10),
        lds_base + (row << 6) + (kK8Tail ? ((k_group << 3) ^ ((row & 2u) << 3)) : ((k_group ^ ((row >> 1) & 3u)) << 4)),
        wave,
    };
#if defined(__gfx938__)
    // M128 and M144 bind one 16-register panel per M16 tile. Each half
    // contains two adjacent four-register N fragments for the same rows.
    using M16Panel = vec<float, 16>;
    auto unpack_panel = [&](int mi, const M16Panel& panel) {
        c[0][2 * mi]     = {panel[0],  panel[1],  panel[2],  panel[3]};
        c[0][2 * mi + 1] = {panel[4],  panel[5],  panel[6],  panel[7]};
        c[1][2 * mi]     = {panel[8],  panel[9],  panel[10], panel[11]};
        c[1][2 * mi + 1] = {panel[12], panel[13], panel[14], panel[15]};
    };

#define DG_W8_PANEL_OUTPUTS_0_7 \
    "={v[0:15]}"(panel0), "={v[16:31]}"(panel1), \
    "={v[32:47]}"(panel2), "={v[48:63]}"(panel3), \
    "={v[64:79]}"(panel4), "={v[80:95]}"(panel5), \
    "={v[96:111]}"(panel6), "={v[112:127]}"(panel7)
#define DG_W8_GEMM_CLOBBERS \
    "memory", "scc", "vcc", "m0", \
    "s40", "s41", "s42", "s43", "s44", "s45", "s46", "s47", "s48", "s49"
#define DG_W8_V144_177 \
    "v144", "v145", "v146", "v147", "v148", "v149", "v150", "v151", \
    "v152", "v153", "v154", "v155", "v156", "v157", "v158", "v159", \
    "v160", "v161", "v162", "v163", "v164", "v165", "v166", "v167", \
    "v168", "v169", "v170", "v171", "v172", "v173", "v174", "v175", \
    "v176", "v177"
#define DG_W8_M128_CLOBBERS \
    DG_W8_GEMM_CLOBBERS, \
    "v128", "v129", "v130", "v131", "v132", "v133", "v134", "v135", \
    "v136", "v137", "v138", "v139", "v140", "v141", "v142", "v143", \
    DG_W8_V144_177

    // M144 L2 runs 36 K64 steps in nine G256 groups. The two wave
    // groups rescale C at the same boundaries and share one CTA barrier
    // per K64, even though they unpack B with different instructions.
    if constexpr (kTuneV41 && Groupwise && M16Tiles == 9 && kWideTen<kVariant>) {
        static_assert(K == 2304 && FullN == 5120);
        // Waves 0-4 stage A. Wave 4 masks the rows past valid_m in the last 32-row load.
        const uint32_t w = static_cast<uint32_t>(wave);
        const uint32_t first = (w < 5 ? w : 0u) * 32u;
        const uint64_t address = reinterpret_cast<uint64_t>(input + first * K);
        const uint64_t addr = uint64_t(uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(address)))) |
            (uint64_t(uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(address >> 32)))) << 32);
        const uint32_t base = __builtin_amdgcn_readfirstlane(lds_base) | 0x80000000u;
        const uint32_t d0 = base + first * 64u;
        const uint32_t d1 = d0 + 10240u;
        const uint32_t ctrl = __builtin_amdgcn_readfirstlane((3u << 16) |
            (w == 4 ? uint32_t(160 - valid_m) << 8 : 0u));
        const uint32_t ra = __builtin_amdgcn_readfirstlane(uint32_t(reinterpret_cast<uintptr_t>(ratios)));
        p.b_resource[1] = (p.b_resource[1] & 0xffffu) | 0x00100000u;
        p.b_resource[3] = 0x00800000u;
        M16Panel panel0, panel1, panel2, panel3, panel4, panel5, panel6, panel7, panel8;

        // Waves 0-3 unpack B through ds_read_mask. Wave 0 publishes the
        // mask in the scale-table padding before the first CTA barrier.
        asm volatile(
            "s_cmp_ge_u32 %[wave], 4\n\t"
            "s_cbranch_scc1 8f\n\t"
            "s_waitcnt vmcnt(0) lgkmcnt(0)\n\t"
            "s_mov_b32 m0, %[base]\n\t"
            "s_mov_b64 s[40:41], %[addr]\n\t"
            "s_and_b32 s41, s41, 0xffff\n\t"
            "s_mov_b32 s42, 2304\n\t"
            "s_mov_b32 s43, %[ctrl]\n\t"
            "s_mov_b32 s44, 36\n\t"
            "s_lshl_b32 s45, %[wave], 11\n\t"
            "s_mov_b32 s47, 0x8e8e8e8e\n\t"
            "v_mbcnt_lo_u32_b32 v188, -1, 0\n\t"
            "v_mbcnt_hi_u32_b32 v188, -1, v188\n\t"
            "s_and_b32 s48, %[base], 0xffff\n\t"
            "s_add_u32 s48, s48, 25728\n\t"
            "v_mov_b32 v189, s48\n\t"
            "v_lshrrev_b32 v188, 4, v188\n\t"
            "v_lshlrev_b32 v188, 4, v188\n\t"
            "v_add_u32_e32 v188, %[ra], v188\n\t"
            "v_mov_b32 v190, 0\n\t"
            "s_cmp_eq_u32 %[wave], 0\n\t"
            "s_cbranch_scc0 6f\n\t"
            "s_mov_b64 s[48:49], exec\n\t"
            "s_mov_b64 exec, 1\n\t"
            "v_mov_b32 v160, s47\n\t"
            "ds_write_b32 v189, v160\n\t"
            "s_mov_b64 exec, s[48:49]\n\t"
            "6:\n\t"
            "s_cmp_ge_u32 %[wave], 5\n\t"
            "s_cbranch_scc1 1f\n\t"
            "s_nop 0\n\t"
            "matrix_load_64x32_b8 s[40:43], %[d0], moffset:0 t lds\n\t"
            "s_add_u32 s40, s40, 64\n\t"
            "s_addc_u32 s41, s41, 0\n\t"
            "1:\n\t"
            "buffer_load_dwordx4 v[180:183], off, %[bres], s45\n\t"
            "buffer_load_dwordx4 v[176:179], off, %[bres], s45 offset:1024\n\t"
            "v_mov_b64 v[140:141], 0\n\t"
            "v_mov_b64 v[142:143], 0\n\t"
            "s_waitcnt vmcnt(0) lgkmcnt(0)\n\t"
            DG_W8_UNPACK(v144, v145, v180)
            DG_W8_UNPACK(v148, v149, v181)
            DG_W8_UNPACK(v146, v147, v182)
            DG_W8_UNPACK(v150, v151, v183)
            DG_W8_UNPACK(v152, v153, v176)
            DG_W8_UNPACK(v156, v157, v177)
            DG_W8_UNPACK(v154, v155, v178)
            DG_W8_UNPACK(v158, v159, v179)
            "s_add_u32 s45, s45, 163840\n\t"
            "buffer_load_dwordx4 v[176:179], off, %[bres], s45\n\t"
            "buffer_load_dwordx4 v[180:183], off, %[bres], s45 offset:1024\n\t"
            "s_barrier\n\t"
            "s_setprio 1\n\t"
            DG_W8_M144_L2_MASK_EVEN(DG_W8_INIT144)
            "s_branch 30f\n\t"
            // Every fourth K64 after the first group, rescale C before reusing the B bank.
            // The odd step sets SCC with s_and. Preserve it across the barrier.
            // A nonzero remainder skips scaling until the next G256 group.
            "2:\n\t"
            "s_cbranch_scc1 6f\n\t"
            "s_waitcnt lgkmcnt(3)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS0, v[160:161], v[162:163])
            "ds_read_b128 v[160:163], v188 offset:256\n\t"
            "s_waitcnt lgkmcnt(3)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS1, v[164:165], v[166:167])
            "ds_read_b128 v[164:167], v188 offset:320\n\t"
            "s_waitcnt lgkmcnt(3)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS2, v[168:169], v[170:171])
            "ds_read_b128 v[168:171], v188 offset:384\n\t"
            "s_waitcnt lgkmcnt(3)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS3, v[172:173], v[174:175])
            "ds_read_b128 v[172:175], v188 offset:448\n\t"
            "s_waitcnt lgkmcnt(3)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS4, v[160:161], v[162:163])
            "ds_read_b128 v[160:163], v188 offset:512\n\t"
            "s_waitcnt lgkmcnt(3)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS5, v[164:165], v[166:167])
            "s_waitcnt lgkmcnt(2)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS6, v[168:169], v[170:171])
            "s_waitcnt lgkmcnt(1)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS7, v[172:173], v[174:175])
            "s_waitcnt lgkmcnt(0)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS8, v[160:161], v[162:163])
            "6:\n\t"
            DG_W8_M144_L2_MASK_EVEN(DG_W8_ACC)
            "30:\n\t"
            "s_cbranch_scc1 9f\n\t"
            "s_waitcnt vmcnt(2)\n\t"
            "s_barrier\n\t"
            "s_setprio 1\n\t"
            DG_W8_M144_ODD_ROWS_0_3(" lit lts", 163840, 1024)
            DG_W8_READ_A(v[180:183], 15360)
            "s_waitcnt lgkmcnt(3)\n\t"
            DG_W8_ROW_MASK(4, v[184:185], v[186:187], 160, " lit lts", DG_W8_MASK144(v145, v145), DG_W8_MASK144(v149, v149))
            DG_W8_READ_A(v[184:187], 16384)
            "s_waitcnt lgkmcnt(3)\n\t"
            DG_W8_ROW_MASK(5, v[180:181], v[182:183], 160, " lit lts", DG_W8_MASK144(v147, v147), DG_W8_MASK144(v151, v151))
            DG_W8_READ_A(v[180:183], 17408)
            "s_waitcnt lgkmcnt(3)\n\t"
            DG_W8_ROW_MASK(6, v[184:185], v[186:187], 160, " lit lts", DG_W8_MASK144(v153, v153), DG_W8_MASK144(v157, v157))
            DG_W8_READ_A(v[184:187], 18432)
            "s_waitcnt lgkmcnt(3)\n\t"
            DG_W8_ROW_MASK(7, v[180:181], v[182:183], 160, " lit lts", DG_W8_MASK144(v155, v155), DG_W8_MASK144(v159, v159))
            "buffer_load_dwordx4 v[180:183], off, %[bres], s45 offset:1024\n\t"
            "s_waitcnt lgkmcnt(2)\n\t"
            DG_W8_K32(DG_W8_C8, v[184:185], DG_W8_B160_LO, " lit lts", "")
            "s_setprio 0\n\t"
            DG_W8_K32(DG_W8_C8, v[186:187], DG_W8_B160_HI, " lit lts", "")
            "s_sub_u32 s44, s44, 2\n\t"
            "s_and_b32 s48, s44, 3\n\t"
            "s_cbranch_scc1 6f\n\t"
            "v_add_u32_e32 v188, 576, v188\n\t"
            "ds_read_b128 v[160:163], v188 offset:0\n\t"
            "ds_read_b128 v[164:167], v188 offset:64\n\t"
            "ds_read_b128 v[168:171], v188 offset:128\n\t"
            "ds_read_b128 v[172:175], v188 offset:192\n\t"
            "6:\n\t"
            "s_waitcnt vmcnt(2)\n\t"
            "s_barrier\n\t"
            "s_setprio 1\n\t"
            "s_branch 2b\n\t"
            // Last odd K64 on the DS path. No further weight tile is needed.
            "9:\n\t"
            "s_waitcnt vmcnt(0)\n\t"
            "s_barrier\n\t"
            "s_setprio 1\n\t"
            DG_W8_READ_A(v[184:187], 10240)
            DG_W8_READ_A(v[156:159], 11264)
            "s_waitcnt lgkmcnt(1)\n\t"
            DG_W8_ROW(0, v[184:185], v[186:187], 160, " lit lts")
            DG_W8_READ_A(v[184:187], 12288)
            "s_waitcnt lgkmcnt(1)\n\t"
            DG_W8_ROW(1, v[156:157], v[158:159], 160, " lit lts")
            DG_W8_READ_A(v[180:183], 13312)
            "s_waitcnt lgkmcnt(1)\n\t"
            DG_W8_ROW(2, v[184:185], v[186:187], 160, " lit lts")
            DG_W8_READ_A(v[184:187], 14336)
            "s_waitcnt lgkmcnt(1)\n\t"
            DG_W8_ROW(3, v[180:181], v[182:183], 160, " lit lts")
            DG_W8_READ_A(v[180:183], 15360)
            "s_waitcnt lgkmcnt(1)\n\t"
            DG_W8_ROW(4, v[184:185], v[186:187], 160, " lit lts")
            DG_W8_READ_A(v[184:187], 16384)
            "s_waitcnt lgkmcnt(1)\n\t"
            DG_W8_ROW(5, v[180:181], v[182:183], 160, " lit lts")
            DG_W8_READ_A(v[180:183], 17408)
            "s_waitcnt lgkmcnt(1)\n\t"
            DG_W8_ROW(6, v[184:185], v[186:187], 160, " lit lts")
            DG_W8_READ_A(v[184:187], 18432)
            "s_waitcnt lgkmcnt(1)\n\t"
            DG_W8_ROW(7, v[180:181], v[182:183], 160, " lit lts")
            "s_waitcnt lgkmcnt(0)\n\t"
            DG_W8_K32(DG_W8_C8, v[184:185], DG_W8_B160_LO, " lit lts", "")
            "s_setprio 0\n\t"
            DG_W8_K32(DG_W8_C8, v[186:187], DG_W8_B160_HI, " lit lts", "")
            "s_branch 7f\n\t"
            // Waves 4..7 consume cached BF8 or unpack with VALU. Both
            // schedules apply the same G256 scale transitions.
            "8:\n\t"
            "s_waitcnt vmcnt(0) lgkmcnt(0)\n\t"
            "s_mov_b32 m0, %[base]\n\t"
            "s_mov_b64 s[40:41], %[addr]\n\t"
            "s_and_b32 s41, s41, 0xffff\n\t"
            "s_mov_b32 s42, 2304\n\t"
            "s_mov_b32 s43, %[ctrl]\n\t"
            ".if %[weight_cache]\n\t"
            "s_mov_b32 s44, 36\n\t"
            "s_lshl_b32 s45, %[wave], 12\n\t"
            "v_mbcnt_lo_u32_b32 v188, -1, 0\n\t"
            "v_mbcnt_hi_u32_b32 v188, -1, v188\n\t"
            "v_lshlrev_b32 v188, 4, v188\n\t"
            "s_mov_b32 s49, %[ra]\n\t"
            DG_W8_M144_CACHE_INIT
            DG_W8_M144_CACHE_SYNC
            DG_W8_M144_CACHE_EVEN(" lit lts", 163840, DG_W8_INIT144)
            DG_W8_M144_CACHE_SYNC
            "s_branch 30f\n\t"
            "2:\n\t"
            "s_and_b32 s48, s44, 3\n\t"
            "s_cbranch_scc1 6f\n\t"
            "s_add_u32 s49, s49, 576\n\t"
            "v_lshrrev_b32 v184, 8, v188\n\t"
            "v_lshlrev_b32 v184, 4, v184\n\t"
            "v_add_u32_e32 v184, s49, v184\n\t"
            "ds_read_b128 v[160:163], v184 offset:0\n\t"
            "ds_read_b128 v[164:167], v184 offset:64\n\t"
            "ds_read_b128 v[168:171], v184 offset:128\n\t"
            "ds_read_b128 v[172:175], v184 offset:192\n\t"
            "s_waitcnt lgkmcnt(3)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS0, v[160:161], v[162:163])
            "ds_read_b128 v[160:163], v184 offset:256\n\t"
            "s_waitcnt lgkmcnt(3)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS1, v[164:165], v[166:167])
            "ds_read_b128 v[164:167], v184 offset:320\n\t"
            "s_waitcnt lgkmcnt(3)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS2, v[168:169], v[170:171])
            "ds_read_b128 v[168:171], v184 offset:384\n\t"
            "s_waitcnt lgkmcnt(3)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS3, v[172:173], v[174:175])
            "ds_read_b128 v[172:175], v184 offset:448\n\t"
            "s_waitcnt lgkmcnt(3)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS4, v[160:161], v[162:163])
            "ds_read_b128 v[160:163], v184 offset:512\n\t"
            "s_waitcnt lgkmcnt(3)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS5, v[164:165], v[166:167])
            "s_waitcnt lgkmcnt(2)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS6, v[168:169], v[170:171])
            "s_waitcnt lgkmcnt(1)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS7, v[172:173], v[174:175])
            "s_waitcnt lgkmcnt(0)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS8, v[160:161], v[162:163])
            "6:\n\t"
            DG_W8_M144_CACHE_EVEN(" lit lts", 163840, DG_W8_ACC)
            DG_W8_M144_CACHE_SYNC
            "30:\n\t"
            "s_cmp_eq_u32 s44, 2\n\t"
            "s_cbranch_scc1 9f\n\t"
            DG_W8_M144_CACHE_ODD(" lit lts", 163840)
            DG_W8_M144_CACHE_SYNC
            "s_sub_u32 s44, s44, 2\n\t"
            "s_branch 2b\n\t"
            "9:\n\t"
            DG_W8_M144_CACHE_TAIL(" lit lts")
            ".else\n\t"
            "s_mov_b32 s44, 8\n\t"
            "s_lshl_b32 s45, %[wave], 11\n\t"
            "s_add_u32 s46, s45, 1024\n\t"
            "s_mov_b32 s47, 0x8e8e8e8e\n\t"
            "v_mbcnt_lo_u32_b32 v189, -1, 0\n\t"
            "v_mbcnt_hi_u32_b32 v189, -1, v189\n\t"
            "v_lshlrev_b32 v189, 4, v189\n\t"
            "s_mov_b32 s49, %[ra]\n\t"
            "v_lshrrev_b32 v189, 8, v189\n\t"
            "v_lshlrev_b32 v189, 4, v189\n\t"
            "s_cmp_ge_u32 %[wave], 5\n\t"
            "s_cbranch_scc1 1f\n\t"
            "s_nop 0\n\t"
            "matrix_load_64x32_b8 s[40:43], %[d0], moffset:0 t lds\n\t"
            "s_add_u32 s40, s40, 64\n\t"
            "s_addc_u32 s41, s41, 0\n\t"
            "1:\n\t"
            "buffer_load_dwordx4 v[160:163], off, %[bres], s45\n\t"
            "buffer_load_dwordx4 v[164:167], off, %[bres], s46\n\t"
            DG_W8_ZERO(DG_W8_PAIRS0)
            DG_W8_ZERO(DG_W8_PAIRS1)
            DG_W8_ZERO(DG_W8_PAIRS2)
            DG_W8_ZERO(DG_W8_PAIRS3)
            DG_W8_ZERO(DG_W8_PAIRS4)
            DG_W8_ZERO(DG_W8_PAIRS5)
            DG_W8_ZERO(DG_W8_PAIRS6)
            DG_W8_ZERO(DG_W8_PAIRS7)
            DG_W8_ZERO(DG_W8_PAIRS8)
            "s_waitcnt vmcnt(2)\n\t"
            "s_barrier\n\t"
            "s_setprio 1\n\t"
            DG_W8_M144_L2_EVEN
            "s_waitcnt vmcnt(2)\n\t"
            "s_barrier\n\t"
            "s_setprio 1\n\t"
            "2:\n\t"
            DG_W8_M144_L2_ODD
            "s_waitcnt vmcnt(2)\n\t"
            "s_barrier\n\t"
            "s_setprio 1\n\t"
            DG_W8_M144_L2_EVEN
            "s_waitcnt vmcnt(2)\n\t"
            "s_barrier\n\t"
            "s_setprio 1\n\t"
            DG_W8_M144_L2_ODD
            "s_waitcnt vmcnt(2)\n\t"
            "s_barrier\n\t"
            "s_setprio 1\n\t"
            "s_add_u32 s49, s49, 576\n\t"
            "v_add_u32_e32 v190, s49, v189\n\t"
            "ds_read_b128 v[180:183], v190 offset:0\n\t"
            DG_W8_READ_A(v[168:171], 0)
            "ds_read_b128 v[184:187], v190 offset:64\n\t"
            DG_W8_READ_A(v[172:175], 1024)
            DG_W8_READ_A(v[176:179], 2048)
            "s_waitcnt vmcnt(0)\n\t"
            "s_cmp_ge_u32 %[wave], 5\n\t"
            "s_cbranch_scc1 1f\n\t"
            "s_nop 0\n\t"
            "matrix_load_64x32_b8 s[40:43], %[d1], moffset:0 t lds\n\t"
            "s_add_u32 s40, s40, 64\n\t"
            "s_addc_u32 s41, s41, 0\n\t"
            "1:\n\t"
            DG_W8_UNPACK(v150, v151, v163)
            DG_W8_UNPACK(v148, v149, v161)
            DG_W8_UNPACK(v146, v147, v162)
            DG_W8_UNPACK(v144, v145, v160)
            DG_W8_UNPACK(v158, v159, v167)
            DG_W8_UNPACK(v156, v157, v165)
            DG_W8_UNPACK(v154, v155, v166)
            DG_W8_UNPACK(v152, v153, v164)
            "s_add_u32 s45, s45, 163840\n\t"
            "s_add_u32 s46, s45, 1024\n\t"
            "buffer_load_dwordx4 v[160:163], off, %[bres], s45\n\t"
            "buffer_load_dwordx4 v[164:167], off, %[bres], s46\n\t"
            "s_waitcnt lgkmcnt(3)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS0, v[180:181], v[182:183])
            "ds_read_b128 v[180:183], v190 offset:128\n\t"
            DG_W8_ROW(0, v[168:169], v[170:171], 144, " lit lts")
            DG_W8_READ_A(v[168:171], 3072)
            "s_waitcnt lgkmcnt(3)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS1, v[184:185], v[186:187])
            "ds_read_b128 v[184:187], v190 offset:192\n\t"
            DG_W8_ROW(1, v[172:173], v[174:175], 144, " lit lts")
            DG_W8_READ_A(v[172:175], 4096)
            "s_waitcnt lgkmcnt(3)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS2, v[180:181], v[182:183])
            "ds_read_b128 v[180:183], v190 offset:256\n\t"
            DG_W8_ROW(2, v[176:177], v[178:179], 144, " lit lts")
            DG_W8_READ_A(v[176:179], 5120)
            "s_waitcnt lgkmcnt(3)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS3, v[184:185], v[186:187])
            "ds_read_b128 v[184:187], v190 offset:320\n\t"
            DG_W8_ROW(3, v[168:169], v[170:171], 144, " lit lts")
            DG_W8_READ_A(v[168:171], 6144)
            "s_waitcnt lgkmcnt(3)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS4, v[180:181], v[182:183])
            "ds_read_b128 v[180:183], v190 offset:384\n\t"
            DG_W8_ROW(4, v[172:173], v[174:175], 144, " lit lts")
            DG_W8_READ_A(v[172:175], 7168)
            "s_waitcnt lgkmcnt(3)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS5, v[184:185], v[186:187])
            "ds_read_b128 v[184:187], v190 offset:448\n\t"
            DG_W8_ROW(5, v[176:177], v[178:179], 144, " lit lts")
            DG_W8_READ_A(v[176:179], 8192)
            "s_waitcnt lgkmcnt(3)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS6, v[180:181], v[182:183])
            "ds_read_b128 v[180:183], v190 offset:512\n\t"
            DG_W8_ROW(6, v[168:169], v[170:171], 144, " lit lts")
            "s_waitcnt lgkmcnt(2)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS7, v[184:185], v[186:187])
            DG_W8_ROW(7, v[172:173], v[174:175], 144, " lit lts")
            "s_setprio 0\n\t"
            "s_waitcnt lgkmcnt(0)\n\t"
            DG_W8_SCALE(DG_W8_PAIRS8, v[180:181], v[182:183])
            DG_W8_ROW(8, v[176:177], v[178:179], 144, " lit lts")
            "s_waitcnt vmcnt(2)\n\t"
            "s_barrier\n\t"
            "s_setprio 1\n\t"
            "s_sub_u32 s44, s44, 1\n\t"
            "s_cmp_lg_u32 s44, 0\n\t"
            "s_cbranch_scc1 2b\n\t"
            DG_W8_M144_L2_ODD
            "s_waitcnt vmcnt(2)\n\t"
            "s_barrier\n\t"
            "s_setprio 1\n\t"
            DG_W8_M144_L2_EVEN
            "s_waitcnt vmcnt(2)\n\t"
            "s_barrier\n\t"
            "s_setprio 1\n\t"
            DG_W8_READ_A(v[168:171], 10240)
            DG_W8_READ_A(v[172:175], 11264)
            DG_W8_READ_A(v[176:179], 12288)
            "s_waitcnt vmcnt(0)\n\t"
            DG_W8_UNPACK(v150, v151, v163)
            DG_W8_UNPACK(v148, v149, v161)
            DG_W8_UNPACK(v146, v147, v162)
            DG_W8_UNPACK(v144, v145, v160)
            DG_W8_UNPACK(v158, v159, v167)
            DG_W8_UNPACK(v156, v157, v165)
            DG_W8_UNPACK(v154, v155, v166)
            DG_W8_UNPACK(v152, v153, v164)
            "s_waitcnt lgkmcnt(2)\n\t"
            DG_W8_ROW(0, v[168:169], v[170:171], 144, " lit lts")
            DG_W8_READ_A(v[168:171], 13312)
            "s_waitcnt lgkmcnt(2)\n\t"
            DG_W8_ROW(1, v[172:173], v[174:175], 144, " lit lts")
            DG_W8_READ_A(v[172:175], 14336)
            "s_waitcnt lgkmcnt(2)\n\t"
            DG_W8_ROW(2, v[176:177], v[178:179], 144, " lit lts")
            DG_W8_READ_A(v[176:179], 15360)
            "s_waitcnt lgkmcnt(2)\n\t"
            DG_W8_ROW(3, v[168:169], v[170:171], 144, " lit lts")
            DG_W8_READ_A(v[168:171], 16384)
            "s_waitcnt lgkmcnt(2)\n\t"
            DG_W8_ROW(4, v[172:173], v[174:175], 144, " lit lts")
            DG_W8_READ_A(v[172:175], 17408)
            "s_waitcnt lgkmcnt(2)\n\t"
            DG_W8_ROW(5, v[176:177], v[178:179], 144, " lit lts")
            DG_W8_READ_A(v[176:179], 18432)
            "s_waitcnt lgkmcnt(2)\n\t"
            DG_W8_ROW(6, v[168:169], v[170:171], 144, " lit lts")
            "s_waitcnt lgkmcnt(1)\n\t"
            DG_W8_ROW(7, v[172:173], v[174:175], 144, " lit lts")
            "s_setprio 0\n\t"
            "s_waitcnt lgkmcnt(0)\n\t"
            DG_W8_ROW(8, v[176:177], v[178:179], 144, " lit lts")
            // Reset priority before returning either set of accumulators.
            ".endif\n\t"
            "7:\n\t"
            "s_setprio 0\n\t"
            "s_waitcnt vmcnt(0) lgkmcnt(0)\n\t"
            "s_nop 1\n\t"
            : DG_W8_PANEL_OUTPUTS_0_7, "={v[128:143]}"(panel8)
            : [weight_cache] "i"(int(kCache)), [addr] "s"(addr), [base] "s"(base), [ctrl] "s"(ctrl), [wave] "s"(w),
              [d0] "s"(d0), [d1] "s"(d1), [bres] "s"(p.b_resource), [ra] "s"(ra)
            : DG_W8_GEMM_CLOBBERS, DG_W8_V144_177,
              "v178", "v179", "v180", "v181", "v182", "v183", "v184", "v185", "v186", "v187", "v188", "v189", "v190");
        unpack_panel(0, panel0);
        unpack_panel(1, panel1);
        unpack_panel(2, panel2);
        unpack_panel(3, panel3);
        unpack_panel(4, panel4);
        unpack_panel(5, panel5);
        unpack_panel(6, panel6);
        unpack_panel(7, panel7);
        unpack_panel(8, panel8);
        return;
    }
    if constexpr (M16Tiles == 10 && kWideTen<kVariant>) {
        static_assert(K == (Groupwise ? 2304 : 5120));
        static_assert(FullN == (Groupwise ? 5120 : 4608));
        const uint32_t w = static_cast<uint32_t>(wave);
        const uint32_t first = (w < 5 ? w : 0u)*32u;
        const uint64_t address = reinterpret_cast<uint64_t>(input+first*K);
        const uint64_t addr = uint64_t(uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(address)))) |
            (uint64_t(uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(address >> 32)))) << 32);
        const uint32_t base = __builtin_amdgcn_readfirstlane(lds_base) | 0x80000000u;
        const uint32_t d0 = base + first * 64u;
        const uint32_t d1 = d0 + 10240u;
        const uint32_t ctrl = __builtin_amdgcn_readfirstlane((3u << 16) |
             (w==4 ? uint32_t(160-valid_m)<<8 : 0u));
        const uint32_t ra=__builtin_amdgcn_readfirstlane(uint32_t(reinterpret_cast<uintptr_t>(ratios)));
        using Panel = vec<float,16>;
        Panel panel0;
        Panel panel1;
        Panel panel2;
        Panel panel3;
        Panel panel4;
        Panel panel5;
        Panel panel6;
        Panel panel7;
        Panel panel8;
        Panel panel9;
        if constexpr (Groupwise) {
            asm volatile(
                "s_waitcnt vmcnt(0) lgkmcnt(0)\n\t"
                "s_mov_b32 m0, %[base]\n\t"
                "s_mov_b64 s[40:41], %[addr]\n\t"
                "s_and_b32 s41, s41, 0xffff\n\t"
                "s_mov_b32 s42, 2304\n\t"
                "s_mov_b32 s43, %[ctrl]\n\t"
                "s_mov_b32 s44, 36\n\t"
                "s_lshl_b32 s45, %[wave], 11\n\t"
                "s_add_u32 s46, s45, 1024\n\t"
                "s_mov_b32 s47, 0x8e8e8e8e\n\t"
                "v_mbcnt_lo_u32_b32 v184, -1, 0\n\t"
                "v_mbcnt_hi_u32_b32 v184, -1, v184\n\t"
                "v_lshlrev_b32 v184, 4, v184\n\t"
                "s_mov_b32 s49, %[ra]\n\t"
                "v_lshrrev_b32 v185, 8, v184\n\t"
                "v_lshlrev_b32 v185, 4, v185\n\t"
                "s_cmp_ge_u32 %[wave], 5\n\t"
                "s_cbranch_scc1 1f\n\t"
                "s_nop 0\n\t"
                "matrix_load_64x32_b8 s[40:43], %[d0], moffset:0 t lds\n\t"
                "s_add_u32 s40, s40, 64\n\t"
                "s_addc_u32 s41, s41, 0\n\t"
                "1:\n\t"
                "buffer_load_dwordx4 v[160:163], v184, %[bres], s45 offen\n\t"
                "buffer_load_dwordx4 v[168:171], v184, %[bres], s46 offen\n\t"
                DG_W8_ZERO(DG_W8_PAIRS0)
                DG_W8_ZERO(DG_W8_PAIRS1)
                DG_W8_ZERO(DG_W8_PAIRS2)
                DG_W8_ZERO(DG_W8_PAIRS3)
                DG_W8_ZERO(DG_W8_PAIRS4)
                DG_W8_ZERO(DG_W8_PAIRS5)
                DG_W8_ZERO(DG_W8_PAIRS6)
                DG_W8_ZERO(DG_W8_PAIRS7)
                DG_W8_ZERO(DG_W8_PAIRS8)
                DG_W8_ZERO(DG_W8_PAIRS9)
                "s_waitcnt vmcnt(2)\n\t"
                "s_barrier\n\t"
                "2:\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:0 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:1024 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_cmp_eq_u32 s44, 36\n\t"
                "s_cbranch_scc1 3f\n\t"
                "s_and_b32 s48, s44, 3\n\t"
                "s_cbranch_scc1 3f\n\t"
                "s_add_u32 s49, s49, 640\n\t"
                "v_add_u32_e32 v186, s49, v185\n\t"
                "ds_read_b128 v[164:167], v186 offset:0\n\t"
                "ds_read_b128 v[172:175], v186 offset:64\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_pk_mul_f32 v[0:1], v[0:1], v[164:165]\n\t"
                "v_pk_mul_f32 v[2:3], v[2:3], v[166:167]\n\t"
                "v_pk_mul_f32 v[4:5], v[4:5], v[164:165]\n\t"
                "v_pk_mul_f32 v[6:7], v[6:7], v[166:167]\n\t"
                "v_pk_mul_f32 v[8:9], v[8:9], v[164:165]\n\t"
                "v_pk_mul_f32 v[10:11], v[10:11], v[166:167]\n\t"
                "v_pk_mul_f32 v[12:13], v[12:13], v[164:165]\n\t"
                "v_pk_mul_f32 v[14:15], v[14:15], v[166:167]\n\t"
                "ds_read_b128 v[164:167], v186 offset:128\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_pk_mul_f32 v[16:17], v[16:17], v[172:173]\n\t"
                "v_pk_mul_f32 v[18:19], v[18:19], v[174:175]\n\t"
                "v_pk_mul_f32 v[20:21], v[20:21], v[172:173]\n\t"
                "v_pk_mul_f32 v[22:23], v[22:23], v[174:175]\n\t"
                "v_pk_mul_f32 v[24:25], v[24:25], v[172:173]\n\t"
                "v_pk_mul_f32 v[26:27], v[26:27], v[174:175]\n\t"
                "v_pk_mul_f32 v[28:29], v[28:29], v[172:173]\n\t"
                "v_pk_mul_f32 v[30:31], v[30:31], v[174:175]\n\t"
                "ds_read_b128 v[172:175], v186 offset:192\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_pk_mul_f32 v[32:33], v[32:33], v[164:165]\n\t"
                "v_pk_mul_f32 v[34:35], v[34:35], v[166:167]\n\t"
                "v_pk_mul_f32 v[36:37], v[36:37], v[164:165]\n\t"
                "v_pk_mul_f32 v[38:39], v[38:39], v[166:167]\n\t"
                "v_pk_mul_f32 v[40:41], v[40:41], v[164:165]\n\t"
                "v_pk_mul_f32 v[42:43], v[42:43], v[166:167]\n\t"
                "v_pk_mul_f32 v[44:45], v[44:45], v[164:165]\n\t"
                "v_pk_mul_f32 v[46:47], v[46:47], v[166:167]\n\t"
                "ds_read_b128 v[164:167], v186 offset:256\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_pk_mul_f32 v[48:49], v[48:49], v[172:173]\n\t"
                "v_pk_mul_f32 v[50:51], v[50:51], v[174:175]\n\t"
                "v_pk_mul_f32 v[52:53], v[52:53], v[172:173]\n\t"
                "v_pk_mul_f32 v[54:55], v[54:55], v[174:175]\n\t"
                "v_pk_mul_f32 v[56:57], v[56:57], v[172:173]\n\t"
                "v_pk_mul_f32 v[58:59], v[58:59], v[174:175]\n\t"
                "v_pk_mul_f32 v[60:61], v[60:61], v[172:173]\n\t"
                "v_pk_mul_f32 v[62:63], v[62:63], v[174:175]\n\t"
                "ds_read_b128 v[172:175], v186 offset:320\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_pk_mul_f32 v[64:65], v[64:65], v[164:165]\n\t"
                "v_pk_mul_f32 v[66:67], v[66:67], v[166:167]\n\t"
                "v_pk_mul_f32 v[68:69], v[68:69], v[164:165]\n\t"
                "v_pk_mul_f32 v[70:71], v[70:71], v[166:167]\n\t"
                "v_pk_mul_f32 v[72:73], v[72:73], v[164:165]\n\t"
                "v_pk_mul_f32 v[74:75], v[74:75], v[166:167]\n\t"
                "v_pk_mul_f32 v[76:77], v[76:77], v[164:165]\n\t"
                "v_pk_mul_f32 v[78:79], v[78:79], v[166:167]\n\t"
                "ds_read_b128 v[164:167], v186 offset:384\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_pk_mul_f32 v[80:81], v[80:81], v[172:173]\n\t"
                "v_pk_mul_f32 v[82:83], v[82:83], v[174:175]\n\t"
                "v_pk_mul_f32 v[84:85], v[84:85], v[172:173]\n\t"
                "v_pk_mul_f32 v[86:87], v[86:87], v[174:175]\n\t"
                "v_pk_mul_f32 v[88:89], v[88:89], v[172:173]\n\t"
                "v_pk_mul_f32 v[90:91], v[90:91], v[174:175]\n\t"
                "v_pk_mul_f32 v[92:93], v[92:93], v[172:173]\n\t"
                "v_pk_mul_f32 v[94:95], v[94:95], v[174:175]\n\t"
                "ds_read_b128 v[172:175], v186 offset:448\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_pk_mul_f32 v[96:97], v[96:97], v[164:165]\n\t"
                "v_pk_mul_f32 v[98:99], v[98:99], v[166:167]\n\t"
                "v_pk_mul_f32 v[100:101], v[100:101], v[164:165]\n\t"
                "v_pk_mul_f32 v[102:103], v[102:103], v[166:167]\n\t"
                "v_pk_mul_f32 v[104:105], v[104:105], v[164:165]\n\t"
                "v_pk_mul_f32 v[106:107], v[106:107], v[166:167]\n\t"
                "v_pk_mul_f32 v[108:109], v[108:109], v[164:165]\n\t"
                "v_pk_mul_f32 v[110:111], v[110:111], v[166:167]\n\t"
                "ds_read_b128 v[164:167], v186 offset:512\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_pk_mul_f32 v[112:113], v[112:113], v[172:173]\n\t"
                "v_pk_mul_f32 v[114:115], v[114:115], v[174:175]\n\t"
                "v_pk_mul_f32 v[116:117], v[116:117], v[172:173]\n\t"
                "v_pk_mul_f32 v[118:119], v[118:119], v[174:175]\n\t"
                "v_pk_mul_f32 v[120:121], v[120:121], v[172:173]\n\t"
                "v_pk_mul_f32 v[122:123], v[122:123], v[174:175]\n\t"
                "v_pk_mul_f32 v[124:125], v[124:125], v[172:173]\n\t"
                "v_pk_mul_f32 v[126:127], v[126:127], v[174:175]\n\t"
                "ds_read_b128 v[172:175], v186 offset:576\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_pk_mul_f32 v[128:129], v[128:129], v[164:165]\n\t"
                "v_pk_mul_f32 v[130:131], v[130:131], v[166:167]\n\t"
                "v_pk_mul_f32 v[132:133], v[132:133], v[164:165]\n\t"
                "v_pk_mul_f32 v[134:135], v[134:135], v[166:167]\n\t"
                "v_pk_mul_f32 v[136:137], v[136:137], v[164:165]\n\t"
                "v_pk_mul_f32 v[138:139], v[138:139], v[166:167]\n\t"
                "v_pk_mul_f32 v[140:141], v[140:141], v[164:165]\n\t"
                "v_pk_mul_f32 v[142:143], v[142:143], v[166:167]\n\t"
                "s_waitcnt lgkmcnt(0)\n\t"
                "v_pk_mul_f32 v[144:145], v[144:145], v[172:173]\n\t"
                "v_pk_mul_f32 v[146:147], v[146:147], v[174:175]\n\t"
                "v_pk_mul_f32 v[148:149], v[148:149], v[172:173]\n\t"
                "v_pk_mul_f32 v[150:151], v[150:151], v[174:175]\n\t"
                "v_pk_mul_f32 v[152:153], v[152:153], v[172:173]\n\t"
                "v_pk_mul_f32 v[154:155], v[154:155], v[174:175]\n\t"
                "v_pk_mul_f32 v[156:157], v[156:157], v[172:173]\n\t"
                "v_pk_mul_f32 v[158:159], v[158:159], v[174:175]\n\t"
                "3:\n\t"
                "s_cmp_ge_u32 %[wave], 5\n\t"
                "s_cbranch_scc1 1f\n\t"
                "s_nop 0\n\t"
                "matrix_load_64x32_b8 s[40:43], %[d1], moffset:0 t lds\n\t"
                "s_add_u32 s40, s40, 64\n\t"
                "s_addc_u32 s41, s41, 0\n\t"
                "1:\n\t"
                "s_add_u32 s45, s45, 163840\n\t"
                "s_add_u32 s46, s45, 1024\n\t"
                "v_bfrev_b32 v167, v163\n\t"
                "v_and_b32 v166, s47, v163\n\t"
                "v_and_b32 v167, s47, v167\n\t"
                "v_bfrev_b32 v165, v161\n\t"
                "v_and_b32 v164, s47, v161\n\t"
                "v_and_b32 v165, s47, v165\n\t"
                "v_bfrev_b32 v163, v162\n\t"
                "v_and_b32 v162, s47, v162\n\t"
                "v_and_b32 v163, s47, v163\n\t"
                "v_bfrev_b32 v161, v160\n\t"
                "v_and_b32 v160, s47, v160\n\t"
                "v_and_b32 v161, s47, v161\n\t"
                "v_bfrev_b32 v175, v171\n\t"
                "v_and_b32 v174, s47, v171\n\t"
                "v_and_b32 v175, s47, v175\n\t"
                "v_bfrev_b32 v173, v169\n\t"
                "v_and_b32 v172, s47, v169\n\t"
                "v_and_b32 v173, s47, v173\n\t"
                "v_bfrev_b32 v171, v170\n\t"
                "v_and_b32 v170, s47, v170\n\t"
                "v_and_b32 v171, s47, v171\n\t"
                "v_bfrev_b32 v169, v168\n\t"
                "v_and_b32 v168, s47, v168\n\t"
                "v_and_b32 v169, s47, v169\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[0:3], v[176:177], v[160:161], v[0:3] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[4:7], v[176:177], v[162:163], v[4:7] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[8:11], v[176:177], v[168:169], v[8:11] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[12:15], v[176:177], v[170:171], v[12:15] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[0:3], v[178:179], v[164:165], v[0:3] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[4:7], v[178:179], v[166:167], v[4:7] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[8:11], v[178:179], v[172:173], v[8:11] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[12:15], v[178:179], v[174:175], v[12:15] lit lts\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:2048 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[16:19], v[180:181], v[160:161], v[16:19] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[20:23], v[180:181], v[162:163], v[20:23] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[24:27], v[180:181], v[168:169], v[24:27] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[28:31], v[180:181], v[170:171], v[28:31] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[16:19], v[182:183], v[164:165], v[16:19] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[20:23], v[182:183], v[166:167], v[20:23] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[24:27], v[182:183], v[172:173], v[24:27] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[28:31], v[182:183], v[174:175], v[28:31] lit lts\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:3072 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[32:35], v[176:177], v[160:161], v[32:35] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[36:39], v[176:177], v[162:163], v[36:39] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[40:43], v[176:177], v[168:169], v[40:43] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[44:47], v[176:177], v[170:171], v[44:47] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[32:35], v[178:179], v[164:165], v[32:35] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[36:39], v[178:179], v[166:167], v[36:39] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[40:43], v[178:179], v[172:173], v[40:43] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[44:47], v[178:179], v[174:175], v[44:47] lit lts\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:4096 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[48:51], v[180:181], v[160:161], v[48:51] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[52:55], v[180:181], v[162:163], v[52:55] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[56:59], v[180:181], v[168:169], v[56:59] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[60:63], v[180:181], v[170:171], v[60:63] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[48:51], v[182:183], v[164:165], v[48:51] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[52:55], v[182:183], v[166:167], v[52:55] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[56:59], v[182:183], v[172:173], v[56:59] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[60:63], v[182:183], v[174:175], v[60:63] lit lts\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:5120 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[64:67], v[176:177], v[160:161], v[64:67] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[68:71], v[176:177], v[162:163], v[68:71] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[72:75], v[176:177], v[168:169], v[72:75] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[76:79], v[176:177], v[170:171], v[76:79] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[64:67], v[178:179], v[164:165], v[64:67] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[68:71], v[178:179], v[166:167], v[68:71] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[72:75], v[178:179], v[172:173], v[72:75] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[76:79], v[178:179], v[174:175], v[76:79] lit lts\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:6144 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[80:83], v[180:181], v[160:161], v[80:83] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[84:87], v[180:181], v[162:163], v[84:87] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[88:91], v[180:181], v[168:169], v[88:91] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[92:95], v[180:181], v[170:171], v[92:95] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[80:83], v[182:183], v[164:165], v[80:83] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[84:87], v[182:183], v[166:167], v[84:87] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[88:91], v[182:183], v[172:173], v[88:91] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[92:95], v[182:183], v[174:175], v[92:95] lit lts\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:7168 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[96:99], v[176:177], v[160:161], v[96:99] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[100:103], v[176:177], v[162:163], v[100:103] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[104:107], v[176:177], v[168:169], v[104:107] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[108:111], v[176:177], v[170:171], v[108:111] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[96:99], v[178:179], v[164:165], v[96:99] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[100:103], v[178:179], v[166:167], v[100:103] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[104:107], v[178:179], v[172:173], v[104:107] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[108:111], v[178:179], v[174:175], v[108:111] lit lts\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:8192 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[112:115], v[180:181], v[160:161], v[112:115] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[116:119], v[180:181], v[162:163], v[116:119] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[120:123], v[180:181], v[168:169], v[120:123] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[124:127], v[180:181], v[170:171], v[124:127] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[112:115], v[182:183], v[164:165], v[112:115] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[116:119], v[182:183], v[166:167], v[116:119] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[120:123], v[182:183], v[172:173], v[120:123] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[124:127], v[182:183], v[174:175], v[124:127] lit lts\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:9216 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[128:131], v[176:177], v[160:161], v[128:131] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[132:135], v[176:177], v[162:163], v[132:135] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[136:139], v[176:177], v[168:169], v[136:139] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[140:143], v[176:177], v[170:171], v[140:143] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[128:131], v[178:179], v[164:165], v[128:131] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[132:135], v[178:179], v[166:167], v[132:135] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[136:139], v[178:179], v[172:173], v[136:139] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[140:143], v[178:179], v[174:175], v[140:143] lit lts\n\t"
                "s_waitcnt lgkmcnt(0)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[144:147], v[180:181], v[160:161], v[144:147] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[148:151], v[180:181], v[162:163], v[148:151] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[152:155], v[180:181], v[168:169], v[152:155] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[156:159], v[180:181], v[170:171], v[156:159] lit lts\n\t"
                "buffer_load_dwordx4 v[160:163], v184, %[bres], s45 offen\n\t"
                "buffer_load_dwordx4 v[168:171], v184, %[bres], s46 offen\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[144:147], v[182:183], v[164:165], v[144:147] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[148:151], v[182:183], v[166:167], v[148:151] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[152:155], v[182:183], v[172:173], v[152:155] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[156:159], v[182:183], v[174:175], v[156:159] lit lts\n\t"
                "s_sub_u32 s44, s44, 1\n\t"
                "s_waitcnt vmcnt(2)\n\t"
                "s_barrier\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:10240 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:11264 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_cmp_eq_u32 s44, 1\n\t"
                "s_cbranch_scc1 4f\n\t"
                "s_cmp_ge_u32 %[wave], 5\n\t"
                "s_cbranch_scc1 1f\n\t"
                "s_nop 0\n\t"
                "matrix_load_64x32_b8 s[40:43], %[d0], moffset:0 t lds\n\t"
                "s_add_u32 s40, s40, 64\n\t"
                "s_addc_u32 s41, s41, 0\n\t"
                "1:\n\t"
                "s_add_u32 s45, s45, 163840\n\t"
                "s_add_u32 s46, s45, 1024\n\t"
                "4:\n\t"
                "v_bfrev_b32 v167, v163\n\t"
                "v_and_b32 v166, s47, v163\n\t"
                "v_and_b32 v167, s47, v167\n\t"
                "v_bfrev_b32 v165, v161\n\t"
                "v_and_b32 v164, s47, v161\n\t"
                "v_and_b32 v165, s47, v165\n\t"
                "v_bfrev_b32 v163, v162\n\t"
                "v_and_b32 v162, s47, v162\n\t"
                "v_and_b32 v163, s47, v163\n\t"
                "v_bfrev_b32 v161, v160\n\t"
                "v_and_b32 v160, s47, v160\n\t"
                "v_and_b32 v161, s47, v161\n\t"
                "v_bfrev_b32 v175, v171\n\t"
                "v_and_b32 v174, s47, v171\n\t"
                "v_and_b32 v175, s47, v175\n\t"
                "v_bfrev_b32 v173, v169\n\t"
                "v_and_b32 v172, s47, v169\n\t"
                "v_and_b32 v173, s47, v173\n\t"
                "v_bfrev_b32 v171, v170\n\t"
                "v_and_b32 v170, s47, v170\n\t"
                "v_and_b32 v171, s47, v171\n\t"
                "v_bfrev_b32 v169, v168\n\t"
                "v_and_b32 v168, s47, v168\n\t"
                "v_and_b32 v169, s47, v169\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[0:3], v[176:177], v[160:161], v[0:3] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[4:7], v[176:177], v[162:163], v[4:7] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[8:11], v[176:177], v[168:169], v[8:11] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[12:15], v[176:177], v[170:171], v[12:15] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[0:3], v[178:179], v[164:165], v[0:3] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[4:7], v[178:179], v[166:167], v[4:7] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[8:11], v[178:179], v[172:173], v[8:11] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[12:15], v[178:179], v[174:175], v[12:15] lit lts\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:12288 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[16:19], v[180:181], v[160:161], v[16:19] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[20:23], v[180:181], v[162:163], v[20:23] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[24:27], v[180:181], v[168:169], v[24:27] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[28:31], v[180:181], v[170:171], v[28:31] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[16:19], v[182:183], v[164:165], v[16:19] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[20:23], v[182:183], v[166:167], v[20:23] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[24:27], v[182:183], v[172:173], v[24:27] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[28:31], v[182:183], v[174:175], v[28:31] lit lts\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:13312 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[32:35], v[176:177], v[160:161], v[32:35] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[36:39], v[176:177], v[162:163], v[36:39] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[40:43], v[176:177], v[168:169], v[40:43] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[44:47], v[176:177], v[170:171], v[44:47] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[32:35], v[178:179], v[164:165], v[32:35] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[36:39], v[178:179], v[166:167], v[36:39] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[40:43], v[178:179], v[172:173], v[40:43] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[44:47], v[178:179], v[174:175], v[44:47] lit lts\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:14336 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[48:51], v[180:181], v[160:161], v[48:51] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[52:55], v[180:181], v[162:163], v[52:55] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[56:59], v[180:181], v[168:169], v[56:59] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[60:63], v[180:181], v[170:171], v[60:63] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[48:51], v[182:183], v[164:165], v[48:51] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[52:55], v[182:183], v[166:167], v[52:55] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[56:59], v[182:183], v[172:173], v[56:59] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[60:63], v[182:183], v[174:175], v[60:63] lit lts\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:15360 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[64:67], v[176:177], v[160:161], v[64:67] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[68:71], v[176:177], v[162:163], v[68:71] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[72:75], v[176:177], v[168:169], v[72:75] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[76:79], v[176:177], v[170:171], v[76:79] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[64:67], v[178:179], v[164:165], v[64:67] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[68:71], v[178:179], v[166:167], v[68:71] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[72:75], v[178:179], v[172:173], v[72:75] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[76:79], v[178:179], v[174:175], v[76:79] lit lts\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:16384 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[80:83], v[180:181], v[160:161], v[80:83] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[84:87], v[180:181], v[162:163], v[84:87] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[88:91], v[180:181], v[168:169], v[88:91] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[92:95], v[180:181], v[170:171], v[92:95] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[80:83], v[182:183], v[164:165], v[80:83] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[84:87], v[182:183], v[166:167], v[84:87] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[88:91], v[182:183], v[172:173], v[88:91] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[92:95], v[182:183], v[174:175], v[92:95] lit lts\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:17408 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[96:99], v[176:177], v[160:161], v[96:99] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[100:103], v[176:177], v[162:163], v[100:103] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[104:107], v[176:177], v[168:169], v[104:107] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[108:111], v[176:177], v[170:171], v[108:111] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[96:99], v[178:179], v[164:165], v[96:99] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[100:103], v[178:179], v[166:167], v[100:103] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[104:107], v[178:179], v[172:173], v[104:107] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[108:111], v[178:179], v[174:175], v[108:111] lit lts\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:18432 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[112:115], v[180:181], v[160:161], v[112:115] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[116:119], v[180:181], v[162:163], v[116:119] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[120:123], v[180:181], v[168:169], v[120:123] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[124:127], v[180:181], v[170:171], v[124:127] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[112:115], v[182:183], v[164:165], v[112:115] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[116:119], v[182:183], v[166:167], v[116:119] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[120:123], v[182:183], v[172:173], v[120:123] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[124:127], v[182:183], v[174:175], v[124:127] lit lts\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:19456 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[128:131], v[176:177], v[160:161], v[128:131] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[132:135], v[176:177], v[162:163], v[132:135] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[136:139], v[176:177], v[168:169], v[136:139] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[140:143], v[176:177], v[170:171], v[140:143] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[128:131], v[178:179], v[164:165], v[128:131] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[132:135], v[178:179], v[166:167], v[132:135] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[136:139], v[178:179], v[172:173], v[136:139] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[140:143], v[178:179], v[174:175], v[140:143] lit lts\n\t"
                "s_waitcnt lgkmcnt(0)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[144:147], v[180:181], v[160:161], v[144:147] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[148:151], v[180:181], v[162:163], v[148:151] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[152:155], v[180:181], v[168:169], v[152:155] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[156:159], v[180:181], v[170:171], v[156:159] lit lts\n\t"
                "s_cmp_eq_u32 s44, 1\n\t"
                "s_cbranch_scc1 6f\n\t"
                "buffer_load_dwordx4 v[160:163], v184, %[bres], s45 offen\n\t"
                "buffer_load_dwordx4 v[168:171], v184, %[bres], s46 offen\n\t"
                "6:\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[144:147], v[182:183], v[164:165], v[144:147] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[148:151], v[182:183], v[166:167], v[148:151] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[152:155], v[182:183], v[172:173], v[152:155] lit lts\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[156:159], v[182:183], v[174:175], v[156:159] lit lts\n\t"
                "s_sub_u32 s44, s44, 1\n\t"
                "s_cmp_eq_u32 s44, 0\n\t"
                "s_cbranch_scc1 7f\n\t"
                "s_waitcnt vmcnt(2)\n\t"
                "s_barrier\n\t"
                "s_branch 2b\n\t"
                "7:\n\t"
                "s_waitcnt vmcnt(0) lgkmcnt(0)\n\t"
                "s_nop 1\n\t"
                : "={v[0:15]}"(panel0), "={v[16:31]}"(panel1), "={v[32:47]}"(panel2), "={v[48:63]}"(panel3), "={v[64:79]}"(panel4), "={v[80:95]}"(panel5), "={v[96:111]}"(panel6), "={v[112:127]}"(panel7), "={v[128:143]}"(panel8), "={v[144:159]}"(panel9)
                : [addr] "s"(addr), [base] "s"(base), [ctrl] "s"(ctrl), [wave] "s"(w),
                  [d0] "s"(d0), [d1] "s"(d1), [bres] "s"(p.b_resource), [ra] "s"(ra)
                : "memory","scc","vcc","m0","s40", "s41", "s42", "s43", "s44", "s45", "s46", "s47", "s48", "s49", "v160", "v161", "v162", "v163", "v164", "v165", "v166", "v167", "v168", "v169", "v170", "v171", "v172", "v173", "v174", "v175", "v176", "v177", "v178", "v179", "v180", "v181", "v182", "v183", "v184", "v185", "v186");
        } else {
            asm volatile(
                "s_waitcnt vmcnt(0) lgkmcnt(0)\n\t"
                "s_mov_b32 m0, %[base]\n\t"
                "s_mov_b64 s[40:41], %[addr]\n\t"
                "s_and_b32 s41, s41, 0xffff\n\t"
                "s_mov_b32 s42, 5120\n\t"
                "s_mov_b32 s43, %[ctrl]\n\t"
                "s_mov_b32 s44, 80\n\t"
                "s_lshl_b32 s45, %[wave], 10\n\t"
                "s_add_u32 s46, s45, 8192\n\t"
                "s_mov_b32 s47, 0x8e8e8e8e\n\t"
                "v_mbcnt_lo_u32_b32 v184, -1, 0\n\t"
                "v_mbcnt_hi_u32_b32 v184, -1, v184\n\t"
                "v_lshlrev_b32 v184, 4, v184\n\t"
                "s_cmp_ge_u32 %[wave], 5\n\t"
                "s_cbranch_scc1 1f\n\t"
                "s_nop 0\n\t"
                "matrix_load_64x32_b8 s[40:43], %[d0], moffset:0 t lds\n\t"
                "s_add_u32 s40, s40, 64\n\t"
                "s_addc_u32 s41, s41, 0\n\t"
                "1:\n\t"
                "buffer_load_dwordx4 v[160:163], v184, %[bres], s45 offen\n\t"
                "buffer_load_dwordx4 v[168:171], v184, %[bres], s46 offen\n\t"
                DG_W8_ZERO(DG_W8_PAIRS0)
                DG_W8_ZERO(DG_W8_PAIRS1)
                DG_W8_ZERO(DG_W8_PAIRS2)
                DG_W8_ZERO(DG_W8_PAIRS3)
                DG_W8_ZERO(DG_W8_PAIRS4)
                DG_W8_ZERO(DG_W8_PAIRS5)
                DG_W8_ZERO(DG_W8_PAIRS6)
                DG_W8_ZERO(DG_W8_PAIRS7)
                DG_W8_ZERO(DG_W8_PAIRS8)
                DG_W8_ZERO(DG_W8_PAIRS9)
                "s_waitcnt vmcnt(2)\n\t"
                "s_barrier\n\t"
                "2:\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:0 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:1024 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_cmp_ge_u32 %[wave], 5\n\t"
                "s_cbranch_scc1 1f\n\t"
                "s_nop 0\n\t"
                "matrix_load_64x32_b8 s[40:43], %[d1], moffset:0 t lds\n\t"
                "s_add_u32 s40, s40, 64\n\t"
                "s_addc_u32 s41, s41, 0\n\t"
                "1:\n\t"
                "s_add_u32 s45, s45, 147456\n\t"
                "s_add_u32 s46, s45, 8192\n\t"
                "v_bfrev_b32 v167, v163\n\t"
                "v_and_b32 v166, s47, v163\n\t"
                "v_and_b32 v167, s47, v167\n\t"
                "v_bfrev_b32 v165, v161\n\t"
                "v_and_b32 v164, s47, v161\n\t"
                "v_and_b32 v165, s47, v165\n\t"
                "v_bfrev_b32 v163, v162\n\t"
                "v_and_b32 v162, s47, v162\n\t"
                "v_and_b32 v163, s47, v163\n\t"
                "v_bfrev_b32 v161, v160\n\t"
                "v_and_b32 v160, s47, v160\n\t"
                "v_and_b32 v161, s47, v161\n\t"
                "v_bfrev_b32 v175, v171\n\t"
                "v_and_b32 v174, s47, v171\n\t"
                "v_and_b32 v175, s47, v175\n\t"
                "v_bfrev_b32 v173, v169\n\t"
                "v_and_b32 v172, s47, v169\n\t"
                "v_and_b32 v173, s47, v173\n\t"
                "v_bfrev_b32 v171, v170\n\t"
                "v_and_b32 v170, s47, v170\n\t"
                "v_and_b32 v171, s47, v171\n\t"
                "v_bfrev_b32 v169, v168\n\t"
                "v_and_b32 v168, s47, v168\n\t"
                "v_and_b32 v169, s47, v169\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[0:3], v[176:177], v[160:161], v[0:3]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[4:7], v[176:177], v[162:163], v[4:7]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[8:11], v[176:177], v[168:169], v[8:11]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[12:15], v[176:177], v[170:171], v[12:15]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[0:3], v[178:179], v[164:165], v[0:3]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[4:7], v[178:179], v[166:167], v[4:7]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[8:11], v[178:179], v[172:173], v[8:11]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[12:15], v[178:179], v[174:175], v[12:15]\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:2048 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[16:19], v[180:181], v[160:161], v[16:19]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[20:23], v[180:181], v[162:163], v[20:23]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[24:27], v[180:181], v[168:169], v[24:27]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[28:31], v[180:181], v[170:171], v[28:31]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[16:19], v[182:183], v[164:165], v[16:19]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[20:23], v[182:183], v[166:167], v[20:23]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[24:27], v[182:183], v[172:173], v[24:27]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[28:31], v[182:183], v[174:175], v[28:31]\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:3072 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[32:35], v[176:177], v[160:161], v[32:35]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[36:39], v[176:177], v[162:163], v[36:39]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[40:43], v[176:177], v[168:169], v[40:43]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[44:47], v[176:177], v[170:171], v[44:47]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[32:35], v[178:179], v[164:165], v[32:35]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[36:39], v[178:179], v[166:167], v[36:39]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[40:43], v[178:179], v[172:173], v[40:43]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[44:47], v[178:179], v[174:175], v[44:47]\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:4096 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[48:51], v[180:181], v[160:161], v[48:51]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[52:55], v[180:181], v[162:163], v[52:55]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[56:59], v[180:181], v[168:169], v[56:59]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[60:63], v[180:181], v[170:171], v[60:63]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[48:51], v[182:183], v[164:165], v[48:51]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[52:55], v[182:183], v[166:167], v[52:55]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[56:59], v[182:183], v[172:173], v[56:59]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[60:63], v[182:183], v[174:175], v[60:63]\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:5120 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[64:67], v[176:177], v[160:161], v[64:67]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[68:71], v[176:177], v[162:163], v[68:71]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[72:75], v[176:177], v[168:169], v[72:75]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[76:79], v[176:177], v[170:171], v[76:79]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[64:67], v[178:179], v[164:165], v[64:67]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[68:71], v[178:179], v[166:167], v[68:71]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[72:75], v[178:179], v[172:173], v[72:75]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[76:79], v[178:179], v[174:175], v[76:79]\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:6144 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[80:83], v[180:181], v[160:161], v[80:83]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[84:87], v[180:181], v[162:163], v[84:87]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[88:91], v[180:181], v[168:169], v[88:91]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[92:95], v[180:181], v[170:171], v[92:95]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[80:83], v[182:183], v[164:165], v[80:83]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[84:87], v[182:183], v[166:167], v[84:87]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[88:91], v[182:183], v[172:173], v[88:91]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[92:95], v[182:183], v[174:175], v[92:95]\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:7168 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[96:99], v[176:177], v[160:161], v[96:99]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[100:103], v[176:177], v[162:163], v[100:103]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[104:107], v[176:177], v[168:169], v[104:107]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[108:111], v[176:177], v[170:171], v[108:111]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[96:99], v[178:179], v[164:165], v[96:99]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[100:103], v[178:179], v[166:167], v[100:103]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[104:107], v[178:179], v[172:173], v[104:107]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[108:111], v[178:179], v[174:175], v[108:111]\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:8192 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[112:115], v[180:181], v[160:161], v[112:115]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[116:119], v[180:181], v[162:163], v[116:119]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[120:123], v[180:181], v[168:169], v[120:123]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[124:127], v[180:181], v[170:171], v[124:127]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[112:115], v[182:183], v[164:165], v[112:115]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[116:119], v[182:183], v[166:167], v[116:119]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[120:123], v[182:183], v[172:173], v[120:123]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[124:127], v[182:183], v[174:175], v[124:127]\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:9216 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[128:131], v[176:177], v[160:161], v[128:131]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[132:135], v[176:177], v[162:163], v[132:135]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[136:139], v[176:177], v[168:169], v[136:139]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[140:143], v[176:177], v[170:171], v[140:143]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[128:131], v[178:179], v[164:165], v[128:131]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[132:135], v[178:179], v[166:167], v[132:135]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[136:139], v[178:179], v[172:173], v[136:139]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[140:143], v[178:179], v[174:175], v[140:143]\n\t"
                "s_waitcnt lgkmcnt(0)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[144:147], v[180:181], v[160:161], v[144:147]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[148:151], v[180:181], v[162:163], v[148:151]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[152:155], v[180:181], v[168:169], v[152:155]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[156:159], v[180:181], v[170:171], v[156:159]\n\t"
                "buffer_load_dwordx4 v[160:163], v184, %[bres], s45 offen\n\t"
                "buffer_load_dwordx4 v[168:171], v184, %[bres], s46 offen\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[144:147], v[182:183], v[164:165], v[144:147]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[148:151], v[182:183], v[166:167], v[148:151]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[152:155], v[182:183], v[172:173], v[152:155]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[156:159], v[182:183], v[174:175], v[156:159]\n\t"
                "s_sub_u32 s44, s44, 1\n\t"
                "s_waitcnt vmcnt(2)\n\t"
                "s_barrier\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:10240 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:11264 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_cmp_eq_u32 s44, 1\n\t"
                "s_cbranch_scc1 4f\n\t"
                "s_cmp_ge_u32 %[wave], 5\n\t"
                "s_cbranch_scc1 1f\n\t"
                "s_nop 0\n\t"
                "matrix_load_64x32_b8 s[40:43], %[d0], moffset:0 t lds\n\t"
                "s_add_u32 s40, s40, 64\n\t"
                "s_addc_u32 s41, s41, 0\n\t"
                "1:\n\t"
                "s_add_u32 s45, s45, 147456\n\t"
                "s_add_u32 s46, s45, 8192\n\t"
                "4:\n\t"
                "v_bfrev_b32 v167, v163\n\t"
                "v_and_b32 v166, s47, v163\n\t"
                "v_and_b32 v167, s47, v167\n\t"
                "v_bfrev_b32 v165, v161\n\t"
                "v_and_b32 v164, s47, v161\n\t"
                "v_and_b32 v165, s47, v165\n\t"
                "v_bfrev_b32 v163, v162\n\t"
                "v_and_b32 v162, s47, v162\n\t"
                "v_and_b32 v163, s47, v163\n\t"
                "v_bfrev_b32 v161, v160\n\t"
                "v_and_b32 v160, s47, v160\n\t"
                "v_and_b32 v161, s47, v161\n\t"
                "v_bfrev_b32 v175, v171\n\t"
                "v_and_b32 v174, s47, v171\n\t"
                "v_and_b32 v175, s47, v175\n\t"
                "v_bfrev_b32 v173, v169\n\t"
                "v_and_b32 v172, s47, v169\n\t"
                "v_and_b32 v173, s47, v173\n\t"
                "v_bfrev_b32 v171, v170\n\t"
                "v_and_b32 v170, s47, v170\n\t"
                "v_and_b32 v171, s47, v171\n\t"
                "v_bfrev_b32 v169, v168\n\t"
                "v_and_b32 v168, s47, v168\n\t"
                "v_and_b32 v169, s47, v169\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[0:3], v[176:177], v[160:161], v[0:3]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[4:7], v[176:177], v[162:163], v[4:7]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[8:11], v[176:177], v[168:169], v[8:11]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[12:15], v[176:177], v[170:171], v[12:15]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[0:3], v[178:179], v[164:165], v[0:3]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[4:7], v[178:179], v[166:167], v[4:7]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[8:11], v[178:179], v[172:173], v[8:11]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[12:15], v[178:179], v[174:175], v[12:15]\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:12288 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[16:19], v[180:181], v[160:161], v[16:19]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[20:23], v[180:181], v[162:163], v[20:23]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[24:27], v[180:181], v[168:169], v[24:27]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[28:31], v[180:181], v[170:171], v[28:31]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[16:19], v[182:183], v[164:165], v[16:19]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[20:23], v[182:183], v[166:167], v[20:23]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[24:27], v[182:183], v[172:173], v[24:27]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[28:31], v[182:183], v[174:175], v[28:31]\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:13312 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[32:35], v[176:177], v[160:161], v[32:35]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[36:39], v[176:177], v[162:163], v[36:39]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[40:43], v[176:177], v[168:169], v[40:43]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[44:47], v[176:177], v[170:171], v[44:47]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[32:35], v[178:179], v[164:165], v[32:35]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[36:39], v[178:179], v[166:167], v[36:39]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[40:43], v[178:179], v[172:173], v[40:43]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[44:47], v[178:179], v[174:175], v[44:47]\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:14336 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[48:51], v[180:181], v[160:161], v[48:51]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[52:55], v[180:181], v[162:163], v[52:55]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[56:59], v[180:181], v[168:169], v[56:59]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[60:63], v[180:181], v[170:171], v[60:63]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[48:51], v[182:183], v[164:165], v[48:51]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[52:55], v[182:183], v[166:167], v[52:55]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[56:59], v[182:183], v[172:173], v[56:59]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[60:63], v[182:183], v[174:175], v[60:63]\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:15360 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[64:67], v[176:177], v[160:161], v[64:67]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[68:71], v[176:177], v[162:163], v[68:71]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[72:75], v[176:177], v[168:169], v[72:75]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[76:79], v[176:177], v[170:171], v[76:79]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[64:67], v[178:179], v[164:165], v[64:67]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[68:71], v[178:179], v[166:167], v[68:71]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[72:75], v[178:179], v[172:173], v[72:75]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[76:79], v[178:179], v[174:175], v[76:79]\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:16384 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[80:83], v[180:181], v[160:161], v[80:83]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[84:87], v[180:181], v[162:163], v[84:87]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[88:91], v[180:181], v[168:169], v[88:91]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[92:95], v[180:181], v[170:171], v[92:95]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[80:83], v[182:183], v[164:165], v[80:83]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[84:87], v[182:183], v[166:167], v[84:87]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[88:91], v[182:183], v[172:173], v[88:91]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[92:95], v[182:183], v[174:175], v[92:95]\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:17408 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[96:99], v[176:177], v[160:161], v[96:99]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[100:103], v[176:177], v[162:163], v[100:103]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[104:107], v[176:177], v[168:169], v[104:107]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[108:111], v[176:177], v[170:171], v[108:111]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[96:99], v[178:179], v[164:165], v[96:99]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[100:103], v[178:179], v[166:167], v[100:103]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[104:107], v[178:179], v[172:173], v[104:107]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[108:111], v[178:179], v[174:175], v[108:111]\n\t"
                "ds_read_matrix_trans_format v[176:179], m0 offset:18432 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[112:115], v[180:181], v[160:161], v[112:115]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[116:119], v[180:181], v[162:163], v[116:119]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[120:123], v[180:181], v[168:169], v[120:123]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[124:127], v[180:181], v[170:171], v[124:127]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[112:115], v[182:183], v[164:165], v[112:115]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[116:119], v[182:183], v[166:167], v[116:119]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[120:123], v[182:183], v[172:173], v[120:123]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[124:127], v[182:183], v[174:175], v[124:127]\n\t"
                "ds_read_matrix_trans_format v[180:183], m0 offset:19456 element:0x1 row:0x3 col:0x1 alt:0x0\n\t"
                "s_waitcnt lgkmcnt(1)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[128:131], v[176:177], v[160:161], v[128:131]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[132:135], v[176:177], v[162:163], v[132:135]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[136:139], v[176:177], v[168:169], v[136:139]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[140:143], v[176:177], v[170:171], v[140:143]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[128:131], v[178:179], v[164:165], v[128:131]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[132:135], v[178:179], v[166:167], v[132:135]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[136:139], v[178:179], v[172:173], v[136:139]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[140:143], v[178:179], v[174:175], v[140:143]\n\t"
                "s_waitcnt lgkmcnt(0)\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[144:147], v[180:181], v[160:161], v[144:147]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[148:151], v[180:181], v[162:163], v[148:151]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[152:155], v[180:181], v[168:169], v[152:155]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[156:159], v[180:181], v[170:171], v[156:159]\n\t"
                "s_cmp_eq_u32 s44, 1\n\t"
                "s_cbranch_scc1 6f\n\t"
                "buffer_load_dwordx4 v[160:163], v184, %[bres], s45 offen\n\t"
                "buffer_load_dwordx4 v[168:171], v184, %[bres], s46 offen\n\t"
                "6:\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[144:147], v[182:183], v[164:165], v[144:147]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[148:151], v[182:183], v[166:167], v[148:151]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[152:155], v[182:183], v[172:173], v[152:155]\n\t"
                "v_mmac_f32_16x16x32_fp8_bf8 v[156:159], v[182:183], v[174:175], v[156:159]\n\t"
                "s_sub_u32 s44, s44, 1\n\t"
                "s_cmp_eq_u32 s44, 0\n\t"
                "s_cbranch_scc1 7f\n\t"
                "s_waitcnt vmcnt(2)\n\t"
                "s_barrier\n\t"
                "s_branch 2b\n\t"
                "7:\n\t"
                "s_waitcnt vmcnt(0) lgkmcnt(0)\n\t"
                "s_nop 1\n\t"
                : "={v[0:15]}"(panel0), "={v[16:31]}"(panel1), "={v[32:47]}"(panel2), "={v[48:63]}"(panel3), "={v[64:79]}"(panel4), "={v[80:95]}"(panel5), "={v[96:111]}"(panel6), "={v[112:127]}"(panel7), "={v[128:143]}"(panel8), "={v[144:159]}"(panel9)
                : [addr] "s"(addr), [base] "s"(base), [ctrl] "s"(ctrl), [wave] "s"(w),
                  [d0] "s"(d0), [d1] "s"(d1), [bres] "s"(p.b_resource)
                : "memory","scc","vcc","m0","s40", "s41", "s42", "s43", "s44", "s45", "s46", "s47", "s48", "s49", "v160", "v161", "v162", "v163", "v164", "v165", "v166", "v167", "v168", "v169", "v170", "v171", "v172", "v173", "v174", "v175", "v176", "v177", "v178", "v179", "v180", "v181", "v182", "v183", "v184", "v185", "v186");
        }
        c[0][0] = {panel0[0], panel0[1], panel0[2], panel0[3]};
        c[0][1] = {panel0[4], panel0[5], panel0[6], panel0[7]};
        c[1][0] = {panel0[8], panel0[9], panel0[10], panel0[11]};
        c[1][1] = {panel0[12], panel0[13], panel0[14], panel0[15]};
        c[0][2] = {panel1[0], panel1[1], panel1[2], panel1[3]};
        c[0][3] = {panel1[4], panel1[5], panel1[6], panel1[7]};
        c[1][2] = {panel1[8], panel1[9], panel1[10], panel1[11]};
        c[1][3] = {panel1[12], panel1[13], panel1[14], panel1[15]};
        c[0][4] = {panel2[0], panel2[1], panel2[2], panel2[3]};
        c[0][5] = {panel2[4], panel2[5], panel2[6], panel2[7]};
        c[1][4] = {panel2[8], panel2[9], panel2[10], panel2[11]};
        c[1][5] = {panel2[12], panel2[13], panel2[14], panel2[15]};
        c[0][6] = {panel3[0], panel3[1], panel3[2], panel3[3]};
        c[0][7] = {panel3[4], panel3[5], panel3[6], panel3[7]};
        c[1][6] = {panel3[8], panel3[9], panel3[10], panel3[11]};
        c[1][7] = {panel3[12], panel3[13], panel3[14], panel3[15]};
        c[0][8] = {panel4[0], panel4[1], panel4[2], panel4[3]};
        c[0][9] = {panel4[4], panel4[5], panel4[6], panel4[7]};
        c[1][8] = {panel4[8], panel4[9], panel4[10], panel4[11]};
        c[1][9] = {panel4[12], panel4[13], panel4[14], panel4[15]};
        c[0][10] = {panel5[0], panel5[1], panel5[2], panel5[3]};
        c[0][11] = {panel5[4], panel5[5], panel5[6], panel5[7]};
        c[1][10] = {panel5[8], panel5[9], panel5[10], panel5[11]};
        c[1][11] = {panel5[12], panel5[13], panel5[14], panel5[15]};
        c[0][12] = {panel6[0], panel6[1], panel6[2], panel6[3]};
        c[0][13] = {panel6[4], panel6[5], panel6[6], panel6[7]};
        c[1][12] = {panel6[8], panel6[9], panel6[10], panel6[11]};
        c[1][13] = {panel6[12], panel6[13], panel6[14], panel6[15]};
        c[0][14] = {panel7[0], panel7[1], panel7[2], panel7[3]};
        c[0][15] = {panel7[4], panel7[5], panel7[6], panel7[7]};
        c[1][14] = {panel7[8], panel7[9], panel7[10], panel7[11]};
        c[1][15] = {panel7[12], panel7[13], panel7[14], panel7[15]};
        c[0][16] = {panel8[0], panel8[1], panel8[2], panel8[3]};
        c[0][17] = {panel8[4], panel8[5], panel8[6], panel8[7]};
        c[1][16] = {panel8[8], panel8[9], panel8[10], panel8[11]};
        c[1][17] = {panel8[12], panel8[13], panel8[14], panel8[15]};
        c[0][18] = {panel9[0], panel9[1], panel9[2], panel9[3]};
        c[0][19] = {panel9[4], panel9[5], panel9[6], panel9[7]};
        c[1][18] = {panel9[8], panel9[9], panel9[10], panel9[11]};
        c[1][19] = {panel9[12], panel9[13], panel9[14], panel9[15]};
        return;
    }
#endif
    // The generic W8 kernel loads the ninth M16 directly into VGPRs.
    const auto ninth_resource = wfp4a8_b_resource(reinterpret_cast<const char*>(input));
    const uint32_t ninth_a = ninth_row * K + (k_group << 4);
    uint32_t bf8_mask;
    asm("s_mov_b32 %0, 0x8e8e8e8e" : "=s"(bf8_mask));

    // An M32 K64 stage needs 2 KiB. Up to eight such stages fit in the
    // same allocation as two M128 K64 stages.
    constexpr bool kUseM80 = kVariant == PrefillVariant::LinearM80;
    constexpr bool kMatrix9 = M16Tiles >= 9 && kMlsNine<kVariant, Groupwise>;
    constexpr bool kNinthInLds = M16Tiles >= 9 && uses_matrix(kVariant);
    // Two K64 steps fit per bank for prefill tails up to M64.
    // The K-group rescale stays at each fourth step.
    constexpr bool kShortTail = uses_matrix(kVariant) && M16Tiles <= 4;
    constexpr int kBatch = kUseM80 ? (M16Tiles <= 2 ? 4 : 2) : (kShortTail ? 2 : 1);
    constexpr int kStageBytes = M16Tiles == 10 ? 10240 : kNinthInLds ? kAStageBytesM144
        : (kBatch == 1 ? kAStageBytes : M16Tiles * 1024);
    static_assert(!kShortTail || kBatch * kStageBytes <= kAStageBytes);
    constexpr int kRatioRows = M16Tiles == 10 ? 160 : kUseM80 ? kM80 : kMaxM;
    static_assert(K % (64 * kBatch) == 0);
    static_assert(!kUseM80 || 2 * kBatch * kStageBytes <= 4 * kM80 * 64);
#if defined(__gfx938__)
    constexpr bool kMatrix = M16Tiles == 8 && kMatrixLayout<kVariant, Groupwise>;
    vec4_uint ar{};
    uint32_t adst[2]{};
    if constexpr (kMatrix9) {
        static_assert(kNinthInLds && kBatch == 1 && kRatioRows == M16Tiles * 16);
        // M144 has 129..144 valid rows. Five fixed loader waves own the
        // same rows for every K64. Inactive waves never form out-of-range pointers.
        const int first = wave < 5 ? wave * 32 : 0;
        const uint64_t address = reinterpret_cast<uint64_t>(input + first * K);
        const uint32_t ctrl = M16Tiles == 10
            ? ((3u << 16) | (wave == 4 ? (uint32_t(160 - valid_m) << 8) : 0u))
            : (wave == 4 ? (uint32_t(144 - valid_m) << 8) : (3u << 16));
        ar = vec4_uint{
            uint32_t(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address))),
            uint32_t(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address >> 32) & 0xffffu)),
            uint32_t(K), uint32_t(__builtin_amdgcn_readfirstlane(ctrl))};
        const uint32_t base = uint32_t(__builtin_amdgcn_readfirstlane(lds_base)) | 0x80000000u;
        adst[0] = base + first * 64u;
        adst[1] = adst[0] + M16Tiles * 1024u;
        asm volatile("s_mov_b32 m0, %3\n\ts_nop 0"
                     : "+s"(ar), "+s"(adst[0]), "+s"(adst[1]) : "s"(base) : "m0","memory");
    }
    if constexpr (kMatrix) {
        const int first = (wave & 3) * 32;
        const int pad = min(32, max(0, first + 32 - valid_m));
        const int safe = first < valid_m ? first : 0;
        const uint64_t address = reinterpret_cast<uint64_t>(input + safe * K);
        const uint32_t ctrl = (3u << 16) | (uint32_t(pad) << 8);
        ar = vec4_uint{
            uint32_t(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address))),
            uint32_t(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address >> 32) & 0xffffu)),
            uint32_t(K), uint32_t(__builtin_amdgcn_readfirstlane(ctrl))};
        const uint32_t base = uint32_t(__builtin_amdgcn_readfirstlane(lds_base)) | 0x80000000u;
        adst[0] = base + (wave & 3) * 2048u;
        adst[1] = adst[0] + 8192u;
        asm volatile("s_mov_b32 m0, %3\n\ts_nop 0"
                     : "+s"(ar), "+s"(adst[0]), "+s"(adst[1]) : "s"(base) : "m0","memory");
    }
#else
    constexpr bool kMatrix = false;
#endif
    Packed buffers[kBatch][2];
    auto load_a_group = [&]<int Base>(int stage) {
#if defined(__gfx938__)
        if constexpr (kMatrix9) {
            static_assert(Base < 2);
            if (wave >= 5)
                return;
            if (M16Tiles == 9 && wave == 4) {
                asm volatile("s_nop 0\n\tmatrix_load_64x16_b8 %0, %1, moffset:0 t lds"
                             : "+s"(ar) : "s"(adst[Base]) : "memory");
            } else {
                asm volatile("s_nop 0\n\tmatrix_load_64x32_b8 %0, %1, moffset:0 t lds"
                             : "+s"(ar) : "s"(adst[Base]) : "memory");
            }
            const uint64_t next = ((uint64_t(ar[1]) << 32) | uint64_t(ar[0])) + 64;
            ar[0] = uint32_t(next);
            ar[1] = uint32_t(next >> 32);
            return;
        }
        if constexpr (kMatrix) {
            static_assert(kStageBytes == 8192 && Base < 2);
            // This is a wave-uniform branch. Four waves own the same
            // M32 stripes across all K64 steps. All eight waves still
            // execute the same LDS reads, MMACs and barriers.
            if ((wave >> 2) != 0)
                return;
            asm volatile("s_nop 0\n\tmatrix_load_64x32_b8 %0, %1, moffset:0 t lds"
                         : "+s"(ar) : "s"(adst[Base]) : "memory");
            const uint64_t next = ((uint64_t(ar[1]) << 32) | uint64_t(ar[0])) + 64;
            ar[0] = uint32_t(next);
            ar[1] = uint32_t(next >> 32);
            return;
        }
#endif
        load_a<Base, M16Tiles, kStageBytes>(p, stage);
        if constexpr (kBatch >= 2)
            load_a<Base + 1, M16Tiles, kStageBytes>(p, stage + 1);
        if constexpr (kBatch == 4) {
            load_a<Base + 2, M16Tiles, kStageBytes>(p, stage + 2);
            load_a<Base + 3, M16Tiles, kStageBytes>(p, stage + 3);
        }
    };
    // Stage all A loads before the two B loads per slot. The group barrier
    // may leave B outstanding, so the first slot drains VMEM before decoding.
    if constexpr (kMatrix || kMatrix9) {
        asm volatile("v_mbcnt_lo_u32_b32 %0, -1, 0\n\t"
                     "v_mbcnt_hi_u32_b32 %0, -1, %0\n\t"
                     "v_lshlrev_b32 %0, 4, %0"
                     : "=&v"(p.b_global) :: "memory");
    }
    if constexpr (kMatrix && kCombine != CombineType::Bf16) {
        // The packed BF8 step is 16 bytes per lane, identical to the
        // explicit vaddr. Only M128 enables descriptor ADD_TID.
        p.b_resource[1] = (p.b_resource[1] & 0xffffu) | 0x00100000u;
        p.b_resource[3] = 0x00800000u;
    }

#if defined(__gfx938__)
    // Prime A and B. Only the last accumulator quartet needs clearing
    // because the initial even step uses it as every low K32 addend.
#define DG_W8_M128_INIT(K_STEP, N_STEP) \
    "s_nop 0\n\t" \
    "matrix_load_64x32_b8 s[40:43], %[d0], moffset:0 t lds\n\t" \
    "s_add_u32 s40, s40, 64\n\t" \
    "s_addc_u32 s41, s41, 0\n\t" \
    "buffer_load_dwordx4 v[168:171], off, %[bres], s45\n\t" \
    "buffer_load_dwordx4 v[172:175], off, %[bres], s46\n\t" \
    "v_mov_b64 v[124:125], 0\n\t" \
    "v_mov_b64 v[126:127], 0\n\t" \
    "s_waitcnt vmcnt(0) lgkmcnt(0)\n\t" \
    DG_W8_UNPACK(v128, v129, v168) \
    DG_W8_UNPACK(v132, v133, v169) \
    DG_W8_UNPACK(v130, v131, v170) \
    DG_W8_UNPACK(v134, v135, v171) \
    DG_W8_UNPACK(v136, v137, v172) \
    DG_W8_UNPACK(v140, v141, v173) \
    DG_W8_UNPACK(v138, v139, v174) \
    DG_W8_UNPACK(v142, v143, v175) \
    "s_add_u32 s45, s45, " #K_STEP "\n\t" \
    "buffer_load_dwordx4 v[168:171], off, %[bres], s45\n\t" \
    "s_add_u32 s46, s45, " #N_STEP "\n\t" \
    "buffer_load_dwordx4 v[172:175], off, %[bres], s46\n\t" \
    "s_barrier\n\t" \
    "s_setprio 1\n\t"

    // Waves 0..3 use LDS masks for both projections. Waves 4..7
    // use either pre-expanded BF8 weights or the generic M128 path.
    // Both paths must reach the same barrier at every K64 step.
    if constexpr (kTuneV41 && kMatrix && !Groupwise &&
                  K == 5120 && FullN == 4608 && uses_matrix(kVariant)) {
        if (__builtin_amdgcn_readfirstlane(valid_m) >= (kCache ? kCacheMinRows : 113) && wave < 4) {
            M16Panel panel0, panel1, panel2, panel3, panel4, panel5, panel6, panel7;
            const uint32_t base = __builtin_amdgcn_readfirstlane(lds_base) | 0x80000000u;
            const uint64_t addr = uint64_t(ar[0]) | (uint64_t(ar[1]) << 32);
            asm volatile(
                "s_waitcnt vmcnt(0) lgkmcnt(0)\n\t"
                "s_mov_b32 m0, %[base]\n\t"
                "s_mov_b64 s[40:41], %[addr]\n\t"
                "s_and_b32 s41, s41, 0xffff\n\t"
                "s_mov_b32 s42, 5120\n\t"
                "s_mov_b32 s43, %[ctrl]\n\t"
                "s_mov_b32 s44, 80\n\t"
                "s_lshl_b32 s45, %[wave], 10\n\t"
                "s_add_u32 s46, s45, 8192\n\t"
                "s_mov_b32 s47, 0x8e8e8e8e\n\t"
                "s_and_b32 s48, %[base], 0xffff\n\t"
                "s_add_u32 s48, s48, 16384\n\t"
                "v_mov_b32 v177, 0\n\t"
                "v_mov_b32 v176, s48\n\t"
                "s_cmp_eq_u32 %[wave], 0\n\t"
                "s_cbranch_scc0 6f\n\t"
                "s_mov_b64 s[48:49], exec\n\t"
                "s_mov_b64 exec, 1\n\t"
                "v_mov_b32 v128, s47\n\t"
                "ds_write_b32 v176, v128\n\t"
                "s_mov_b64 exec, s[48:49]\n\t"
                "6:\n\t"
                DG_W8_M128_INIT(147456, 8192)
                DG_W8_M128_EVEN("", 147456, 8192, DG_W8_INIT128, DG_W8_ROW_FROM)
                "s_branch 30f\n\t"
                "2:\n\t"
                DG_W8_M128_EVEN("", 147456, 8192, DG_W8_ACC, DG_W8_M128_ACTIVE_PANEL)
                "30:\n\t"
                "s_cmp_eq_u32 s44, 2\n\t"
                "s_cbranch_scc1 9f\n\t"
                "s_waitcnt vmcnt(2)\n\t"
                "s_barrier\n\t"
                "s_setprio 1\n\t"
                DG_W8_M128_ODD("", 147456, 8192)
                "s_sub_u32 s44, s44, 2\n\t"
                "s_waitcnt vmcnt(2)\n\t"
                "s_barrier\n\t"
                "s_setprio 1\n\t"
                "s_branch 2b\n\t"
                "9:\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_barrier\n\t"
                "s_setprio 1\n\t"
                DG_W8_M128_TAIL("")
                "7:\n\t"
                "s_setprio 0\n\t"
                "s_waitcnt vmcnt(0) lgkmcnt(0)\n\t"
                "s_nop 1\n\t"
                : DG_W8_PANEL_OUTPUTS_0_7
                : [addr] "s"(addr), [base] "s"(base), [ctrl] "s"(ar[3]), [wave] "s"(wave),
                  [weight_cache] "i"(int(kCache)),
                  [live_rows] "s"(kCache ? __builtin_amdgcn_readfirstlane(valid_m) : wave),
                  [d0] "s"(adst[0]), [d1] "s"(adst[1]), [bres] "s"(p.b_resource)
                : DG_W8_M128_CLOBBERS);
            unpack_panel(0, panel0);
            unpack_panel(1, panel1);
            unpack_panel(2, panel2);
            unpack_panel(3, panel3);
            unpack_panel(4, panel4);
            unpack_panel(5, panel5);
            unpack_panel(6, panel6);
            unpack_panel(7, panel7);
            return;
        }
    }

    if constexpr (kTuneV41 && Groupwise && kMatrix &&
                  K == 2304 && FullN == 5120 && uses_matrix(kVariant)) {
        if (__builtin_amdgcn_readfirstlane(valid_m) >= (kCache ? kCacheMinRows : 113) && wave < 4) {
            M16Panel panel0, panel1, panel2, panel3, panel4, panel5, panel6, panel7;
            const uint32_t base = __builtin_amdgcn_readfirstlane(lds_base) | 0x80000000u;
            const uint64_t addr = uint64_t(ar[0]) | (uint64_t(ar[1]) << 32);
            asm volatile(
                "s_waitcnt vmcnt(0) lgkmcnt(0)\n\t"
                "s_mov_b32 m0, %[base]\n\t"
                "s_mov_b64 s[40:41], %[addr]\n\t"
                "s_and_b32 s41, s41, 0xffff\n\t"
                "s_mov_b32 s42, 2304\n\t"
                "s_mov_b32 s43, %[ctrl]\n\t"
                "s_mov_b32 s44, 36\n\t"
                "s_lshl_b32 s45, %[wave], 11\n\t"
                "s_add_u32 s46, s45, 1024\n\t"
                "s_mov_b32 s47, 0x8e8e8e8e\n\t"
                "s_and_b32 s48, %[base], 0xffff\n\t"
                "s_add_u32 s48, s48, 16384\n\t"
                "v_mov_b32 v177, 0\n\t"
                "v_mov_b32 v176, s48\n\t"
                "s_cmp_eq_u32 %[wave], 0\n\t"
                "s_cbranch_scc0 6f\n\t"
                "s_mov_b64 s[48:49], exec\n\t"
                "s_mov_b64 exec, 1\n\t"
                "v_mov_b32 v128, s47\n\t"
                "ds_write_b32 v176, v128\n\t"
                "s_mov_b64 exec, s[48:49]\n\t"
                "6:\n\t"
                "v_mbcnt_lo_u32_b32 v178, -1, 0\n\t"
                "v_mbcnt_hi_u32_b32 v178, -1, v178\n\t"
                "v_lshrrev_b32 v178, 4, v178\n\t"
                "v_lshlrev_b32 v178, 4, v178\n\t"
                "v_add_u32_e32 v178, %[ra], v178\n\t"
                DG_W8_M128_INIT(163840, 1024)
                // At the G256 boundary, the next A slots and the retired B144
                // bank can hold four ratio vectors until the even step starts.
                DG_W8_M128_EVEN(" lit lts", 163840, 1024, DG_W8_INIT128, DG_W8_ROW_FROM)
                "s_branch 30f\n\t"
                // The odd step sets SCC with s_and. Preserve it across the barrier.
                // A nonzero remainder skips scaling until the next G256 group.
                "2:\n\t"
                "s_cbranch_scc1 6f\n\t"
                "s_waitcnt lgkmcnt(3)\n\t"
                DG_W8_SCALE(DG_W8_PAIRS0, v[160:161], v[162:163])
                "ds_read_b128 v[160:163], v178 offset:256\n\t"
                "s_waitcnt lgkmcnt(3)\n\t"
                DG_W8_SCALE(DG_W8_PAIRS1, v[164:165], v[166:167])
                "ds_read_b128 v[164:167], v178 offset:320\n\t"
                "s_waitcnt lgkmcnt(3)\n\t"
                DG_W8_SCALE(DG_W8_PAIRS2, v[144:145], v[146:147])
                "ds_read_b128 v[144:147], v178 offset:384\n\t"
                "s_waitcnt lgkmcnt(3)\n\t"
                DG_W8_SCALE(DG_W8_PAIRS3, v[148:149], v[150:151])
                "ds_read_b128 v[148:151], v178 offset:448\n\t"
                "s_waitcnt lgkmcnt(3)\n\t"
                DG_W8_SCALE(DG_W8_PAIRS4, v[160:161], v[162:163])
                "s_waitcnt lgkmcnt(2)\n\t"
                DG_W8_SCALE(DG_W8_PAIRS5, v[164:165], v[166:167])
                "s_waitcnt lgkmcnt(1)\n\t"
                DG_W8_SCALE(DG_W8_PAIRS6, v[144:145], v[146:147])
                "s_waitcnt lgkmcnt(0)\n\t"
                DG_W8_SCALE(DG_W8_PAIRS7, v[148:149], v[150:151])
                "6:\n\t"
                DG_W8_M128_EVEN(" lit lts", 163840, 1024, DG_W8_ACC, DG_W8_M128_ACTIVE_PANEL)
                "30:\n\t"
                "s_cmp_eq_u32 s44, 2\n\t"
                "s_cbranch_scc1 9f\n\t"
                "s_waitcnt vmcnt(2)\n\t"
                "s_barrier\n\t"
                "s_setprio 1\n\t"
                DG_W8_M128_ODD(" lit lts", 163840, 1024)
                "s_sub_u32 s44, s44, 2\n\t"
                "s_and_b32 s48, s44, 3\n\t"
                "s_cbranch_scc1 6f\n\t"
                "v_add_u32_e32 v178, 576, v178\n\t"
                "ds_read_b128 v[160:163], v178 offset:0\n\t"
                "ds_read_b128 v[164:167], v178 offset:64\n\t"
                "ds_read_b128 v[144:147], v178 offset:128\n\t"
                "ds_read_b128 v[148:151], v178 offset:192\n\t"
                "6:\n\t"
                "s_waitcnt vmcnt(2)\n\t"
                "s_barrier\n\t"
                "s_setprio 1\n\t"
                "s_branch 2b\n\t"
                "9:\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_barrier\n\t"
                "s_setprio 1\n\t"
                DG_W8_M128_TAIL(" lit lts")
                "7:\n\t"
                "s_setprio 0\n\t"
                "s_waitcnt vmcnt(0) lgkmcnt(0)\n\t"
                "s_nop 1\n\t"
                : DG_W8_PANEL_OUTPUTS_0_7
                : [ra] "s"(__builtin_amdgcn_readfirstlane(uint32_t(reinterpret_cast<uintptr_t>(ratios)))),
                  [addr] "s"(addr), [base] "s"(base), [ctrl] "s"(ar[3]), [wave] "s"(wave),
                  [weight_cache] "i"(int(kCache)),
                  [live_rows] "s"(kCache ? __builtin_amdgcn_readfirstlane(valid_m) : wave),
                  [d0] "s"(adst[0]), [d1] "s"(adst[1]), [bres] "s"(p.b_resource)
                : DG_W8_M128_CLOBBERS, "v178");
            unpack_panel(0, panel0);
            unpack_panel(1, panel1);
            unpack_panel(2, panel2);
            unpack_panel(3, panel3);
            unpack_panel(4, panel4);
            unpack_panel(5, panel5);
            unpack_panel(6, panel6);
            unpack_panel(7, panel7);
            return;
        }
    }

    if constexpr (kCache && kTuneV41 && kMatrix && !Groupwise &&
                  K == 5120 && FullN == 4608 && uses_matrix(kVariant)) {
        if (__builtin_amdgcn_readfirstlane(valid_m) >= kCacheMinRows && wave >= 4) {
            M16Panel panel0, panel1, panel2, panel3, panel4, panel5, panel6, panel7;
            const uint32_t base = __builtin_amdgcn_readfirstlane(lds_base) | 0x80000000u;
            const uint64_t addr = uint64_t(ar[0]) | (uint64_t(ar[1]) << 32);
            asm volatile(
                "s_waitcnt vmcnt(0) lgkmcnt(0)\n\t"
                "s_mov_b32 m0, %[base]\n\t"
                "s_mov_b64 s[40:41], %[addr]\n\t"
                "s_and_b32 s41, s41, 0xffff\n\t"
                "s_mov_b32 s42, 5120\n\t"
                "s_mov_b32 s43, %[ctrl]\n\t"
                "s_mov_b32 s44, 80\n\t"
                "s_lshl_b32 s45, %[wave], 12\n\t"
                DG_W8_M128_CACHE_INIT
                DG_W8_CACHE_SYNC
                DG_W8_M128_CACHE_EVEN("", 147456, DG_W8_INIT128, DG_W8_ROW_FROM)
                DG_W8_CACHE_SYNC
                "s_branch 30f\n\t"
                "2:\n\t"
                DG_W8_M128_CACHE_EVEN("", 147456, DG_W8_ACC, DG_W8_M128_ACTIVE_PANEL)
                DG_W8_CACHE_SYNC
                "30:\n\t"
                "s_cmp_eq_u32 s44, 2\n\t"
                "s_cbranch_scc1 9f\n\t"
                DG_W8_M128_CACHE_ODD("", 147456)
                DG_W8_CACHE_SYNC
                "s_sub_u32 s44, s44, 2\n\t"
                "s_branch 2b\n\t"
                "9:\n\t"
                DG_W8_M128_CACHE_TAIL("")
                "7:\n\t"
                "s_setprio 0\n\t"
                "s_waitcnt vmcnt(0) lgkmcnt(0)\n\t"
                "s_nop 1\n\t"
                : DG_W8_PANEL_OUTPUTS_0_7
                : [addr] "s"(addr), [base] "s"(base), [ctrl] "s"(ar[3]), [wave] "s"(wave),
                  [weight_cache] "i"(int(kCache)),
                  [live_rows] "s"(kCache ? __builtin_amdgcn_readfirstlane(valid_m) : wave),
                  [d0] "s"(adst[0]), [d1] "s"(adst[1]), [bres] "s"(p.b_resource)
                : DG_W8_M128_CLOBBERS);
            unpack_panel(0, panel0);
            unpack_panel(1, panel1);
            unpack_panel(2, panel2);
            unpack_panel(3, panel3);
            unpack_panel(4, panel4);
            unpack_panel(5, panel5);
            unpack_panel(6, panel6);
            unpack_panel(7, panel7);
            return;
        }
    }

    if constexpr (kCache && kTuneV41 && Groupwise && kMatrix &&
                  K == 2304 && FullN == 5120 && uses_matrix(kVariant)) {
        if (__builtin_amdgcn_readfirstlane(valid_m) >= kCacheMinRows && wave >= 4) {
            M16Panel panel0, panel1, panel2, panel3, panel4, panel5, panel6, panel7;
            const uint32_t base = __builtin_amdgcn_readfirstlane(lds_base) | 0x80000000u;
            const uint64_t addr = uint64_t(ar[0]) | (uint64_t(ar[1]) << 32);
            asm volatile(
                "s_waitcnt vmcnt(0) lgkmcnt(0)\n\t"
                "s_mov_b32 m0, %[base]\n\t"
                "s_mov_b64 s[40:41], %[addr]\n\t"
                "s_and_b32 s41, s41, 0xffff\n\t"
                "s_mov_b32 s42, 2304\n\t"
                "s_mov_b32 s43, %[ctrl]\n\t"
                "s_mov_b32 s44, 36\n\t"
                "s_lshl_b32 s45, %[wave], 12\n\t"
                "v_mbcnt_lo_u32_b32 v178, -1, 0\n\t"
                "v_mbcnt_hi_u32_b32 v178, -1, v178\n\t"
                "v_lshrrev_b32 v178, 4, v178\n\t"
                "v_lshlrev_b32 v178, 4, v178\n\t"
                "v_add_u32_e32 v178, %[ra], v178\n\t"
                DG_W8_M128_CACHE_INIT
                DG_W8_CACHE_SYNC
                DG_W8_M128_CACHE_EVEN(" lit lts", 163840, DG_W8_INIT128, DG_W8_ROW_FROM)
                DG_W8_CACHE_SYNC
                "s_branch 30f\n\t"
                "2:\n\t"
                "s_and_b32 s48, s44, 3\n\t"
                "s_cbranch_scc1 6f\n\t"
                "v_add_u32_e32 v178, 576, v178\n\t"
                "ds_read_b128 v[160:163], v178 offset:0\n\t"
                "ds_read_b128 v[164:167], v178 offset:64\n\t"
                "ds_read_b128 v[144:147], v178 offset:128\n\t"
                "ds_read_b128 v[148:151], v178 offset:192\n\t"
                "s_waitcnt lgkmcnt(3)\n\t"
                DG_W8_SCALE(DG_W8_PAIRS0, v[160:161], v[162:163])
                "ds_read_b128 v[160:163], v178 offset:256\n\t"
                "s_waitcnt lgkmcnt(3)\n\t"
                DG_W8_SCALE(DG_W8_PAIRS1, v[164:165], v[166:167])
                "ds_read_b128 v[164:167], v178 offset:320\n\t"
                "s_waitcnt lgkmcnt(3)\n\t"
                DG_W8_SCALE(DG_W8_PAIRS2, v[144:145], v[146:147])
                "ds_read_b128 v[144:147], v178 offset:384\n\t"
                "s_waitcnt lgkmcnt(3)\n\t"
                DG_W8_SCALE(DG_W8_PAIRS3, v[148:149], v[150:151])
                "ds_read_b128 v[148:151], v178 offset:448\n\t"
                "s_waitcnt lgkmcnt(3)\n\t"
                DG_W8_SCALE(DG_W8_PAIRS4, v[160:161], v[162:163])
                "s_waitcnt lgkmcnt(2)\n\t"
                DG_W8_SCALE(DG_W8_PAIRS5, v[164:165], v[166:167])
                "s_waitcnt lgkmcnt(1)\n\t"
                DG_W8_SCALE(DG_W8_PAIRS6, v[144:145], v[146:147])
                "s_waitcnt lgkmcnt(0)\n\t"
                DG_W8_SCALE(DG_W8_PAIRS7, v[148:149], v[150:151])
                "6:\n\t"
                DG_W8_M128_CACHE_EVEN(" lit lts", 163840, DG_W8_ACC, DG_W8_M128_ACTIVE_PANEL)
                DG_W8_CACHE_SYNC
                "30:\n\t"
                "s_cmp_eq_u32 s44, 2\n\t"
                "s_cbranch_scc1 9f\n\t"
                DG_W8_M128_CACHE_ODD(" lit lts", 163840)
                DG_W8_CACHE_SYNC
                "s_sub_u32 s44, s44, 2\n\t"
                "s_branch 2b\n\t"
                "9:\n\t"
                DG_W8_M128_CACHE_TAIL(" lit lts")
                "7:\n\t"
                "s_setprio 0\n\t"
                "s_waitcnt vmcnt(0) lgkmcnt(0)\n\t"
                "s_nop 1\n\t"
                : DG_W8_PANEL_OUTPUTS_0_7
                : [ra] "s"(__builtin_amdgcn_readfirstlane(uint32_t(reinterpret_cast<uintptr_t>(ratios)))),
                  [addr] "s"(addr), [base] "s"(base), [ctrl] "s"(ar[3]), [wave] "s"(wave),
                  [weight_cache] "i"(int(kCache)),
                  [live_rows] "s"(kCache ? __builtin_amdgcn_readfirstlane(valid_m) : wave),
                  [d0] "s"(adst[0]), [d1] "s"(adst[1]), [bres] "s"(p.b_resource)
                : DG_W8_M128_CLOBBERS, "v178");
            unpack_panel(0, panel0);
            unpack_panel(1, panel1);
            unpack_panel(2, panel2);
            unpack_panel(3, panel3);
            unpack_panel(4, panel4);
            unpack_panel(5, panel5);
            unpack_panel(6, panel6);
            unpack_panel(7, panel7);
            return;
        }
    }

#undef DG_W8_M128_INIT
#undef DG_W8_M128_CLOBBERS
#undef DG_W8_V144_177
#undef DG_W8_GEMM_CLOBBERS
#undef DG_W8_PANEL_OUTPUTS_0_7
#endif

    // Keep initial loads and refills on the same B layout.
    constexpr bool kAdjacent = Groupwise &&
        (kCombine != CombineType::Bf16 || kMatrix || (kMatrix9 && M16Tiles == 9));
    constexpr bool kAutoLane = kMatrix && kCombine != CombineType::Bf16;

    // Match the M128 assembly schedule. A nonzero phase raises wave
    // priority at each K64 barrier and restores it after this many MMACs.
    // Seven M16 panels issue 56 MMACs, leaving panel 7 at normal priority.
    constexpr int kPhase8 = (kTuneV41 && kMatrix && uses_matrix(kVariant))
        ? (Groupwise ? (K == 2304 && FullN == 5120 ? 56 : 0)
                     : (K == 5120 && FullN == 4608 ? 56 : 0)) : 0;
    load_a_group.template operator()<0>(0);
    #pragma unroll
    for (int slot = 0; slot < kBatch; ++slot)
        load_b<FullN, kAdjacent, kAutoLane>(p, slot, buffers[slot]);
    // In the large M128 kernel the compiler can reuse one zero vector for
    // the initial MMACs. Keep explicit paired clears for the other shapes.
    if constexpr (kTuneV41 && M16Tiles <= 8 && !(kMatrix && kVariant == PrefillVariant::MatrixOverlap)) {
        static_assert(sizeof(wfp4a8_acc_t) == 2 * sizeof(uint64_t));
        // Zero the generic accumulator pairs while the first K64 is in flight.
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            #pragma unroll
            for (int mi = 0; mi < 2 * M16Tiles; ++mi) {
                uint64_t zero[2];
                asm volatile("v_mov_b64 %0, 0\n\tv_mov_b64 %1, 0"
                             : "=v"(zero[0]), "=v"(zero[1]) :: "memory");
                __builtin_memcpy(&c[n][mi], zero, sizeof(zero));
            }
        }
    }
    if constexpr (kPhase8) {
        asm volatile("s_waitcnt vmcnt(%0)\n\ts_barrier\n\ts_setprio 1" :: "i"(2 * kBatch) : "memory");
    } else {
        asm volatile("s_waitcnt vmcnt(%0)\n\ts_barrier" :: "i"(2 * kBatch) : "memory");
    }

    auto step = [&]<int Bank, bool Transition = false>(int stage) {
        constexpr int Slot = Bank % kBatch;
        auto& packed = buffers[Slot];
        if constexpr (kMatrix || kMatrix9)
            asm volatile("" : "+v"(p.b_global) :: "memory");
        AReg a[2][2];
        AReg single[2];
        AReg nine_slots[2];
        AReg slots[4];
#if defined(__gfx938__)
        wfp4a8_acc_t rs[3];
        uint32_t ratio_addr = 0;
        if constexpr (Transition) {
            const int first = 4 * ((p.b_global >> 8) & 3u);
            const int group = stage / 4 + Bank;
            ratio_addr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(
                ratios + group * kRatioRows + first));
        }
        if constexpr (Transition && Bank == 0) {
            read_transition_ratio<0>(ratio_addr, rs);
            read_transition_ratio<1>(ratio_addr, rs);
            read_transition_ratio<2>(ratio_addr, rs);
        }
        if constexpr (kMatrix9) {
            wide_fragment<0, Bank * M16Tiles + 0>(nine_slots[0]);
        } else
        if constexpr (kMatrix) {
            wide_fragment<Bank, 0>(slots[0]);
            wide_fragment<Bank, 1>(slots[1]);
            wide_fragment<Bank, 2>(slots[2]);
        } else
#endif
        if constexpr (M16Tiles == 9) {
            read_a_one<Bank, 0, kStageBytes>(p, single[0]);
            read_a_one<Bank, 1, kStageBytes>(p, single[1]);
        } else {
            read_a<Bank, 0, M16Tiles, kStageBytes, kK8Tail>(p, a[0]);
            read_a<Bank, 1, M16Tiles, kStageBytes, kK8Tail>(p, a[1]);
        }
        if constexpr (Slot == 0) {
            asm volatile("s_waitcnt vmcnt(0)"
                         : "+v"(packed[0].dword4), "+v"(packed[1].dword4) :: "memory");
        } else {
            asm volatile("" : "+v"(packed[0].dword4), "+v"(packed[1].dword4) :: "memory");
        }
        __builtin_amdgcn_sched_barrier(0);

        if constexpr (Groupwise && kAutoLane) {
            // M128 performs the same packed multiplies inside its MMAC ring.
        } else if constexpr (Groupwise && (kMatrix || kMatrix9) && Bank % 4 == 0) {
            if (stage > 0 && stage % 4 == 0) {
                // With lit=1,lts=1, lane n+16*q holds C[4*q+j,n] at j.
                // All four ratios are consecutive in the original LDS table.
                const int first = 4 * ((p.b_global >> 8) & 3u);
                const uint32_t addr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(
                    ratios + stage / 4 * kRatioRows + first));
                #pragma unroll
                for (int pair = 0; pair < (M16Tiles == 10 ? 5 : 4); ++pair) {
                    wfp4a8_acc_t r[2];
                    const uint32_t src = addr + 128u * pair;
                    asm volatile(
                        "ds_read_b128 %0, %2 offset:0\n\t"
                        "ds_read_b128 %1, %2 offset:64\n\t"
                        "s_waitcnt lgkmcnt(0)"
                        : "=&v"(r[0]), "=&v"(r[1]) : "v"(src) : "memory");
                    #pragma unroll
                    for (int odd = 0; odd < 2; ++odd) {
                        const int mi = pair * 2 + odd;
                        const auto lo_r = make_float2(r[odd][0], r[odd][1]);
                        const auto hi_r = make_float2(r[odd][2], r[odd][3]);
                        #pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            #pragma unroll
                            for (int j = 0; j < 2; ++j) {
                                auto& acc = c[n][2 * mi + j];
                                const auto lo = wfp4a8_pk_mul_f32(make_float2(acc[0], acc[1]), lo_r);
                                const auto hi = wfp4a8_pk_mul_f32(make_float2(acc[2], acc[3]), hi_r);
                                acc = {lo.x, lo.y, hi.x, hi.y};
                            }
                        }
                    }
                }
                if constexpr (kMatrix9 && M16Tiles == 9) {
                        constexpr int mi = 8;
                        wfp4a8_acc_t rv;
                        asm volatile("ds_read_b128 %0, %1 offset:512\n\ts_waitcnt lgkmcnt(0)"
                            : "=&v"(rv) : "v"(addr) : "memory");
                        const auto lo_r = make_float2(rv[0], rv[1]);
                        const auto hi_r = make_float2(rv[2], rv[3]);
                        #pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            #pragma unroll
                            for (int j = 0; j < 2; ++j) {
                                auto& acc = c[n][2 * mi + j];
                                const auto lo = wfp4a8_pk_mul_f32(make_float2(acc[0], acc[1]), lo_r);
                                const auto hi = wfp4a8_pk_mul_f32(make_float2(acc[2], acc[3]), hi_r);
                                acc = {lo.x, lo.y, hi.x, hi.y};
                            }
                        }
                }
            }
        } else if constexpr (Groupwise && Bank % 4 == 0) {
            if (stage > 0 && stage % 4 == 0) {
                const int group = stage / 4;
                #pragma unroll
                for (int mi = 0; mi < M16Tiles; ++mi) {
                    const auto scale_lane = (kMatrix || kMatrix9) ? (p.b_global >> 4) & 15u : row;
                    const float ratio = ratios[group * kRatioRows + 16 * mi + scale_lane];
                    const auto ratio2 = make_float2(ratio, ratio);
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            auto& acc = c[n][2 * mi + j];
                            const auto lo = wfp4a8_pk_mul_f32(make_float2(acc[0], acc[1]), ratio2);
                            const auto hi = wfp4a8_pk_mul_f32(make_float2(acc[2], acc[3]), ratio2);
                            acc = {lo.x, lo.y, hi.x, hi.y};
                        }
                    }
                }
            }
        }

        BReg b[2][2][2];
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            #pragma unroll
            for (int nh = 0; nh < 2; ++nh) {
                uint32_t f0, s0, f1, s1;
                const uint32_t p0 = packed[n].word[2 * nh];
                const uint32_t p1 = packed[n].word[2 * nh + 1];
                f0 = p0 & bf8_mask;
                s0 = __builtin_bitreverse32(p0) & bf8_mask;
                f1 = p1 & bf8_mask;
                s1 = __builtin_bitreverse32(p1) & bf8_mask;
                b[n][0][nh].dword2 = {f0, s0};
                b[n][1][nh].dword2 = {f1, s1};
            }
        }

        AReg ninth;
        if constexpr (M16Tiles == 9 && !kNinthInLds) {
            const uint32_t k_offset = stage * 64;
            asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen"
                         : "=&v"(ninth.dword4)
                         : "v"(ninth_a), "s"(ninth_resource), "s"(k_offset)
                         : "memory");
        }

        auto next = [&]() {
            if (stage + kBatch < K / 64) {
                if constexpr (Slot == 0)
                    load_a_group.template operator()<Bank ^ kBatch>(stage + kBatch);
                if constexpr (M16Tiles == 10) {
                    __builtin_amdgcn_sched_barrier(0);
                    const uint32_t byte = uint32_t((stage + 1) * (32 * FullN) + (p.wave << 10));
                    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen"
                                 : "=&v"(packed[0].dword4)
                                 : "v"(p.b_global), "s"(p.b_resource), "s"(byte) : "memory");
                } else
                    refill_b<FullN, kAdjacent, kAutoLane>(p, stage + kBatch, packed, b);
            }
        };
        // M128 gate/up issues the refill after the first MMAC group in rotate_mac.
        constexpr bool mid = kAutoLane && !Groupwise;
        if constexpr (!mid) next();
        __builtin_amdgcn_sched_barrier(0);

#if defined(__gfx938__)
        if constexpr (M16Tiles == 10) {
            static_assert(kMatrix9 && kBatch == 1);
            rotate_ten_head<Bank, Groupwise>(nine_slots, b, c);
            auto& last = nine_slots[1];
            asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(last.dword4) :: "memory");
            __builtin_amdgcn_sched_barrier(0);
            rotate_half<9, 0, Groupwise>(last, b, c);
            __builtin_amdgcn_sched_barrier(0);
            Packed next_up{};
            if (stage + 1 < K / 64) {
                const uint32_t byte = uint32_t((stage + 1) * (32 * FullN) + (p.wave << 10) + 32 * kHalfN);
                asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen"
                             : "=&v"(next_up.dword4)
                             : "v"(p.b_global), "s"(p.b_resource), "s"(byte) : "memory");
            }
            packed[1] = next_up;
            __builtin_amdgcn_sched_barrier(0);
            rotate_half<9, 1, Groupwise>(last, b, c);
        } else
        if constexpr (kMatrix9) {
            rotate_nine<Bank, Groupwise, 2>(nine_slots, b, c);
        } else
        if constexpr (kMatrix) {
            if constexpr (Transition) {
                auto phase_transition = [&]<int I, int M>() {
                    static_assert(M < 0 || (Bank == 1 ? I-M >= 2 : I < M));
                    rotate_half<I, 0, true>(slots[I % 4], b, c);

                    if constexpr (kPhase8 == 8 * I + 4) {
                        __builtin_amdgcn_sched_barrier(0);
                        asm volatile("s_setprio 0" : "+v"(c[0][2*I]), "+v"(c[0][2*I+1]),
                                      "+v"(c[1][2*I]), "+v"(c[1][2*I+1]) :: "memory");
                        __builtin_amdgcn_sched_barrier(0);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    if constexpr (M >= 0)
                        rescale_transition<M, 0>(rs, c);
                    __builtin_amdgcn_sched_barrier(0);
                    rotate_half<I, 1, true>(slots[I % 4], b, c);

                    if constexpr (kPhase8 == 8 * I + 8) {
                        __builtin_amdgcn_sched_barrier(0);
                        asm volatile("s_setprio 0" : "+v"(c[0][2*I]), "+v"(c[0][2*I+1]),
                                      "+v"(c[1][2*I]), "+v"(c[1][2*I+1]) :: "memory");
                        __builtin_amdgcn_sched_barrier(0);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    if constexpr (M >= 0)
                        rescale_transition<M, 1>(rs, c);
                    __builtin_amdgcn_sched_barrier(0);
                };
                asm volatile("s_waitcnt lgkmcnt(1)"
                             : "+v"(rs[0]), "+v"(rs[1]), "+v"(rs[2]), "+v"(slots[0].dword4), "+v"(slots[1].dword4) :: "memory");
                __builtin_amdgcn_sched_barrier(0);
                rescale_transition<0, 0>(rs, c);
                rescale_transition<0, 1>(rs, c);
                __builtin_amdgcn_sched_barrier(0);
                read_transition_ratio<3>(ratio_addr, rs);
                phase_transition.template operator()<0, 1>();
                read_transition_ratio<4>(ratio_addr, rs);
                wide_fragment<Bank, 3>(slots[3]);
                __builtin_amdgcn_sched_barrier(0);
                phase_transition.template operator()<1, 2>();
                read_transition_ratio<5>(ratio_addr, rs);
                wide_fragment<Bank, 4>(slots[0]);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt lgkmcnt(1)"
                             : "+v"(slots[2].dword4), "+v"(rs[0]), "+v"(rs[1]), "+v"(slots[3].dword4), "+v"(rs[2]) :: "memory");
                __builtin_amdgcn_sched_barrier(0);
                phase_transition.template operator()<2, 3>();
                read_transition_ratio<6>(ratio_addr, rs);
                wide_fragment<Bank, 5>(slots[1]);
                __builtin_amdgcn_sched_barrier(0);
                phase_transition.template operator()<3, 4>();
                read_transition_ratio<7>(ratio_addr, rs);
                wide_fragment<Bank, 6>(slots[2]);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt lgkmcnt(1)"
                             : "+v"(slots[0].dword4), "+v"(rs[0]), "+v"(slots[1].dword4), "+v"(rs[1]) :: "memory");
                __builtin_amdgcn_sched_barrier(0);
                phase_transition.template operator()<4, 5>();
                wide_fragment<Bank, 7>(slots[3]);
                __builtin_amdgcn_sched_barrier(0);
                phase_transition.template operator()<5, 6>();
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt lgkmcnt(0)"
                             : "+v"(slots[2].dword4), "+v"(slots[3].dword4) :: "memory");
                __builtin_amdgcn_sched_barrier(0);
                phase_transition.template operator()<6, 7>();
                __builtin_amdgcn_sched_barrier(0);
                if (__builtin_amdgcn_readfirstlane(valid_m) > 112)
                    phase_transition.template operator()<7, -1>();
                __builtin_amdgcn_sched_barrier(0);
            } else {
                const int rows = kCombine != CombineType::Bf16 ? __builtin_amdgcn_readfirstlane(valid_m) : 128;
                auto phase_rotate = [&]<int I>() {
                    // Three fragments start in flight. Retire two at a time, leaving
                    // one LDS read outstanding until the final pair. The fourth slot
                    // allows the new read to issue between halves of an MMAC group.
                    constexpr int kRing = 4;
                    constexpr int kAhead = 3;
                    auto& a = slots[I % kRing];
                    if constexpr (I % 2 == 0) {
                        constexpr int kYounger = I < 6 ? 1 : 0;
                        asm volatile("s_waitcnt lgkmcnt(%2)"
                                     : "+v"(a.dword4), "+v"(slots[I % kRing + 1].dword4)
                                     : "i"(kYounger) : "memory");
                        __builtin_amdgcn_sched_barrier(0);
                    }
                    // Panel 6 drains the last LDS reads. An empty panel 7
                    // skips only its MMACs and still reaches the K64 barrier.
                    if constexpr (I == 7) {
                        if (rows <= 16 * I)
                            return;
                    }
                    rotate_half<I, 0, Groupwise>(a, b, c);

                    if constexpr (kPhase8 == 8 * I + 4) {
                        __builtin_amdgcn_sched_barrier(0);
                        asm volatile("s_setprio 0" : "+v"(c[0][2*I]), "+v"(c[0][2*I+1]),
                                      "+v"(c[1][2*I]), "+v"(c[1][2*I+1]) :: "memory");
                        __builtin_amdgcn_sched_barrier(0);
                    }
                    if constexpr (I + kAhead < 8) {
                        __builtin_amdgcn_sched_barrier(0);
                        wide_fragment<Bank, I + kAhead>(slots[(I + kAhead) % kRing]);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                    rotate_half<I, 1, Groupwise>(a, b, c);

                    if constexpr (kPhase8 == 8 * I + 8) {
                        __builtin_amdgcn_sched_barrier(0);
                        asm volatile("s_setprio 0" : "+v"(c[0][2*I]), "+v"(c[0][2*I+1]),
                                      "+v"(c[1][2*I]), "+v"(c[1][2*I+1]) :: "memory");
                        __builtin_amdgcn_sched_barrier(0);
                    }
                    if constexpr (I == 0) {
                        __builtin_amdgcn_sched_barrier(0);
                        if constexpr (mid) next();
                        __builtin_amdgcn_sched_barrier(0);
                    }
                };
                phase_rotate.template operator()<0>();
                phase_rotate.template operator()<1>();
                phase_rotate.template operator()<2>();
                phase_rotate.template operator()<3>();
                phase_rotate.template operator()<4>();
                phase_rotate.template operator()<5>();
                phase_rotate.template operator()<6>();
                phase_rotate.template operator()<7>();
            }
        } else
#endif
        if constexpr (M16Tiles == 9) {
            accumulate_m144_lds<Bank, 0, kNinthInLds ? 9 : 8, kMatrix9>(p, single, b, c);
            if constexpr (!kNinthInLds) {
                asm volatile("s_waitcnt vmcnt(0)" : "+v"(ninth.dword4) :: "memory");
                accumulate<4, 0, M16Tiles>(&ninth, b, c);
            }
        } else {
            constexpr auto next_reads = [](int remain) {
                return remain >= 2 ? 2 : remain > 0 ? remain : 0;
            };
            accumulate<0, next_reads(M16Tiles - 2), M16Tiles>(a[0], b, c);
            read_a<Bank, 2, M16Tiles, kStageBytes, kK8Tail>(p, a[0]);
            if constexpr (M16Tiles > 2)
                accumulate<1, next_reads(M16Tiles - 4), M16Tiles>(a[1], b, c);
            read_a<Bank, 3, M16Tiles, kStageBytes, kK8Tail>(p, a[1]);
            if constexpr (M16Tiles > 4)
                accumulate<2, next_reads(M16Tiles - 6), M16Tiles>(a[0], b, c);
            if constexpr (M16Tiles > 6)
                accumulate<3, 0, M16Tiles>(a[1], b, c);
        }
        if constexpr (kPhase8 > 56)
            if (__builtin_amdgcn_readfirstlane(valid_m) <= 112)
                asm volatile("s_setprio 0" ::: "memory");
        if constexpr (Slot == kBatch - 1) {
            if (stage + 1 < K / 64)
                if constexpr (kPhase8) {
                    asm volatile("s_waitcnt vmcnt(%0)\n\ts_barrier\n\ts_setprio 1" :: "i"(2 * kBatch) : "memory");
                } else {
                    asm volatile("s_waitcnt vmcnt(%0)\n\ts_barrier" :: "i"(2 * kBatch) : "memory");
                }
        }
    };
    auto run_batch = [&]<int Base>(int stage) {
        step.template operator()<Base>(stage);
        if constexpr (kBatch >= 2)
            step.template operator()<Base + 1>(stage + 1);
        if constexpr (kBatch == 4) {
            step.template operator()<Base + 2>(stage + 2);
            step.template operator()<Base + 3>(stage + 3);
        }
    };
    if constexpr (Groupwise && kAutoLane) {
        static_assert(K == 2304 && kBatch == 1);
        // Specialize the K64 steps on each side of the eight G256
        // transitions. The final K35 has no successor to rescale.
        step.template operator()<0>(0);
        #pragma unroll 1
        for (int k = 0; k < 32; k += 4) {
            step.template operator()<1>(k+1);
            step.template operator()<0>(k+2);
            step.template operator()<1>(k+3);
            step.template operator()<0, true>(k+4);
        }
        step.template operator()<1>(33);
        step.template operator()<0>(34);
        step.template operator()<1>(35);
    } else if constexpr (!Groupwise && kAutoLane && K == 5120) {
        step.template operator()<0>(0);
        #pragma unroll 1
        for (int k = 1; k < 79; k += 2) {
            step.template operator()<1>(k);
            step.template operator()<0>(k + 1);
        }
        step.template operator()<1>(79);
    } else if constexpr (kBatch == 1) {
        #pragma unroll 1
        for (int stage = 0; stage < K / 64; stage += 2) {
            step.template operator()<0>(stage);
            step.template operator()<1>(stage + 1);
        }
    } else {
        #pragma unroll 1
        for (int stage = 0; stage < K / 64; stage += 2 * kBatch) {
            run_batch.template operator()<0>(stage);
            if (stage + kBatch < K / 64)
                run_batch.template operator()<kBatch>(stage + kBatch);
        }
    }
    if constexpr (kPhase8)
        asm volatile("s_setprio 0" ::: "memory");
}

#undef DG_W8_B_HI_ADD_8192
#undef DG_W8_B_HI_ADD_1024
#undef DG_W8_B_HI_ADDR_8192
#undef DG_W8_B_HI_ADDR_1024
#undef DG_W8_M128_CACHE_TAIL
#undef DG_W8_M128_CACHE_ODD
#undef DG_W8_M128_CACHE_EVEN
#undef DG_W8_M128_CACHE_K64
#undef DG_W8_M128_ACTIVE_PANEL
#undef DG_W8_M128_FIRST_7
#undef DG_W8_M128_FIRST_6
#undef DG_W8_M128_CACHE_INIT
#undef DG_W8_M128_CACHE_B144_HI
#undef DG_W8_M128_CACHE_B144_LO
#undef DG_W8_M128_CACHE_B128_HI
#undef DG_W8_M128_CACHE_B128_LO
#undef DG_W8_M144_CACHE_TAIL
#undef DG_W8_M144_CACHE_ODD
#undef DG_W8_M144_CACHE_EVEN
#undef DG_W8_M144_CACHE_K64
#undef DG_W8_M144_CACHE_INIT
#undef DG_W8_M144_CACHE_B160_HI
#undef DG_W8_M144_CACHE_B160_LO
#undef DG_W8_M144_CACHE_B144_HI
#undef DG_W8_M144_CACHE_B144_LO
#undef DG_W8_M144_CACHE_LOAD_A
#undef DG_W8_M144_CACHE_SYNC
#undef DG_W8_CACHE_NEXT_B
#undef DG_W8_CACHE_SYNC
#undef DG_W8_M128_TAIL
#undef DG_W8_M128_ODD
#undef DG_W8_M128_EVEN
#undef DG_W8_M144_L2_ODD
#undef DG_W8_M144_L2_EVEN
#undef DG_W8_M144_L2_K64
#undef DG_W8_M144_ODD_ROWS_0_3
#undef DG_W8_M144_L2_MASK_EVEN
#undef DG_W8_M144_EVEN_ROWS_0_7
#undef DG_W8_READ_A
#undef DG_W8_UNPACK
#undef DG_W8_MASK144
#undef DG_W8_MASK128
#undef DG_W8_ROW
#undef DG_W8_ROW_MASK
#undef DG_W8_K32
#undef DG_W8_ROW_FROM
#undef DG_W8_LOW
#undef DG_W8_APPLY
#undef DG_W8_MAC
#undef DG_W8_ACC
#undef DG_W8_INIT128
#undef DG_W8_INIT144
#undef DG_W8_MMAC4
#undef DG_W8_MMAC
#undef DG_W8_B160_HI
#undef DG_W8_B160_LO
#undef DG_W8_B144_HI
#undef DG_W8_B144_LO
#undef DG_W8_B128_HI
#undef DG_W8_B128_LO
#undef DG_W8_C8
#undef DG_W8_C7
#undef DG_W8_C6
#undef DG_W8_C5
#undef DG_W8_C4
#undef DG_W8_C3
#undef DG_W8_C2
#undef DG_W8_C1
#undef DG_W8_C0
#undef DG_W8_SCALE
#undef DG_W8_SCALE8
#undef DG_W8_ZERO
#undef DG_W8_ZERO8
#undef DG_W8_ZERO4
#undef DG_W8_PAIRS9
#undef DG_W8_PAIRS8
#undef DG_W8_PAIRS7
#undef DG_W8_PAIRS6
#undef DG_W8_PAIRS5
#undef DG_W8_PAIRS4
#undef DG_W8_PAIRS3
#undef DG_W8_PAIRS2
#undef DG_W8_PAIRS1
#undef DG_W8_PAIRS0

template <int M16Tiles, bool FastActivation, PrefillVariant kVariant, int OutputStride,
          bool kTuneV41>
__device__ __forceinline__ void l1_quantize(
    const float* input_scale, const float* weight_scale, int valid_m,
    int8_t* output, float* output_scale, int group, char* lds,
    float activation_clamp, bool fast_math, wfp4a8_acc_t (&c)[2][2 * M16Tiles]) {
    constexpr int ScaleGroups = OutputStride / kHalfN;
    const int tid = local_thread<uses_matrix(kVariant)>();
    const int lane = tid & 63;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int column = wave * 32 + (lane >> 4) * 8;

#if defined(__FAST_MATH__) && defined(__gfx938__)
    constexpr bool kPaired = M16Tiles >= 8 && FastActivation && uses_matrix(kVariant);
#else
    constexpr bool kPaired = false;
#endif
    if constexpr (kPaired && kTuneV41 && M16Tiles == 8) {
        __builtin_amdgcn_sched_barrier(0);
        if (blockIdx.x >= gridDim.x / 2u)
            asm volatile("s_setprio 1" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
    }
    if constexpr (kTuneV41 && M16Tiles < 8) {
        __builtin_amdgcn_sched_barrier(0);
        if (blockIdx.x >= gridDim.x / 2u) asm volatile("s_setprio 1" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
    }
    float lane_peak[M16Tiles];
    auto* wave_max = reinterpret_cast<float*>(lds);
    if constexpr (kPaired && M16Tiles >= 9 && kWideTen<kVariant>) {
        #pragma unroll
        for (int mi = 0; mi < M16Tiles; ++mi) {
            float amax = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int tile=2*mi+(j>>1), reg=2*(j&1);
                const float x=c[0][tile][reg], y=c[0][tile][reg+1];
                amax = fmaxf(fmaxf(amax, fabsf(x)), fabsf(y));
            }
            lane_peak[mi] = amax;
        }
    } else {
    float deferred[2];
    float cached_input[M16Tiles];
    float pair_a[2];

    float gate_scale[8], up_scale[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        gate_scale[i] = weight_scale[column + i];
        up_scale[i] = weight_scale[column + i + kHalfN];
    }
    if constexpr (kPaired) {
        using AP = const float __attribute__((address_space(1)));
        const auto* source = reinterpret_cast<AP*>(reinterpret_cast<uintptr_t>(input_scale));
        const unsigned who = static_cast<unsigned>(lane);
        const unsigned last = static_cast<unsigned>(valid_m - 1);
        const unsigned second = who + 64u < last ? who + 64u : last;
        pair_a[0] = source[who];
        pair_a[1] = source[second];
        if constexpr (M16Tiles >= 9) {
            deferred[0]=pair_a[0];
        } else {
        // One M64 per vector load. All lanes participate in each
        // exchange before any partial tile store narrows the mask.
        const unsigned base = (static_cast<unsigned>(lane) & 15u) << 2;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float restored = pair_a[h] * kWfp4a8Bf8Restore;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                cached_input[4*h+j] = __uint_as_float(__builtin_amdgcn_ds_bpermute(
                    base + 64u * j, __float_as_uint(restored)));
        }
        }
    } else {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    }

    // After K78 the last K64 reads bank 1, leaving the low 8 KiB free.
    // Both table layouts fit entirely inside the free bank.
    static_assert(kWaves == 8 && kAStageBytes == 8192);
    static_assert(2 * 8 * 16 * sizeof(vec<float, 4>) == 4096);
    if constexpr (!kPaired)
        __syncthreads();
    float2 gate_pairs[2][2], up_pairs[2][2];
    if constexpr (kPaired) {
        #pragma unroll
        for (int side = 0; side < 2; ++side) {
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const int i = side + 4 * pair;
                gate_pairs[side][pair] = make_float2(gate_scale[i], gate_scale[i + 2]);
                up_pairs[side][pair] = make_float2(up_scale[i], up_scale[i + 2]);
            }
        }
        asm volatile("" : "+v"(gate_pairs[0][0]), "+v"(gate_pairs[0][1]),
                          "+v"(gate_pairs[1][0]), "+v"(gate_pairs[1][1]),
                          "+v"(up_pairs[0][0]), "+v"(up_pairs[0][1]),
                          "+v"(up_pairs[1][0]), "+v"(up_pairs[1][1]));
    }
    // Keep per-row addresses out of the preceding GEMM's live registers.
    int activation_row_id;
    if constexpr (kVariant == PrefillVariant::MatrixOverlap) {
        // Delay the lane itself so the compiler still sees the 0..15 bound
        // and can eliminate row checks for the full panels of M128/M144.
        int activation_lane = lane;
        asm volatile("" : "+v"(activation_lane) :: "memory");
        activation_row_id = activation_lane & 15;
    } else {
        activation_row_id = lane & 15;
        asm volatile("" : "+v"(activation_row_id) :: "memory");
    }

    #pragma unroll
    for (int mi = 0; mi < M16Tiles; ++mi) {
        const int row = 16 * mi + activation_row_id;
        // Invalid rows already use an in-range input scale. Their lanes
        // only feed maxima for the same invalid row and never store output.
        if constexpr (kPaired && M16Tiles >= 9) {
            if (mi == 2) {
                using GS = const float __attribute__((address_space(1)));
                unsigned off=64u + static_cast<unsigned>(lane);
                asm volatile("" : "+v"(off) :: "memory");
                deferred[1] = reinterpret_cast<GS*>(reinterpret_cast<uintptr_t>(input_scale))[off];
            }
            if (mi == 4) {
                using GS = const float __attribute__((address_space(1)));
                unsigned off=128u + static_cast<unsigned>(lane&15);
                asm volatile("" : "+v"(off) :: "memory");
                off = off < static_cast<unsigned>(valid_m) ? off : static_cast<unsigned>(valid_m - 1);
                cached_input[8] = reinterpret_cast<GS*>(reinterpret_cast<uintptr_t>(input_scale))[off] * kWfp4a8Bf8Restore;
                if constexpr (M16Tiles == 10) {
                    unsigned extra=144u + static_cast<unsigned>(lane&15);
                    extra = extra < static_cast<unsigned>(valid_m) ? extra : static_cast<unsigned>(valid_m - 1);
                    cached_input[9]=reinterpret_cast<GS*>(reinterpret_cast<uintptr_t>(input_scale))[extra] * kWfp4a8Bf8Restore;
                }
            }
            if (mi < 8) {
                float x=deferred[mi/4];
                asm volatile("" : "+v"(x) :: "memory");
                const unsigned base = static_cast<unsigned>(lane&15) * 4u;
                cached_input[mi] = __uint_as_float(__builtin_amdgcn_ds_bpermute(
                    base + 64u*(mi%4),__float_as_uint(x * kWfp4a8Bf8Restore)));
            }
        }
        const bool row_ok = kPaired || row < valid_m;
        const float input_value = kPaired ? cached_input[mi] : (row_ok ? input_scale[row] : 0.0f);
        const float a_scale = kPaired ? input_value : (row_ok ? input_value * kWfp4a8Bf8Restore : 0.f);
        float amax = 0.f;
        if constexpr (kPaired) {
            const auto scale_pair = make_float2(a_scale, a_scale);
            // The host accepts non-negative clamps, including negative zero.
            // Min(+0, -0) is -0. Preserve this sign for both bounds at -0.
            const float lower = __uint_as_float(__float_as_uint(activation_clamp) | 0x80000000u);
            auto clamp_up = [&](float x) {
                float result;
                asm("v_med3_f32 %0, %1, %2, %3" : "=v"(result)
                    : "v"(x), "v"(lower), "v"(activation_clamp));
                return result;
            };
            constexpr int Span = 4;
            constexpr float kNegLog2E = -0x1.715476p+0f;
            const auto log2e = make_float2(kNegLog2E, kNegLog2E);
            const auto ones = make_float2(1.f, 1.f);
            #pragma unroll
            for (int start = 0; start < 4; start += Span) {
                float2 gate[Span], up[Span], args[Span], ex[Span], den[Span], gu[Span], rcp[Span];
                #pragma unroll
                for (int j = 0; j < Span; ++j) {
                    const int side = (start + j) >> 1;
                    const int pair = (start + j) & 1;
                    const int tile = 2 * mi + side;
                    const int r = 2 * pair;
                    const auto g = make_float2(c[0][tile][r], c[0][tile][r + 1]);
                    const auto u = make_float2(c[1][tile][r], c[1][tile][r + 1]);
                    const auto gw = wfp4a8_pk_mul_f32(g, gate_pairs[side][pair]);
                    const auto uw = wfp4a8_pk_mul_f32(u, up_pairs[side][pair]);
                    const auto g2 = wfp4a8_pk_mul_f32(gw, scale_pair);
                    const auto u2 = wfp4a8_pk_mul_f32(uw, scale_pair);
                    gate[j] = make_float2(fminf(g2.x, activation_clamp), fminf(g2.y, activation_clamp));
                    up[j] = make_float2(clamp_up(u2.x), clamp_up(u2.y));
                }
                #pragma unroll
                for (int j = 0; j < Span; ++j) {
                    asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(args[j]) : "v"(log2e), "v"(gate[j]));
                }
                #pragma unroll
                for (int j = 0; j < Span; ++j) {
                    asm volatile("v_exp_f32_e32 %0, %1" : "=v"(ex[j].x) : "v"(args[j].x));
                    asm volatile("v_exp_f32_e32 %0, %1" : "=v"(ex[j].y) : "v"(args[j].y));
                }
                #pragma unroll
                for (int j = 0; j < Span; ++j) {
                    asm volatile("v_pk_add_f32 %0, %1, %2" : "=v"(den[j]) : "v"(ones), "v"(ex[j]));
                }
                #pragma unroll
                for (int j = 0; j < Span; ++j) {
                    asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(gu[j]) : "v"(gate[j]), "v"(up[j]));
                }
                #pragma unroll
                for (int j = 0; j < Span; ++j) {
                    asm volatile("v_rcp_f32_e32 %0, %1" : "=v"(rcp[j].x) : "v"(den[j].x));
                    asm volatile("v_rcp_f32_e32 %0, %1" : "=v"(rcp[j].y) : "v"(den[j].y));
                }
                #pragma unroll
                for (int j = 0; j < Span; ++j) {
                    const int side = (start + j) >> 1;
                    const int pair = (start + j) & 1;
                    const int tile = 2 * mi + side;
                    const int r = 2 * pair;
                    const auto value = wfp4a8_pk_mul_f32(gu[j], rcp[j]);
                    c[0][tile][r] = value.x;
                    c[0][tile][r + 1] = value.y;
                    amax = fmaxf(fmaxf(amax, fabsf(value.x)), fabsf(value.y));
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tile = 2 * mi + (i & 1);
                const int reg = i / 2;
                float gate_weighted = c[0][tile][reg] * gate_scale[i];
                float up_weighted = c[1][tile][reg] * up_scale[i];
                // Match the four-wave shape's two rounded scale multiplications.
                asm("" : "+v"(gate_weighted), "+v"(up_weighted));
                const float gate = gate_weighted * a_scale;
                const float up = up_weighted * a_scale;
                const float value = row_ok
                    ? deep_gemm::mega::hcu::swiglu_nv(gate, up, activation_clamp, FastActivation || fast_math)
                    : 0.f;
                c[0][tile][reg] = value;
                amax = fmaxf(amax, fabsf(value));
            }
        }
        if constexpr (kPaired) {
            lane_peak[mi] = amax;
        } else {
            amax = fmaxf(amax, wave_xor<16>(amax));
            amax = fmaxf(amax, wave_xor<32>(amax));
            if (lane < 16)
                wave_max[row * kWaves + wave] = amax;
        }
    }
    }
    if constexpr (kPaired) {
        // The common G256 maximum bounds each rounded quotient.
        auto quant4 = [](float x0, float x1, float x2, float x3) -> uint32_t {
            if constexpr (!kTuneV41) return wfp4a8_pack4_fp8(x0, x1, x2, x3);
            auto lo = __builtin_hcu_cvt_pk_fp8_f32(x0, x1, 0u, false);
            return __builtin_hcu_cvt_pk_fp8_f32(x2, x3, lo, true);
        };
        // Final K79 still reads bank one. This table covers only bank zero.
        // Each pair of waves supplies a float4 per row. The two values
        // from one wave jointly cover all four column quadrants.
        using Peak4 = vec<float, 4>;
        static_assert(kWaves == 8 && 2 * 4 * 64 * sizeof(Peak4) == kAStageBytes);
        auto* partial = reinterpret_cast<float*>(lds);
        constexpr int partner = 16;
        const int comp = 2 * (wave & 1) + (lane >> 5);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            float v[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float a = lane_peak[4 * half + j];
                v[j] = fmaxf(a, wave_xor<partner>(a));
            }
            asm volatile("" : "+v"(v[0]), "+v"(v[1]), "+v"(v[2]), "+v"(v[3]) :: "memory");
            if ((lane & partner) == 0) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int row64 = (lane & 15) + 16 * j;
                    partial[4 * ((4 * half + (wave >> 1)) * 64 + row64) + comp] = v[j];
                }
            }
        }
        if constexpr (M16Tiles >= 9) {
            // 144 * 8 waves * 2 partials * sizeof(float) exactly fills bank 0.
            static_assert(kAStageBytesM144 == 144 * 64);
            const float val = lane_peak[8];
            const float a = fmaxf(val, wave_xor<partner>(val));
            if ((lane & partner) == 0)
                partial[4 * (512 + 16 * (wave >> 1) + (lane & 15)) + comp] = a;
        }
        if constexpr (M16Tiles == 10) {
            // 160 * 8 waves * 2 partials * sizeof(float) exactly fills bank 0.
            static_assert(640 * sizeof(Peak4) == 10240);
            const float val = lane_peak[9];
            const float a = fmaxf(val, wave_xor<partner>(val));
            if ((lane & partner) == 0)
                partial[4 * (576 + 16 * (wave >> 1) + (lane & 15)) + comp] = a;
        }
        // All 8 producers must finish this table before any consumer reads it.
        __syncthreads();
        const uint32_t xrow = static_cast<uint32_t>(lane) & 15u;
        const uint32_t reordered = (M16Tiles == 8 ? kMatrixLayout<kVariant, true> : kMlsNine<kVariant, true>) ? matrix_column(column) : column;
        const uint32_t dst0 = xrow * OutputStride + reordered;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            float chosen = 1.e-10f;
            const auto* table = reinterpret_cast<const Peak4*>(lds);
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const Peak4 values = table[(4 * half + pair) * 64 + lane];
                chosen = fmaxf(fmaxf(chosen, values[0]), values[1]);
                chosen = fmaxf(fmaxf(chosen, values[2]), values[3]);
            }
            // A full wave computes 64 row inverses. Broadcast to every
            // quadrant before any per-row validity or scale-owner branch.
            const float inv = __frcp_rn(chosen);
            float factors[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                factors[j] = __uint_as_float(__builtin_amdgcn_ds_bpermute(
                    4 * (xrow + 16 * j), __float_as_uint(inv)));
            asm volatile("" : "+v"(factors[0]), "+v"(factors[1]), "+v"(factors[2]), "+v"(factors[3]) :: "memory");
            if (wave == half && (half == 0 || lane + 64 < valid_m)) {
                const float scale = chosen * (1.f / 448.f);
                const uint32_t sf_index = wfp4a8_scale_offset<kTuneV41, ScaleGroups>(
                    64 * half + lane, group);
                using GScale = float __attribute__((address_space(1)));
                auto* dst = reinterpret_cast<GScale*>(reinterpret_cast<uintptr_t>(output_scale));
                dst[sf_index] = scale;
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int mi = 4 * half + j;
                // select_rows only dispatches M128 for valid_m in [81,128].
                if (mi >= 5 && 16 * mi + xrow >= static_cast<uint32_t>(valid_m))
                    continue;
                // Reproduce the two FP32 roundings of the original fast path.
                // Combining these factors can change an FP8 tie.
                constexpr float kScaleInv = 1.0f / (1.0f / 448.0f);
                const float inv_amax = factors[j];
                const auto inv2 = make_float2(inv_amax, inv_amax);
                const auto k2 = make_float2(kScaleInv, kScaleInv);
                float q[8];
                #pragma unroll
                for (int side = 0; side < 2; ++side) {
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const auto& acc = c[0][2 * mi + side];
                        const auto a = make_float2(acc[2 * p], acc[2 * p + 1]);
                        const auto scaled = wfp4a8_pk_mul_f32(a, k2);
                        const auto q2 = wfp4a8_pk_mul_f32(scaled, inv2);
                        q[4 * p + side] = q2.x;
                        q[4 * p + side + 2] = q2.y;
                    }
                }
                const uint32_t lo = quant4(q[0], q[1], q[2], q[3]);
                const uint32_t hi = quant4(q[4], q[5], q[6], q[7]);
                const uint64_t data = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
                const uint32_t offset = dst0 + static_cast<uint32_t>(mi) * (16u * OutputStride);
                using GWord = uint64_t __attribute__((address_space(1)));
                *reinterpret_cast<GWord*>(reinterpret_cast<uintptr_t>(output) + offset) = data;
            }
        }
        if constexpr (M16Tiles >= 9) {
            if (128u + xrow < static_cast<unsigned>(valid_m)) {
                constexpr int mi = 8;
                float chosen = 1.e-10f;
                const auto* table = reinterpret_cast<const Peak4*>(lds);
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const Peak4 values = table[512 + 16 * pair + xrow];
                    chosen = fmaxf(fmaxf(chosen, values[0]), values[1]);
                    chosen = fmaxf(fmaxf(chosen, values[2]), values[3]);
                }
                if (wave == 0 && lane < 16)
                    output_scale[wfp4a8_scale_offset<kTuneV41, ScaleGroups>(128 + xrow, group)] = chosen * (1.f / 448.f);
                const float factor = __frcp_rn(chosen);
                constexpr float kScaleInv = 1.0f / (1.0f / 448.0f);
                const float inv_amax = factor;
                const auto inv2 = make_float2(inv_amax, inv_amax);
                const auto k2 = make_float2(kScaleInv, kScaleInv);
                float q[8];
                #pragma unroll
                for (int side = 0; side < 2; ++side) {
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const auto& acc = c[0][2 * mi + side];
                        const auto a = make_float2(acc[2 * p], acc[2 * p + 1]);
                        const auto scaled = wfp4a8_pk_mul_f32(a, k2);
                        const auto q2 = wfp4a8_pk_mul_f32(scaled, inv2);
                        q[4 * p + side] = q2.x;
                        q[4 * p + side + 2] = q2.y;
                    }
                }
                const uint32_t lo = quant4(q[0], q[1], q[2], q[3]);
                const uint32_t hi = quant4(q[4], q[5], q[6], q[7]);
                const uint64_t data = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
                const uint32_t offset = dst0 + static_cast<uint32_t>(mi) * (16u * OutputStride);
                using GWord = uint64_t __attribute__((address_space(1)));
                *reinterpret_cast<GWord*>(reinterpret_cast<uintptr_t>(output) + offset) = data;
            }
        }
        if constexpr (M16Tiles == 10) {
            if (144u + xrow < static_cast<unsigned>(valid_m)) {
                constexpr int mi = 9;
                float chosen = 1.e-10f;
                const auto* table = reinterpret_cast<const Peak4*>(lds);
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const Peak4 values = table[576 + 16 * pair + xrow];
                    chosen = fmaxf(fmaxf(chosen, values[0]), values[1]);
                    chosen = fmaxf(fmaxf(chosen, values[2]), values[3]);
                }
                if (wave == 0 && lane < 16)
                    output_scale[wfp4a8_scale_offset<kTuneV41, ScaleGroups>(144 + xrow, group)] = chosen * (1.f / 448.f);
                const float factor = __frcp_rn(chosen);
                constexpr float kScaleInv = 1.0f / (1.0f / 448.0f);
                const float inv_amax = factor;
                const auto inv2 = make_float2(inv_amax, inv_amax);
                const auto k2 = make_float2(kScaleInv, kScaleInv);
                float q[8];
                #pragma unroll
                for (int side = 0; side < 2; ++side) {
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const auto& acc = c[0][2 * mi + side];
                        const auto a = make_float2(acc[2 * p], acc[2 * p + 1]);
                        const auto scaled = wfp4a8_pk_mul_f32(a, k2);
                        const auto q2 = wfp4a8_pk_mul_f32(scaled, inv2);
                        q[4 * p + side] = q2.x;
                        q[4 * p + side + 2] = q2.y;
                    }
                }
                const uint32_t lo = quant4(q[0], q[1], q[2], q[3]);
                const uint32_t hi = quant4(q[4], q[5], q[6], q[7]);
                const uint64_t data = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
                const uint32_t offset = dst0 + static_cast<uint32_t>(mi) * (16u * OutputStride);
                using GWord = uint64_t __attribute__((address_space(1)));
                *reinterpret_cast<GWord*>(reinterpret_cast<uintptr_t>(output) + offset) = data;
            }
        }
        return;
    }
    __syncthreads();

    int output_row_id = lane & 15;
    asm volatile("" : "+v"(output_row_id) :: "memory");
    #pragma unroll
    for (int mi = 0; mi < M16Tiles; ++mi) {
        const int row = 16 * mi + output_row_id;
        if (row >= valid_m)
            continue;
        float amax = 0.f;
        #pragma unroll
        for (int wave_idx = 0; wave_idx < kWaves; ++wave_idx)
            amax = fmaxf(amax, wave_max[row * kWaves + wave_idx]);
        const float scale = fmaxf(amax, 1.e-10f) * (1.f / 448.f);
        const float inv_scale = __frcp_rn(scale);
        if (wave == 0 && lane < 16) {
            // Each M64 allocation reserves twice the NG1 logical scale stride.
            output_scale[wfp4a8_scale_offset<kTuneV41, ScaleGroups>(row, group)] = scale;
        }
        float q[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            q[i] = c[0][2 * mi + (i & 1)][i / 2] * inv_scale;
        const uint32_t lo = wfp4a8_pack4_fp8(q[0], q[1], q[2], q[3]);
        const uint32_t hi = wfp4a8_pack4_fp8(q[4], q[5], q[6], q[7]);
        int dst = column;
        if constexpr ((M16Tiles == 8 && kMatrixLayout<kVariant, true>) ||
                      (M16Tiles >= 9 && kMlsNine<kVariant, true>))
            dst = matrix_column(column);
        *reinterpret_cast<uint64_t*>(output + row * OutputStride + dst) =
            static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    }
}

} // namespace w8

namespace w8 {

template <PrefillVariant kVariant, bool kTuneV41 = false, typename Run>
__device__ __forceinline__ void select_rows(int valid_m, Run run) {
    if (valid_m <= 16)
        run.template operator()<1>();
    else if ((kVariant == PrefillVariant::LinearM80 || uses_matrix(kVariant)) && valid_m <= 32)
        run.template operator()<2>();
    else if (kVariant == PrefillVariant::LinearM80 && valid_m <= 48)
        run.template operator()<3>();
    else if (valid_m <= 64)
        run.template operator()<4>();
    else if constexpr (kVariant == PrefillVariant::LinearM80)
        run.template operator()<5>();
    else if (valid_m <= 80)
        run.template operator()<5>();
    else if (valid_m <= 128)
        run.template operator()<8>();
    else if constexpr (!kTuneV41 && kWideTen<kVariant>) {
        if (valid_m > 144)
            run.template operator()<10>();
        else
            run.template operator()<9>();
    } else
        run.template operator()<9>();
}

template <typename Problem, typename Tile, bool kTuneV41, bool kCache>
__device__ __forceinline__ void l1(
    const int8_t* input, const int8_t* weight, const float* input_scale,
    const float* weight_scale, int valid_m, int8_t* output, float* output_scale,
    int group, char* lds, float activation_clamp, bool fast_math) {
    constexpr int H = Problem::kHidden;
    constexpr int IH = Problem::kIH;
    constexpr PrefillVariant kVariant = Tile::kVariant;
    constexpr bool FastActivation = Tile::kFastFp4Activation;
    input = w4a8_uniform_ptr(input);
    weight = w4a8_uniform_ptr(weight);
    input_scale = w4a8_uniform_ptr(input_scale);
    weight_scale = w4a8_uniform_ptr(weight_scale);
    output = w4a8_uniform_ptr(output);
    output_scale = w4a8_uniform_ptr(output_scale);
    auto run = [&]<int M16Tiles>() {
        wfp4a8_acc_t c[2][2 * M16Tiles]{};
#if defined(__FAST_MATH__) && defined(__gfx938__)
        if constexpr (FastActivation && M16Tiles == 9 && kWideTen<kVariant>) {
            gemm_nine_activated<kVariant, kCache>(input, weight, lds, valid_m,
                input_scale, weight_scale, activation_clamp, c,
                uint32_t(kTuneV41 && (blockIdx.x >= gridDim.x / 2u)));
        } else
        if constexpr (FastActivation && M16Tiles == 10 && kWideTen<kVariant>) {
            gemm_ten_activated<kVariant>(input, weight, lds, valid_m,
                input_scale, weight_scale, activation_clamp, c);
        } else
#endif
            gemm<H, 2 * IH, M16Tiles, false, Tile, kTuneV41, kCache>(input, weight, lds, valid_m, nullptr, c);
        l1_quantize<M16Tiles, FastActivation, kVariant, IH, kTuneV41>(input_scale, weight_scale, valid_m,
            output + group * kHalfN, output_scale, group, lds, activation_clamp, fast_math, c);
    };
    select_rows<kVariant, kTuneV41>(valid_m, run);
}

#if defined(__gfx938__)
template <int Rows>
__device__ __forceinline__ void transpose_l2_epilogue(
    const float* weight_scale, const float* ratios, const uint64_t* combine_rows,
    int valid_m, char* lds, wfp4a8_acc_t (&c)[2][Rows]) {
    const int tid = local_thread<true>();
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int q = lane >> 4;
    const int mmac_col = lane & 15;
    // Invert the default layout's m + 16*(n%4), reg n/4.
    const int pair = 4 * (mmac_col & 3) + (mmac_col >> 2);
    const int column = 32 * wave + 2 * pair;
    float s[2][2];
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        s[n][0] = weight_scale[column + 256 * n];
        s[n][1] = weight_scale[column + 256 * n + 1];
    }
    asm volatile("" : "+v"(s[0][0]), "+v"(s[0][1]), "+v"(s[1][0]), "+v"(s[1][1]) :: "memory");
    // All waves crossed the K34 barrier before reading K35 from bank 1.
    // Therefore bank 0 is free. Each wave owns a disjoint 1024 B panel.
    static_assert(kWaves * 1024 == kAStageBytes);
    const uint32_t base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(lds)) + wave * 1024u;
    const uint32_t put = base + 4u * (q * 16 + pair);
    const uint32_t get = base + 16u * lane;
    const int out_row = (lane >> 4) + 4 * ((lane >> 2) & 3);
    const int out_col = wave * 32 + 8 * (lane & 3);
    #pragma unroll
    for (int mi = 0; mi < Rows / 2; ++mi) {
        const int row0 = mi * 16 + 4 * q;
        const auto a = *reinterpret_cast<const wfp4a8_acc_t*>(ratios + row0);
        const auto al = make_float2(a[0], a[1]);
        const auto ah = make_float2(a[2], a[3]);
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            wfp4a8_acc_t out[2];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const auto& acc = c[n][2 * mi + j];
                const auto b = make_float2(s[n][j], s[n][j]);
                const auto lo = wfp4a8_pk_mul_f32(
                    wfp4a8_pk_mul_f32(make_float2(acc[0], acc[1]), al), b);
                const auto hi = wfp4a8_pk_mul_f32(
                    wfp4a8_pk_mul_f32(make_float2(acc[2], acc[3]), ah), b);
                out[j] = {lo.x, lo.y, hi.x, hi.y};
            }
            uint32_t words[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                words[j] = wfp4a8_cvt_pk_bf16_f32(out[0][j], out[1][j]);
            // All 64 lanes produce four words, one per source row.
            // One lane then consumes four neighboring words of one row.
            vec<uint32_t, 4> packed;
            asm volatile(
                "ds_write2_b32 %1, %3, %4 offset0:0 offset1:64\n\t"
                "ds_write2_b32 %1, %5, %6 offset0:128 offset1:192\n\t"
                "s_waitcnt lgkmcnt(0)\n\t"
                "ds_read_b128 %0, %2\n\t"
                "s_waitcnt lgkmcnt(0)"
                : "=&v"(packed) : "v"(put), "v"(get), "v"(words[0]), "v"(words[1]),
                  "v"(words[2]), "v"(words[3]) : "memory");
            const int row = 16 * mi + out_row;
            if (row < valid_m) {
                auto* dst = reinterpret_cast<hip_bfloat16*>(combine_rows[row]);
                *reinterpret_cast<vec<uint32_t, 4>*>(dst + out_col + n * 256) = packed;
            }
        }
    }
}

// Each wave owns 64 columns. Four neighboring waves form one MLS-style
// INT8 group. Keep the FP8 byte order, but publish two scales per N512
// panel, each multiplied by the routing weight exactly once.
template <int H, int Rows>
__device__ __forceinline__ void int8_l2_epilogue(
    const float* weight_scale, const float* ratios, const uint64_t* combine_rows,
    int valid_m, char* lds, wfp4a8_acc_t (&c)[2][Rows], int panel, const float* route) {
    constexpr bool vertical = Rows >= 16;
    constexpr int kRows = Rows * 8;
    const int tid = local_thread<true>();
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int q = (tid >> 4) & 3, low = tid & 15;
    const int pair = 4 * (low & 3) + (low >> 2);
    const int group = wave >> 2;
    // M128+ holds four rows per lane, short tails hold four column pairs.
    auto row_of = [&](int mi, int j) { return mi * 16 + (vertical ? 4 * q + j : low); };
    auto column_of = [&](int j) { return vertical ? pair : 4 * q + j; };
    auto* maxima = reinterpret_cast<float*>(lds);
    __syncthreads();  // Both A banks are now free.
    #pragma unroll
    for (int mi = 0; mi < Rows / 2; ++mi) {
        float peak = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = row_of(mi, j);
            if constexpr (vertical) peak = 0.f;
            // Dispatch may put a row in a different M tile on replay. Fix
            // the order of the two FP32 multiplies across all tile sizes.
            const auto a = make_float2(ratios[row], ratios[row]);
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const float* sf = weight_scale + 64 * wave + 32 * n + 2 * column_of(j);
                const auto acc = make_float2(c[n][2 * mi][j], c[n][2 * mi + 1][j]);
                const auto weighted = wfp4a8_pk_mul_f32(acc, make_float2(sf[0], sf[1]));
                const auto x = wfp4a8_pk_mul_f32(weighted, a);
                c[n][2 * mi][j] = x.x;
                c[n][2 * mi + 1][j] = x.y;
                peak = fmaxf(peak, fmaxf(fabsf(x.x), fabsf(x.y)));
            }
            if (vertical || j == 3) {
                #pragma unroll
                for (int mask = vertical ? 8 : 32; mask >= (vertical ? 1 : 16); mask >>= 1)
                    peak = fmaxf(peak, __shfl_xor(peak, mask));
                if ((vertical ? low : q) == 0)
                    maxima[wave * kRows + row] = peak;
            }
        }
    }
    __syncthreads();
    // One thread per row and G256 reduces four partial maxima. The
    // inverse table follows the partials, so readers never race writers.
    auto* inv = maxima + 8 * kRows;
    if (tid < 2 * kRows) {
        const int block = tid / kRows;
        const int row = tid % kRows;
        const float* p = maxima + block * 4 * kRows + row;
        const float peak = fmaxf(1.e-10f, fmaxf(fmaxf(p[0], p[kRows]),
                                                fmaxf(p[2 * kRows], p[3 * kRows])));
        inv[tid] = __frcp_rn(peak) * 127.f;
        if (row < valid_m) {
            const auto base = combine_rows[row] - panel * 512;
            auto* scales = reinterpret_cast<float*>(base + CombineLayout<CombineType::Int8, H>::kScaleOffset);
            scales[2 * panel + block] = (peak * (1.f / 127.f)) * route[row];
        }
    }
    __syncthreads();
    #pragma unroll
    for (int mi = 0; mi < Rows / 2; ++mi) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = row_of(mi, j);
            const float scale = inv[group * kRows + row];
            auto pack_pair = [&](int n) {
                const int a = __float2int_rn(c[n][2 * mi][j] * scale);
                const int b = __float2int_rn(c[n][2 * mi + 1][j] * scale);
                return __builtin_amdgcn_perm(b, a, 0x0c0c0400u);
            };
            const uint32_t word = __builtin_amdgcn_perm(pack_pair(1), pack_pair(0), 0x05040100u);
            if (row < valid_m)
                reinterpret_cast<uint32_t*>(combine_rows[row])[16 * wave + column_of(j)] = word;
        }
    }
}

// E4M3 return with a single FP32 restore factor per route.
template <int Rows>
__device__ __forceinline__ void fp8_l2_epilogue(
    const float* weight_scale, float* ratios, const uint64_t* combine_rows,
    int valid_m, char* lds, wfp4a8_acc_t (&c)[2][Rows]) {
    const int tid = local_thread<true>();
    const int lane = tid & 63, q = lane >> 4;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int col = wave * 64;
    const int low = lane & 15;
    using Out = vec<uint32_t, 4> __attribute__((address_space(1)));
    if constexpr (Rows >= 16) {
        const int pair = 4 * (low & 3) + (low >> 2);
        // Keep each FP32 pair on vertically adjacent MMAC accumulators.
        // The pack instruction can consume columns from separate VGPRs.
        float2 b[2][2];
        #pragma unroll
        for (int n=0; n<2; ++n) {
            #pragma unroll
            for (int j=0; j<2; ++j) {
                const float w = weight_scale[col + n*32 + pair*2 + j];
                b[n][j] = make_float2(w, w);
            }
        }
        const uint32_t desc = uint32_t(reinterpret_cast<uintptr_t>(combine_rows));
        const uint32_t base = uint32_t(reinterpret_cast<uintptr_t>(lds)) + wave * 1024u;
        const uint32_t put = base + 4u * (q * 16 + pair);
        const uint32_t get = base + 16u * lane;
        const int outrow = 4*((lane>>2)&3) + q;
        const int offset = col + 16*(lane&3);
        #pragma unroll
        for (int mi = 0; mi < Rows/2; ++mi) {
            const int row = 16*mi + outrow;
            const uint32_t ptr = desc + 8u*(row < valid_m ? row : 0);
            float2 values[2][2][2];
            const auto r = *reinterpret_cast<const wfp4a8_acc_t*>(ratios+mi*16+4*q);
            #pragma unroll
            for (int h=0; h<2; ++h) {
                #pragma unroll
                for (int n=0; n<2; ++n) {
                    #pragma unroll
                    for (int j=0; j<2; ++j) {
                        const auto& acc = c[n][2*mi+j];
                        const auto v = wfp4a8_pk_mul_f32(make_float2(acc[2*h], acc[2*h+1]), b[n][j]);
                        values[h][n][j] = v;
                    }
                }
            }
            uint32_t words[4];
            #pragma unroll
            for (int h=0; h<2; ++h) {
                float2 scaled[2][2];
                #pragma unroll
                for (int n=0; n<2; ++n) {
                    #pragma unroll
                    for (int j=0; j<2; ++j)
                        scaled[n][j] = wfp4a8_pk_mul_f32(values[h][n][j], make_float2(r[h*2], r[h*2+1]));
                }
                const auto lo = __builtin_hcu_cvt_pk_fp8_f32(scaled[0][0].x, scaled[0][1].x, 0u, false);
                const auto hi = __builtin_hcu_cvt_pk_fp8_f32(scaled[0][0].y, scaled[0][1].y, 0u, false);
                words[2*h] = __builtin_hcu_cvt_pk_fp8_f32(scaled[1][0].x, scaled[1][1].x, lo, true);
                words[2*h+1] = __builtin_hcu_cvt_pk_fp8_f32(scaled[1][0].y, scaled[1][1].y, hi, true);
            }
            vec<uint32_t,4> packed;
            uint64_t dst;
            asm volatile(
                "ds_write2_b32 %2, %5, %6 offset0:0 offset1:64\n\t"
                "ds_write2_b32 %2, %7, %8 offset0:128 offset1:192\n\t"
                "ds_read_b64 %1, %4\n\t"
                "s_waitcnt lgkmcnt(0)\n\t"
                "ds_read_b128 %0, %3\n\t"
                "s_waitcnt lgkmcnt(0)"
                : "=&v"(packed), "=&v"(dst) : "v"(put), "v"(get), "v"(ptr),
                  "v"(words[0]), "v"(words[1]), "v"(words[2]), "v"(words[3]) : "memory");
            if (row < valid_m)
                *reinterpret_cast<Out*>(dst+offset) = packed;
        }
    } else {
        float2 b[2][4];
        #pragma unroll
        for (int n=0; n<2; ++n) {
            #pragma unroll
            for (int j=0; j<4; ++j) {
                const float* w = weight_scale + col + n*32 + q*8 + j*2;
                b[n][j] = make_float2(w[0], w[1]);
            }
        }
        #pragma unroll
        for (int mi=0; mi<Rows/2; ++mi) {
            const int row = 16*mi + low;
            float2 v[2][4];
            #pragma unroll
            for (int n=0; n<2; ++n) {
                #pragma unroll
                for (int j=0; j<4; ++j) {
                    v[n][j] = wfp4a8_pk_mul_f32(make_float2(c[n][2*mi][j], c[n][2*mi+1][j]),b[n][j]);
                }
            }
            const float inv = ratios[row];
            vec<uint32_t,4> packed;
            #pragma unroll
            for (int j=0; j<4; ++j) {
                const auto a=wfp4a8_pk_mul_f32(v[0][j],make_float2(inv,inv));
                const auto d=wfp4a8_pk_mul_f32(v[1][j],make_float2(inv,inv));
                packed[j]=wfp4a8_pack4_fp8(a.x,a.y,d.x,d.y);
            }
            if (row < valid_m)
                *reinterpret_cast<Out*>(combine_rows[row]+col+16*q)=packed;
        }
    }
}

template <int Rows>
__device__ __forceinline__ void adjacent_l2_epilogue(
    const float* weight_scale, const float* ratios, const uint64_t* combine_rows,
    int valid_m, char* lds, wfp4a8_acc_t (&c)[2][Rows]) {
    static_assert(Rows == 16 || Rows == 18 || Rows == 20);
    const int tid = local_thread<true>();
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int lane = tid & 63;
    const int q = lane >> 4;
    const int mmac_col = lane & 15;
    // Invert the default layout's m + 16*(n%4), reg n/4.
    const int pair = 4 * (mmac_col & 3) + (mmac_col >> 2);
    const int column = 64 * wave + 2 * pair;
    float s[2][2];
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        s[n][0] = weight_scale[column + 32 * n];
        s[n][1] = weight_scale[column + 32 * n + 1];
    }
    asm volatile("" : "+v"(s[0][0]), "+v"(s[0][1]), "+v"(s[1][0]), "+v"(s[1][1]) :: "memory");
    // All waves crossed the K34 barrier before reading K35 from bank 1.
    // Therefore bank 0 is free. Each wave owns a disjoint 1024 B panel.
    static_assert(kWaves * 1024 == kAStageBytes);
    const uint32_t base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(lds)) + wave * 1024u;
    const uint32_t put = base + 4u * (q * 32 + pair);
    const uint32_t get = base + 16u * lane;
    const int out_row = 4 * ((lane >> 3) & 3) + (lane >> 5);
    const int out_col = wave * 64 + 8 * (lane & 7);
    #pragma unroll
    for (int mi = 0; mi < Rows / 2; ++mi) {
        const int row0 = mi * 16 + 4 * q;
        const auto a = *reinterpret_cast<const wfp4a8_acc_t*>(ratios + row0);
        const auto al = make_float2(a[0], a[1]);
        const auto ah = make_float2(a[2], a[3]);
        uint32_t words[2][4];
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            wfp4a8_acc_t out[2];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const auto& acc = c[n][2 * mi + j];
                const auto b = make_float2(s[n][j], s[n][j]);
                const auto lo = wfp4a8_pk_mul_f32(
                    wfp4a8_pk_mul_f32(make_float2(acc[0], acc[1]), al), b);
                const auto hi = wfp4a8_pk_mul_f32(
                    wfp4a8_pk_mul_f32(make_float2(acc[2], acc[3]), ah), b);
                out[j] = {lo.x, lo.y, hi.x, hi.y};
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                words[n][j] = wfp4a8_cvt_pk_bf16_f32(out[0][j], out[1][j]);
        }
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int j = 2 * half;
            vec<uint32_t, 4> packed;
            asm volatile(
                "ds_write2_b32 %1, %3, %4 offset0:0 offset1:128\n\t"
                "ds_write2_b32 %1, %5, %6 offset0:16 offset1:144\n\t"
                "s_waitcnt lgkmcnt(0)\n\t"
                "ds_read_b128 %0, %2\n\t"
                "s_waitcnt lgkmcnt(0)"
                : "=&v"(packed) : "v"(put), "v"(get), "v"(words[0][j]), "v"(words[0][j+1]),
                  "v"(words[1][j]), "v"(words[1][j+1]) : "memory");
            const int row = 16 * mi + out_row + j;
            if (row < valid_m) {
                auto* dst = reinterpret_cast<hip_bfloat16*>(combine_rows[row]);
                asm volatile("global_store_dwordx4 %0, %1, off" ::
                     "v"(reinterpret_cast<uint64_t>(dst+out_col)), "v"(packed) : "memory");
            }
        }
    }
}
#endif

template <typename Problem, typename Tile, bool kTuneV41, bool kCache>
__device__ __forceinline__ void l2(
    const int8_t* input, const int8_t* weight, const float* input_scale,
    const float* weight_scale, int valid_m, char* lds, float* ratios,
    const uint64_t* combine_rows, const float* peak, int panel, const float* route) {
    constexpr int H = Problem::kHidden;
    constexpr int IH = Problem::kIH;
    constexpr PrefillVariant kVariant = Tile::kVariant;
    constexpr auto kCombine = Tile::kCombineType;
    input = w4a8_uniform_ptr(input);
    weight = w4a8_uniform_ptr(weight);
    input_scale = w4a8_uniform_ptr(input_scale);
    weight_scale = w4a8_uniform_ptr(weight_scale);
    constexpr int kRatioRows = kVariant == PrefillVariant::LinearM80 ? kM80 : kMaxM;
    auto prepare = [&]<int Rows>() {
        wfp4a8_w8_l2_prepare_scales<Rows, Problem, Tile, kTuneV41>(
            input_scale, ratios, valid_m, peak, panel == 0 ? combine_rows : nullptr, route);
    };
    if constexpr (!kTuneV41 && kWideTen<kVariant>) {
        if (valid_m > 144) prepare.template operator()<160>();
        else prepare.template operator()<kRatioRows>();
    } else {
        prepare.template operator()<kRatioRows>();
    }
    auto run = [&]<int M16Tiles>() {
        wfp4a8_acc_t c[2][2 * M16Tiles]{};
        gemm<IH, H, M16Tiles, true, Tile, kTuneV41, kCache>(input, weight, lds, valid_m, ratios, c);
        if constexpr (kTuneV41) {
            __builtin_amdgcn_sched_barrier(0);
            if (blockIdx.x >= gridDim.x / 2u) asm volatile("s_setprio 2" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
        }
#if defined(__gfx938__)
        if constexpr (kCombine == CombineType::Int8)
            int8_l2_epilogue<H>(weight_scale, ratios, combine_rows, valid_m, lds, c, panel, route);
        else if constexpr (kCombine == CombineType::Fp8)
            fp8_l2_epilogue(weight_scale, ratios, combine_rows, valid_m, lds, c);
        else
        if constexpr ((M16Tiles == 8 && kMatrixLayout<kVariant, true>) || (M16Tiles == 9 && kMlsNine<kVariant, true>) || (M16Tiles == 10 && kWideTen<kVariant>))
            adjacent_l2_epilogue(weight_scale, ratios, combine_rows, valid_m, lds, c);
        else if constexpr (M16Tiles >= 9 && kMlsNine<kVariant, true>)
            transpose_l2_epilogue(weight_scale, ratios, combine_rows, valid_m, lds, c);
        else
#endif
            wfp4a8_w8_l2_epilogue<M16Tiles, uses_matrix(kVariant)>(weight_scale, ratios, combine_rows, valid_m, c);
    };
    select_rows<kVariant, kTuneV41>(valid_m, run);
}

} // namespace w8
} // namespace deep_gemm::mega::wfp4a8
