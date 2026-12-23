// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Included inside decode_pair32 after the common packet and MMAC primitives.
extern "C" __device__ U32x4 load_grouped_vector(U32x4, int, int, int)
    __asm("llvm.amdgcn.raw.buffer.load.v4i32");

__device__ __forceinline__ void wait_activation() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
}

// The low and high nibbles of a dword form two groups of four FP8
// weights. Cross-byte carries in either shift fall outside the mask.
struct GroupCodes {
    uint64_t codes, high, shifted;

    __device__ __forceinline__ explicit GroupCodes(uint64_t bits) : codes(bits) {
        asm("v_lshrrev_b64 %0, 4, %1" : "=v"(high) : "v"(bits));
        asm("v_lshlrev_b64 %0, 4, %1" : "=v"(shifted) : "v"(bits));
    }

    __device__ __forceinline__ uint32_t index(int i) const {
        const uint32_t src = (i % 2 ? high : codes) >> ((i / 2) * 32);
        uint32_t result;
        asm("v_and_b32 %0, %1, %2" : "=v"(result) : "s"(0x07070707u), "v"(src));
        return result;
    }

    __device__ __forceinline__ uint32_t expand(int i, uint64_t table, uint32_t selector) const {
        // Restore the original sign, including negative zero.
        const uint32_t sign = (i % 2 ? codes : shifted) >> ((i / 2) * 32);
        const uint32_t bytes = __builtin_amdgcn_perm(table >> 32, uint32_t(table), selector);
        uint32_t value;
        asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(value)
            : "s"(0x80808080u), "v"(sign), "v"(bytes));
        return value;
    }
};

template <int Pending, bool Early>
__device__ __forceinline__ void expand_pair(Fragment (&out)[2], U32x4 packet, uint64_t t0, uint64_t t1) {
    // Short tiles have enough registers to prepare both fragments
    // while the table pair is in flight. Otherwise decode one at a time.
    if constexpr (!Early)
        asm volatile("s_waitcnt lgkmcnt(%c0)" :: "n"(Pending) : "memory");
    auto source = [&](int j) {
        return GroupCodes(packet[2 * j] | (uint64_t(packet[2 * j + 1]) << 32));
    };
    uint32_t selectors[2][4];
    if constexpr (Early) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const auto group = source(j);
            #pragma unroll
            for (int i = 0; i < 4; ++i) selectors[j][i] = group.index(i);
        }
        asm volatile("s_waitcnt lgkmcnt(%c0)" :: "n"(Pending) : "memory");
        __builtin_amdgcn_sched_barrier(0);
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const auto group = source(j);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t index = Early ? selectors[j][i] : group.index(i);
            out[j].words[i] = group.expand(i, j == 0 ? t0 : t1, index);
        }
    }
}

// Both grouped projections use the same 16 tables. On the four-wave BM64
// grid they stay live across all tiles, initialized once before dispatch.
__device__ __forceinline__ uint64_t* grouped_tables() {
    __shared__ __align__(128) uint64_t entries[16];
    return entries;
}

using TablePair = uint64_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ TablePair* grouped_table_pairs() {
    __shared__ __align__(16) TablePair entries[256];
    return entries;
}

__device__ __forceinline__ void init_grouped_table_pairs() {
    if (threadIdx.x < 256) {
        using Layout = GroupedFP8<4608, true>;
        const uint32_t id = threadIdx.x;
        grouped_table_pairs()[Layout::permute_pairs(id)] =
            TablePair{Layout::table(id & 15), Layout::table(id >> 4)};
    }
}

// While the first global loads are in flight, use all 256 threads to
// fill the unused tail of the K buffers. The first tile barrier publishes
// the pairs. A previous tall tile may have overwritten this space.
__device__ __forceinline__ void stage_table_pairs(uint32_t lds) {
    using Layout = GroupedFP8<4608, true>;
    static_assert(kPacketScratchBytes >= 2 * 32 * 128 + 256 * sizeof(TablePair));
    const int id = threadIdx.x;
    const TablePair bits{Layout::table(id & 15), Layout::table(id >> 4)};
    asm volatile("ds_write_b128 %0, %1 offset:8192"
                 :: "v"(lds + 16 * Layout::permute_pairs(id)), "v"(bits) : "memory");
    wait_activation();
}

template <int Offset = 8192>
__device__ __forceinline__ TablePair read_table_pair(uint32_t lds, uint32_t index) {
    uint32_t addr;
    asm("v_lshl_add_u32 %0, %1, 4, %2" : "=v"(addr) : "v"(index & 255), "v"(lds));
    TablePair pair;
    asm volatile("ds_read_b128 %0, %1 offset:%c2" : "=v"(pair) : "v"(addr), "n"(Offset) : "memory");
    return pair;
}

// A wave produces a 32-column panel, with gate/up paired inside the wave.
// Double-buffer two K128 stages on short tiles. Larger tiles use one
// stage per buffer to leave room for the extra rows of accumulators.
template <int N, int K, int Rows, int Waves, bool SeparateScatter, bool SplitReads, bool Striped, int AccRows>
__device__ __forceinline__ void stream_grouped_fp8(
    F32x4 (&acc)[AccRows][2], const char* weights, U32x4 lhs, U32x4 rhs,
    uint32_t lds, int valid_rows, int expert, int experts, int panel, int wave, int lane) {
    using Layout = GroupedFP8<N, Striped>;
    constexpr bool packet_grid = AccRows == kPacketRows / 16 && Waves == 4;
    // The eight-wave BM16 grid has room for a persistent table in static LDS.
    // The BM64 grid still reuses spare activation staging space for short tiles.
    constexpr bool persistent_pairs = SeparateScatter && Striped && Rows == 16 && Waves == 8;
    constexpr bool paired_tables = persistent_pairs || (packet_grid && Rows <= 32);
    static_assert(!packet_grid || (Striped && N == 5120 && K == 2304));
    if constexpr (packet_grid) asm volatile("" : "+v"(lane));
    constexpr int batch = Rows == 16 && !packet_grid ? 2 : 1;
    constexpr int planes = batch * 2;
    constexpr int steps = Layout::stages / batch;
    static_assert(Rows <= AccRows * 16);
    static_assert(K == Layout::stages * kStepK && (Waves == 4 || Waves == 8));
    static_assert(!SplitReads || (Rows == 48 && planes == 2));
    const int rows = __builtin_amdgcn_readfirstlane(valid_rows);
    const int col = __builtin_amdgcn_readfirstlane(expert * Layout::panels + panel);
    const int width = __builtin_amdgcn_readfirstlane(Layout::width(experts, col));
    const int stride = width * 4096;
    int offsets[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p)
        offsets[p] = Layout::first(col, lane, p, width) * 16;
    const int id_base = Layout::selector_base(experts);
    const int page_size = Layout::selector_page(experts);
    const int slot = Layout::selector_slot(col, lane);
    auto selectors = [&](int page) {
        return load_grouped_vector(rhs, slot * 16, id_base + page * page_size, 0);
    };

    const int group = lane / 8;
    const int sub = ((lane % 8) ^ group) * 16;
    auto stage_a = [&](int buffer, int step) {
        #pragma unroll
        for (int first = 0; first < Rows; first += Waves * 8 / batch) {
            const int start = first + wave / batch * 8;
            if (start < rows) {
                const int src = packet_grid ? (start + group) * K + sub :
                    (start + group) * K + (batch * step + wave % batch) * kStepK + sub;
                const int dst = lds + ((batch * buffer + wave % batch) * Rows + start) * kStepK;
                __builtin_amdgcn_raw_buffer_load_lds(lhs,
                    (__attribute__((address_space(3))) int*)dst, 16,
                    src, packet_grid ? step * kStepK : 0, 0, 0);
            }
        }
    };
    U32x4 packets[2][planes];
    auto issue = [&](int buffer, int step) {
        const int first = batch == 2 ? 0 : buffer * planes;
        #pragma unroll
        for (int p = 0; p < planes; ++p) {
            if constexpr (packet_grid) {
                packets[buffer][p] = load_grouped_vector(rhs, offsets[0], (2 * step + p) * width * 1024, 0);
            } else {
                packets[buffer][p] = load_grouped_vector(rhs, offsets[first + p], (step * batch / 2) * stride, 0);
            }
        }
    };

    // Alignment leaves bits 3..6 clear for the table index.
    uint64_t* tables;
    if constexpr (persistent_pairs) {
        tables = nullptr;
    } else if constexpr (packet_grid) {
        tables = grouped_tables();
    } else {
        __shared__ __align__(128) uint64_t local_tables[16];
        tables = local_tables;
        if (threadIdx.x < 16) tables[threadIdx.x] = Layout::table(threadIdx.x);
        wait_activation();
    }
    stage_a(0, 0);
    U32x4 ids = selectors(0);
    // G2 has just two full pages and a final pair of stages. Issue
    // all three reads together to avoid a bubble at the end of K.
    U32x4 second_page{};
    uint32_t tail = 0;
    if constexpr (packet_grid) {
        tail = reinterpret_cast<const uint32_t*>(weights + id_base + 2 * page_size)[slot];
        second_page = selectors(1);
    }
    issue(0, 0);
    if constexpr (paired_tables && !persistent_pairs) stage_table_pairs(lds);
    auto compute = [&](auto slot_tag, int step, auto last_tag) {
        constexpr int buffer = decltype(slot_tag)::value;
        constexpr bool last = decltype(last_tag)::value;
        if constexpr (packet_grid) {
            // vmcnt(0) must also be visible to the compiler. Otherwise it
            // can drain the next prefetch on first use of the current ids.
            __builtin_amdgcn_sched_barrier(0);
            __builtin_amdgcn_s_waitcnt(0x0f70);
            __builtin_amdgcn_sched_barrier(0);
        } else {
            wait_global();
        }
        const uint32_t word = packet_grid ? (step >= 16 ? tail : ids[0]) :
                              batch == 2 ? ids[0] : ids[0] >> (buffer * 16);
        const uint32_t packed_ids = paired_tables ? word : Layout::permute_pairs(word);
        if constexpr (batch == 2 || buffer == 1)
            ids = __builtin_shufflevector(ids, ids, 1, 2, 3, 0);
        tile_barrier();
        if constexpr (!last) {
            stage_a(1 - buffer, step + 1);
            issue(1 - buffer, step + 1);
        }
        Fragment a[Rows / 16][planes];
        auto read_a = [&](int first, int end) {
            #pragma unroll
            for (int r = 0; r < Rows / 16; ++r) {
                #pragma unroll
                for (int p = first; p < end; ++p) {
                    const int row = r * 16 + lane % 16;
                    const int k = (lane / 16 + (p % 2) * 4) ^ (row % 8);
                    if constexpr (packet_grid) {
                        // Share address registers across all row groups and buffers.
                        const int base = lds + (lane % 16) * kStepK + k * 16;
                        const int offset = ((batch * buffer + p / 2) * Rows + r * 16) * kStepK;
                        asm volatile("ds_read_b128 %0, %1 offset:%c2"
                            : "=v"(a[r][p].words) : "v"(base), "n"(offset) : "memory");
                    } else {
                        const int addr = lds + ((batch * buffer + p / 2) * Rows + row) * kStepK + k * 16;
                        asm volatile("ds_read_b128 %0, %1" : "=v"(a[r][p].words) : "v"(addr) : "memory");
                    }
                }
            }
        };
        read_a(0, SplitReads ? 1 : planes);
        if constexpr (packet_grid) {
            if constexpr (!last && buffer == 1) {
                if (step == 7) ids = second_page;
            }
        } else if constexpr (!last) {
            const int stage = (step + 1) * batch;
            if (stage % 8 == 0) {
                if (N == 5120 && stage == 16) {
                    const auto* tail = weights + id_base + 2 * page_size;
                    ids[0] = reinterpret_cast<const uint32_t*>(tail)[slot];
                } else {
                    ids = selectors(stage / 8);
                }
            }
        }
        uint64_t table[2 * planes];
        if constexpr (paired_tables) {
            #pragma unroll
            for (int p = 0; p < planes; ++p) {
                const auto pair = [&] {
                    if constexpr (persistent_pairs) {
                        const uint32_t base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(grouped_table_pairs()));
                        return read_table_pair<0>(base, packed_ids >> (8 * p));
                    } else {
                        return read_table_pair(lds, packed_ids >> (16 * buffer + 8 * p));
                    }
                }();
                table[2 * p] = pair[0];
                table[2 * p + 1] = pair[1];
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 2 * planes; ++i) {
                const int shift = 4 * i + (packet_grid ? 16 * buffer : 0);
                const uint32_t bits = shift == 0 ? packed_ids << 3 : packed_ids >> (shift - 3);
                const uint32_t base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(tables));
                uint32_t addr;
                asm("v_and_or_b32 %0, %1, %2, %3" : "=v"(addr) : "v"(bits), "s"(120), "v"(base));
                asm volatile("ds_read_b64 %0, %1" : "=v"(table[i]) : "v"(addr) : "memory");
            }
        }
        auto consume = [&](auto plane_tag) {
            constexpr int p = decltype(plane_tag)::value;
            // Release the first three A fragments before loading the second
            // K64 when the four-wave schedule needs the extra registers.
            if constexpr (SplitReads && p == 1) {
                __builtin_amdgcn_sched_barrier(0);
                read_a(1, planes);
            }
            // A loads precede the ordered LDS reads. Each MMAC
            // pair needs only its own two tables. Drain the last pair.
            constexpr int pending = (paired_tables ? 1 : 2) * (planes - p - 1);
            Fragment b[2];
            expand_pair<pending, paired_tables>(b, packets[buffer][p], table[2 * p], table[2 * p + 1]);
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    #pragma unroll
                    for (int r = 0; r < Rows / 16; ++r) {
                        acc[r][j] = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
                            a[r][p].halves[k], b[j].halves[k], acc[r][j], 0, 0);
                    }
                }
            }
        };
        consume(std::integral_constant<int, 0>{});
        consume(std::integral_constant<int, 1>{});
        if constexpr (planes == 4) {
            consume(std::integral_constant<int, 2>{});
            consume(std::integral_constant<int, 3>{});
        }
    };
    using Even = std::integral_constant<int, 0>;
    using Odd = std::integral_constant<int, 1>;
    #pragma unroll 1
    for (int step = 0; step < steps - 2; step += 2) {
        compute(Even{}, step, std::false_type{});
        compute(Odd{}, step + 1, std::false_type{});
    }
    if constexpr (steps % 2 == 0) {
        compute(Even{}, steps - 2, std::false_type{});
        compute(Odd{}, steps - 1, std::true_type{});
    } else {
        compute(Even{}, steps - 1, std::true_type{});
    }
    if constexpr (!SeparateScatter && N == 5120) tile_barrier();
}

// The tallest groups already need 32 accumulator VGPRs. Keep the
// 128-column panel and halve K so both stages and the paired tables fit.
__device__ __forceinline__ void stream_g2_k64(
    F32x4 (&acc)[4][2], const char* weights, U32x4 lhs, U32x4 rhs, uint32_t lds,
    int expert, int experts, int panel, int wave, int lane) {
    constexpr int N = 5120, K = 2304;
    using Layout = GroupedFP8<N, true>;
    constexpr int steps = K / 64;
    static_assert(kPacketRows == 64 && steps % 4 == 0);
    asm volatile("" : "+v"(lane));
    const int col = __builtin_amdgcn_readfirstlane(expert * Layout::panels + panel);
    const int width = __builtin_amdgcn_readfirstlane(Layout::width(experts, col));
    const int offset = Layout::first(col, lane, 0, width) * 16;
    const int slot = Layout::selector_slot(col, lane);
    const int id_base = Layout::selector_base(experts);
    const int page_size = Layout::selector_page(experts);
    auto selectors = [&](int page) {
        return load_grouped_vector(rhs, slot * 16, id_base + page * page_size, 0);
    };
    // Each wave writes one 16x64 fragment. Padding lanes read zero via
    // the lhs descriptor, which is bounded by valid_rows * K.
    const int src_row = wave * 16 + lane / 4;
    const int sub = ((lane % 4) ^ (src_row / 2 % 4)) * 16;
    U32x4 packets[2];
    auto issue = [&](int buffer, int step) {
        const int src = src_row * K + step * 64 + sub;
        const uint32_t dst = lds + (buffer * kPacketRows + wave * 16) * 64;
        __builtin_amdgcn_raw_buffer_load_lds(
            lhs, (__attribute__((address_space(3))) int*)dst, 16, src, 0, 0, 0);
        packets[buffer] = load_grouped_vector(rhs, offset, step * width * 1024, 0);
    };
    U32x4 ids = selectors(0);
    const U32x4 second_page = selectors(1);
    const uint32_t tail = reinterpret_cast<const uint32_t*>(weights + id_base + 2 * page_size)[slot];
    issue(0, 0);
    stage_table_pairs(lds);
    auto compute = [&](auto tag, int step, auto last_tag) {
        constexpr int pos = decltype(tag)::value;
        constexpr int buffer = pos % 2;
        constexpr bool last = decltype(last_tag)::value;
        __builtin_amdgcn_sched_barrier(0);
        __builtin_amdgcn_s_waitcnt(0x0f70);
        __builtin_amdgcn_sched_barrier(0);
        const uint32_t word = step >= 32 ? tail : ids[0];
        if constexpr (pos == 3) ids = __builtin_shufflevector(ids, ids, 1, 2, 3, 0);
        tile_barrier();
        if constexpr (!last) issue(1 - buffer, step + 1);
        const int row = lane % 16;
        const int base = lds + row * 64 + ((lane / 16) ^ (row / 2 % 4)) * 16;
        Fragment a[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            asm volatile("ds_read_b128 %0, %1 offset:%c2" : "=v"(a[r].words)
                         : "v"(base), "n"((buffer * kPacketRows + r * 16) * 64) : "memory");
        if constexpr (pos == 3 && !last) {
            if (step == 15) ids = second_page;
        }
        const auto tables = read_table_pair(lds, word >> (8 * pos));
        Fragment b[2];
        expand_pair<0, false>(b, packets[buffer], tables[0], tables[1]);
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    acc[r][j] = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
                        a[r].halves[part], b[j].halves[part], acc[r][j], 0, 0);
            }
        }
    };
    auto four = [&](int step, auto last) {
        compute(std::integral_constant<int, 0>{}, step, std::false_type{});
        compute(std::integral_constant<int, 1>{}, step + 1, std::false_type{});
        compute(std::integral_constant<int, 2>{}, step + 2, std::false_type{});
        compute(std::integral_constant<int, 3>{}, step + 3, last);
    };
    #pragma unroll 1
    for (int step = 0; step < steps - 4; step += 4) four(step, std::false_type{});
    four(steps - 4, std::true_type{});
    tile_barrier();
}

// Two adjacent panels share an 8-byte read for each K256. Each lane
// uses one dword per panel, with one byte of table indices for each K64.
using PanelIds = uint32_t __attribute__((ext_vector_type(2)));
extern "C" __device__ PanelIds load_panel_ids(U32x4, int, int, int)
    __asm("llvm.amdgcn.raw.buffer.load.v2i32");

// Four waves cover 256 columns. Each wave reuses the same A fragments
// for two gate/up pairs. At 48 rows the two K128 stages occupy all
// 12 KiB, so read the small tables separately. At 64 rows halve K.
template <int Rows>
__device__ __forceinline__ void grouped_g1_pair(const char* matrix_a, const float* a_scale,
                                                const char* matrix_b, const float* b_scale, int column_base,
                                                int valid_rows, hip_bfloat16* scratch, uint16_t* activation,
                                                float clamp, bool fast_math, int expert, int experts) {
    static_assert(Rows == 16 || Rows == 32 || Rows == 48 || Rows == 64);
    constexpr int N = 4608, K = 5120;
    constexpr int M = Rows / 16;
    constexpr int units = Rows == 64 ? 1 : 2;
    constexpr int block_k = units * 64;
    constexpr int steps = K / block_k;
    constexpr int period = 256 / block_k;  // steps per selector read
    constexpr bool paired_tables = Rows != 48;
    static_assert(steps % period == 0 && 2 * Rows * block_k <= (paired_tables ? 8192 : kPacketScratchBytes));
    using Layout = GroupedFP8<N, true>;
    const auto lhs = resource(matrix_a, valid_rows * K);
    const auto rhs = resource(matrix_b, experts * Layout::bytes_per_expert);
    const uint32_t lds = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(scratch));
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / kWarpSize);
    int lane = threadIdx.x % kWarpSize;
    asm volatile("" : "+v"(lane));
    const int col0 = wave * 2;
    const int col = __builtin_amdgcn_readfirstlane(expert * Layout::panels + column_base / 32 + col0);
    const int width = __builtin_amdgcn_readfirstlane(Layout::width(experts, col));
    const int offset = Layout::first(col, lane, 0, width) * 16;
    U32x4 packets[2][units][2];
    auto issue = [&](int buffer, int step) {
        #pragma unroll
        for (int p = 0; p < units; ++p) {
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                packets[buffer][p][j] = load_grouped_vector(
                    rhs, offset + j * 512, (step * units + p) * (width * 1024), 0);
        }
    };
    PanelIds ids;
    auto select = [&](int page) {
        const int slot = Layout::selector_slot(col / 2, lane);
        ids = load_panel_ids(rhs, slot * sizeof(PanelIds), Layout::panel_ids_page(experts, page), 0);
    };
    // Padding rows are outside the lhs descriptor. Its vector offset
    // always includes the row, even when the K step is a scalar offset.
    auto load_a = [&](int buffer, int step) {
        constexpr int group_rows = 1024 / block_k;
        constexpr int lanes = block_k / 16;
        #pragma unroll
        for (int first = 0; first < Rows; first += 4 * group_rows) {
            const int start = first + wave * group_rows;
            if (start >= Rows) continue;
            const int r = start + lane / lanes;
            const int bank = Rows == 64 ? r / 2 % 4 : r % 8;
            const int src = r * K + ((lane % lanes) ^ bank) * 16;
            const uint32_t dst = lds + (buffer * Rows + start) * block_k;
            __builtin_amdgcn_raw_buffer_load_lds(lhs, (__attribute__((address_space(3))) int*)dst, 16, src,
                                                 step * block_k, 0, 0);
        }
    };
    F32x4 acc[2][M][2]{};
    select(0);
    load_a(0, 0);
    issue(0, 0);
    if constexpr (paired_tables) stage_table_pairs(lds);
    auto compute = [&](auto pos_tag, int step, auto last_tag) {
        constexpr int pos = decltype(pos_tag)::value;
        constexpr int s = pos % 2;
        constexpr bool last = decltype(last_tag)::value;
        __builtin_amdgcn_sched_barrier(0);
        __builtin_amdgcn_s_waitcnt(0x0f70);
        __builtin_amdgcn_sched_barrier(0);
        const PanelIds word = ids;
        tile_barrier();
        if constexpr (!last) {
            if constexpr (pos == period - 1) select((step + 1) / period);
            load_a(1 - s, step + 1);
            if constexpr (paired_tables) issue(1 - s, step + 1);
        }
        Fragment A[units][M];
        auto read_a = [&](int p) {
            const int r = lane % 16;
            const int bank = Rows == 64 ? r / 2 % 4 : r % 8;
            const int base = lds + r * block_k + ((lane / 16 + p * 4) ^ bank) * 16;
            #pragma unroll
            for (int m = 0; m < M; ++m)
                asm volatile("ds_read_b128 %0, %1 offset:%c2" : "=v"(A[p][m].words)
                             : "v"(base), "n"((s * Rows + m * 16) * block_k) : "memory");
        };
        TablePair table[units][2];
        auto lookup = [&](int p, int j) {
            if constexpr (paired_tables) {
                table[p][j] = read_table_pair(lds, word[j] >> ((pos * units + p) * 8));
            } else {
                const uint32_t base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(grouped_tables()));
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int shift = s * 16 + p * 8 + i * 4;
                    const uint32_t selector = Layout::permute_pairs(word[j]);
                    const uint32_t bits = shift == 0 ? selector << 3 : selector >> (shift - 3);
                    uint32_t addr;
                    asm("v_and_or_b32 %0, %1, %2, %3" : "=v"(addr) : "v"(bits), "s"(120), "v"(base));
                    uint64_t entry;
                    asm volatile("ds_read_b64 %0, %1" : "=v"(entry) : "v"(addr) : "memory");
                    table[p][j][i] = entry;
                }
            }
        };
        auto consume = [&](int p, int j, auto allowance) {
            constexpr int pending = decltype(allowance)::value * (paired_tables ? 1 : 2);
            Fragment B[2];
            expand_pair<pending, (Rows <= 32)>(B, packets[s][p][j], table[p][j][0], table[p][j][1]);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int m = 0; m < M; ++m)
                        acc[j][m][i] = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
                            A[p][m].halves[h], B[i].halves[h], acc[j][m][i], 0, 0);
                }
            }
        };
        #pragma unroll
        for (int p = 0; p < units; ++p) {
            if (p == 1) __builtin_amdgcn_sched_barrier(0);
            read_a(p);
            // The 64-row tile already has 64 accumulator registers.
            // Fetch its second pair only after consuming the first.
            lookup(p, 0);
            if constexpr (Rows != 64) lookup(p, 1);
            consume(p, 0, std::integral_constant<int, Rows == 64 ? 0 : 1>{});
            if constexpr (Rows == 64) lookup(p, 1);
            consume(p, 1, std::integral_constant<int, 0>{});
        }
        if constexpr (Rows == 48 && !last) issue(1 - s, step + 1);
    };
    auto run = [&](int step, auto last) {
        compute(std::integral_constant<int, 0>{}, step, std::false_type{});
        if constexpr (period == 4) {
            compute(std::integral_constant<int, 1>{}, step + 1, std::false_type{});
            compute(std::integral_constant<int, 2>{}, step + 2, std::false_type{});
            compute(std::integral_constant<int, 3>{}, step + 3, last);
        } else {
            compute(std::integral_constant<int, 1>{}, step + 1, last);
        }
    };
    #pragma unroll 1
    for (int step = 0; step < steps - period; step += period) run(step, std::false_type{});
    run(steps - period, std::true_type{});

    // Recompute the output lane after the long K loop to free the
    // input fragment coordinates before the scale loads.
    int store_lane = threadIdx.x % kWarpSize;
    asm volatile("" : "+v"(store_lane));
    // A contiguous FP32 scale slice need not be vector aligned.
    F32x4 channel_scale[2][2];
    float row_scale[M]{};
    auto output_col = [&](int j) {
        return column_base / 2 + (col0 + j) * 16 + store_lane / 16 * 4;
    };
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int idx = output_col(j);
        #pragma unroll
        for (int c = 0; c < 2; ++c)
            __builtin_memcpy(&channel_scale[j][c], b_scale + idx + c * (N / 2), sizeof(F32x4));
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        const int r = store_lane % 16 + 16 * m;
        if (r < valid_rows) row_scale[m] = a_scale[r];
    }
    const int row = store_lane % 16;
    using Bf16x4 = uint16_t __attribute__((ext_vector_type(4)));
    #pragma unroll
    for (int m = 0; m < M; m++) {
        const int r = row + m * 16;
        if (r < valid_rows) {
            float scale = row_scale[m];
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                const int start = output_col(j);
                Bf16x4 values;
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    uint16_t terms[2];
                    #pragma unroll
                    for (int b = 0; b < 2; b++) {
                        float v;
                        asm("v_mul_f32 %0, %1, %2" : "=v"(v) : "v"(scale), "v"(acc[j][m][b][i]));
                        terms[b] = bf16_bits(v * channel_scale[j][b][i]);
                    }
                    values[i] = decode_swiglu_bits<false>(terms[0], terms[1], clamp, fast_math);
                }
                *reinterpret_cast<Bf16x4*>(activation + r * (N / 2) + start) = values;
            }
        }
    }
}
