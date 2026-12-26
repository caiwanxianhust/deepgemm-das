// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// Standalone C++17 unit test for MegaMoE Tune KernelDescriptor <-> kernel_id
// bijection and 64-bit FNV-1a kSpecHash uniqueness across representative kernel descriptors.
//
// Compile & run (no GPU required):
//   g++ -std=c++17 -O2 -DDG_MEGA_STANDALONE_TEST -Icsrc/megamoe \
//       csrc/megamoe/core/mega_moe_registry.cpp \
//       op_test/mega_tune/tests/test_kernel_descriptor_bijection.cpp -o /tmp/test_bijection
//   /tmp/test_bijection

#include <cassert>
#include <cstdint>
#include <iostream>
#include <initializer_list>
#include <string>
#include <unordered_set>
#include <vector>

#include "core/mega_moe_registry.h"
#include "core/wfp4a8_prefill.h"

template <typename Enum>
void check_enum_bijection(std::initializer_list<Enum> values, Enum (*parse)(std::string_view)) {
    std::unordered_set<std::string> names;
    for (const auto value : values) {
        const std::string name = deep_gemm::mega::to_string(value);
        assert(name != "unknown");
        assert(parse(name) == value);
        assert(names.insert(name).second && "Duplicate enum string!");
    }
}

// Query and launch share this resolver. Cover both CU counts without a device.
void check_prefill_plans() {
    using namespace deep_gemm::mega;
    using namespace deep_gemm::mega::wfp4a8;
    auto check = [](int cus, int t, int capacity, int bucket, int d, int e, int p) {
        const auto plan = resolve_prefill_plan(6, t, capacity, cus, {});
        assert(plan.grid == 2 * cus && plan.kernel_bucket == bucket && plan.waves == 8);
        assert(plan.dispatch_shards == d && plan.prepull_experts == e && plan.pull_ctas == p);
    };
    check(64, 256, 256, 512, 4, 6, 6);
    check(64, 512, 512, 512, 8, 2, 14);
    check(64, 1024, 1024, 1024, 13, 1, 12);
    check(64, 2048, 2048, 1024, 26, 1, 14);
    check(64, 4096, 4096, 8192, 26, 1, 13);
    check(64, 8192, 8192, 8192, 24, 1, 14);
    check(64, 256, 4096, 8192, 4, 6, 6);
    check(64, 256, 8192, 8192, 8, 2, 24);
    check(64, 0, 512, 512, 8, 0, 0);
    check(72, 256, 4096, 8192, 24, 0, 0);
    check(72, 256, 8192, 8192, 4, 2, 12);
    check(72, 4096, 4096, 8192, 24, 1, 22);
    check(72, 4096, 8192, 8192, 26, 1, 20);
    assert(prefill_input_bucket(6, 320, 64) == 0);
    assert(prefill_input_bucket(6, 512, 80) == 0);
    assert(prefill_input_bucket(3, 2048, 72) == 1024);
    assert(prefill_input_bucket(8, 8192, 64) == 512);
    LaunchConfig cfg{};
    cfg.num_dispatch_ctas = 240;
    cfg.extra = Wfp4a8PrefillExtraLaunch{0, 0};
    const auto plan = resolve_prefill_plan(6, 256, 256, 64, cfg);
    assert(plan.dispatch_shards == 240 && !plan.prepull_experts && !plan.pull_ctas);
    cfg.extra = Wfp4a8PrefillExtraLaunch{48, 128};
    assert(valid_prefill_schedule(cfg, 48, 64));
    assert(!valid_prefill_schedule(cfg, 32, 64));
    cfg.extra = Wfp4a8PrefillExtraLaunch{0, 1};
    assert(!valid_prefill_schedule(cfg, 48, 64));
    cfg.extra = Wfp4a8DecodeExtraLaunch{};
    assert(!valid_prefill_schedule(cfg, 48, 64));
    cfg.extra = NoExtraLaunch{};
    cfg.num_dispatch_ctas = 241;
    assert(!valid_prefill_schedule(cfg, 48, 64));
}

int main() {
    check_prefill_plans();
    using namespace deep_gemm::mega;

    check_enum_bijection<DType>({
        DType::BF16, DType::FP8_E4M3, DType::INT8,
        DType::UINT4_PACKED, DType::FP4_E2M1_PACKED}, parse_dtype);
    check_enum_bijection<WeightLayout>({
        WeightLayout::W6_INTERLEAVE8, WeightLayout::FP8_PAIR32_SEP,
        WeightLayout::FP4_PAIR32_GUPAIR_FAST5, WeightLayout::HIPC_N32_TILE256,
        WeightLayout::HIPC_N32_PLAIN, WeightLayout::INT4_PAIR32_GUPAIR_FAST3,
        WeightLayout::HIPC_N32_TILE256_BF8}, parse_weight_layout);
    check_enum_bijection<ScaleMode>({
        ScaleMode::CHANNELWISE_FP32, ScaleMode::CHANNELWISE_FP32_DIV16,
        ScaleMode::CHANNELWISE_FP32_X64_L1_GUPAIR,
        ScaleMode::CHANNELWISE_FP32_DIV16_L1_GUPAIR_Q256}, parse_scale_mode);
    check_enum_bijection<BufferLayout>({
        BufferLayout::UNIFIED_FULL, BufferLayout::UNIFIED_RING,
        BufferLayout::DECODE_PHASED, BufferLayout::W4A8_LOCAL_TILE,
        BufferLayout::W4A8_DECODE_PHASED, BufferLayout::WFP4A8_PREFILL}, parse_buffer_layout);
    check_enum_bijection<ExecSchedule>({
        ExecSchedule::DECODE_PHASED, ExecSchedule::SPLIT_LL, ExecSchedule::SPLIT_HT,
        ExecSchedule::W4A8_SMEM, ExecSchedule::W4A8_LOCAL, ExecSchedule::WFP4A8_DECODE,
        ExecSchedule::W4A8_DECODE_PHASED, ExecSchedule::W4A8_DECODE_PDL,
        ExecSchedule::WFP4A8_PREFILL}, parse_exec_schedule);

    assert(std::string(to_string(WeightLayout::INT4_PAIR32_GUPAIR_FAST3)) == "int4_pair32_gupair_fast3");
    assert(std::string(to_string(ScaleMode::CHANNELWISE_FP32_DIV16_L1_GUPAIR_Q256)) ==
           "channelwise_fp32_div16_l1_gupair_q256");
    assert(std::string(to_string(BufferLayout::W4A8_DECODE_PHASED)) == "w4a8_decode_phased");
    assert(std::string(to_string(ExecSchedule::W4A8_DECODE_PHASED)) == "w4a8_decode_phased");
    assert(std::string(to_string(ExecSchedule::W4A8_DECODE_PDL)) == "w4a8_decode_pdl");

    static_assert(kCuMask80 == (1u << 3));
    static_assert(kCuMask64Or72Or80 == (kCuMask64 | kCuMask72 | kCuMask80));
    for (uint32_t mask = 0; mask < 16; ++mask) {
        for (const int cus : {0, 32, 64, 72, 80, 96}) {
            const bool expected = (mask & kCuMaskAny) ||
                (cus == 64 && (mask & kCuMask64)) ||
                (cus == 72 && (mask & kCuMask72)) ||
                (cus == 80 && (mask & kCuMask80));
            assert(cu_mask_matches(mask, cus) == expected);
        }
    }
    assert(!cu_mask_matches(kCuMask64Or72, 80));

    // _pf is the canonical spelling of the two independent bits together.
    const std::string plain = "decode_phased.m16k128_n128x256_w4_s2_c3";
    const char* suffixes[] = {"", "_ps", "_fc", "_pf"};
    for (uint32_t flags = 0; flags <= kTraitPackFused; ++flags) {
        auto desc = parse_kernel_id(plain);
        desc.traits = flags;
        const auto id = format_kernel_id(desc);
        assert(id == plain + suffixes[flags]);
        assert(parse_kernel_id(id) == desc);
    }
    const auto combined = parse_kernel_id(plain + "_ps_fc");
    assert(format_kernel_id(combined) == plain + "_pf");
    assert(hash_kernel_descriptor(combined) == hash_kernel_descriptor(parse_kernel_id(plain + "_pf")));

    // Out-of-range values used to alias legal descriptors after narrowing.
    for (const char* id : {"wfp4a8_decode.m65552k128_n256x256_w4_s2_c4",
                           "wfp4a8_decode.m16k128_n256x256_w260_s2_c4",
                           "wfp4a8_decode.m16k128_n256x256_w4_s2_c4_pin260",
                           "wfp4a8_decode.m16k128_n256x256_w4_s2_c4_g65536"}) {
        try {
            parse_kernel_id(id);
            assert(false && "Expected out-of-range kernel_id rejection");
        } catch (const std::invalid_argument&) {
        }
    }

    std::vector<KernelDescriptor> specs = {
        // WFP4A8 Decode
        Wfp4a8DecodeTileSpec<16, 64, 64, 2, 6>::kDesc,
        Wfp4a8DecodeTileSpec<16, 256, 256, 4, 4>::kDesc,
        Wfp4a8DecodeTileSpec<64, 256, 256, 8, 2>::kDesc,
        // WFP4A8 Prefill capacity buckets use different templates.
        Wfp4a8PrefillTileSpec<512>::kDesc,
        Wfp4a8PrefillTileSpec<1024>::kDesc,
        Wfp4a8PrefillTileSpec<8192>::kDesc,
        // W8A8 FP8 Decode
        W8a8DecodeTileSpec<16, 128, 256, 4, 3, true,  true>::kDesc,
        W8a8DecodeTileSpec<16, 128, 256, 4, 3, false, false>::kDesc,
        W8a8DecodeTileSpec<32, 128, 256, 4, 3, true,  true>::kDesc,
        W8a8DecodeTileSpec<48, 256, 256, 8, 2, true,  true>::kDesc,
        // W8A8 Unified LL
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_LL, 16, 64, 256, 256, 12, 8, 8, 4, 4, 0>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_LL, 32, 64, 256, 256, 12, 8, 8, 4, 4, 0>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_LL, 48, 64, 256, 256, 12, 8, 8, 4, 4, 0>::kDesc,
        // W8A8 Unified HT
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_HT,  64, 128,  512,  512, 16,  8,  8, 2, 2, 256>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_HT,  64,  64,  512,  512, 12,  8,  8, 2, 2, 256>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_HT,  64,  64,  768,  512, 12, 12,  8, 2, 2, 384>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_HT, 128,  64,  512,  512, 12,  8,  8, 2, 2, 256>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_HT, 128,  64,  768,  512, 12, 12,  8, 2, 2, 384>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_HT, 128,  64,  768,  768, 12, 12, 12, 2, 2, 384>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_HT, 128,  64,  512,  768, 12,  8, 12, 2, 2, 256>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_HT, 128,  64,  768,  512, 12, 12,  8, 2, 2, 128, L1TailMode::STANDARD>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_HT, 128,  64,  768,  512, 12, 12,  8, 2, 2, 128, L1TailMode::TAIL_ALL_WARP>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_HT, 128,  64,  768,  512, 12, 12,  8, 2, 2, 128, L1TailMode::MIX_WIDE4>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_HT, 128,  64, 1024,  512, 16, 16,  8, 2, 2, 512>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_HT, 128,  64, 1024,  768, 16, 16, 12, 2, 2, 512>::kDesc,
        W8a8UnifiedTileSpec<ExecSchedule::SPLIT_HT, 128,  64, 1024, 1024, 16, 16, 16, 2, 2, 512>::kDesc,
        // W4A8 Small & BM64
        W4a8TileSpec<ExecSchedule::W4A8_SMEM,  16, 8, 1, 0>::kDesc,
        W4a8TileSpec<ExecSchedule::W4A8_SMEM,  32, 8, 1, 0>::kDesc,
        W4a8TileSpec<ExecSchedule::W4A8_LOCAL, 64, 4, 3, 1>::kDesc,
        W4a8TileSpec<ExecSchedule::W4A8_LOCAL, 64, 4, 3, 2>::kDesc,
        W4a8TileSpec<ExecSchedule::W4A8_LOCAL, 64, 4, 3, 3>::kDesc,
        W4a8TileSpec<ExecSchedule::W4A8_LOCAL, 64, 4, 3, 4>::kDesc,
    };

    // Exercise the new schedules before their Step 1D TileSpec is introduced.
    for (const auto schedule : {ExecSchedule::W4A8_DECODE_PHASED, ExecSchedule::W4A8_DECODE_PDL}) {
        for (const uint16_t bm : {16, 32}) {
            KernelDescriptor d{};
            d.schedule = schedule;
            d.bm = bm;
            d.bk = 128;
            d.l1_bn = 64;
            d.l2_bn = 128;
            d.total_warps = d.l1_math_warps = d.l2_math_warps = 4;
            d.ctas_per_cu = 4;
            d.quant_group = 256;
            specs.push_back(d);
        }
    }

    const std::string prefill = "wfp4a8_prefill.m64k64_n512x512_w8_s2_c2_g256";
    for (const unsigned bucket : {512u, 1024u, 8192u}) {
        const auto d = parse_kernel_id(prefill + "_b" + std::to_string(bucket) + "_fp8");
        assert(d.input_bucket() == bucket);
        assert((d.traits & kTraitFp8Return) != 0);
    }
    for (const auto* suffix : {"", "_b512", "_b4096_fp8", "_b512_b1024_fp8", "_pf_b512_fp8"}) {
        try {
            parse_kernel_id(prefill + suffix);
            assert(false && "Malformed Prefill kernel ID accepted");
        } catch (const std::invalid_argument&) {}
    }

    std::unordered_set<uint64_t> seen_hashes;
    std::unordered_set<std::string> seen_ids;
    for (const auto& d : specs) {
        const uint64_t h = hash_kernel_descriptor(d);
        const std::string id = format_kernel_id(d);
        assert(parse_kernel_id(id) == d);
        assert(hash_kernel_descriptor(parse_kernel_id(id)) == h);
        assert(format_kernel_id(parse_kernel_id(id)) == id);
        assert(seen_hashes.insert(h).second && "Duplicate 64-bit kSpecHash!");
        assert(seen_ids.insert(id).second && "Duplicate canonical kernel_id!");
        // Emit <kernel_id> <hex_hash> for cross-language Python parity verification
        std::cout << id << " 0x" << std::hex << h << std::dec << "\n";
    }
    std::cerr << "[PASS] C++ KernelDescriptor uniqueness verified across "
              << specs.size() << " specs\n";
    return 0;
}
