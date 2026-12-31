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

// A default-constructed launch is valid in both phases. A handle alone must
// never make the other phase's buffer eligible for a launch.
void check_prefill_phase_guard() {
    using namespace deep_gemm::mega;
    using namespace deep_gemm::mega::wfp4a8;
    KernelRegistry registry;
    auto add = [&](KernelKeyMeta meta) {
        meta.launch = [](const MegaMoeTensorArgs&, const LaunchConfig&, int, hipStream_t) {};
        return registry.register_kernel(std::move(meta));
    };
    using Decode = Wfp4a8DecodeTileSpec<16, 512, 256, 8, 2>;
    using Standard = Wfp4a8PrefillTileSpec<PrefillVariant::Standard>;
    using Generic = ProblemSpec<0, 0, 0>;
    const auto decode = add(make_kernel_meta<Wfp4a8DecodeContract, V41EP8, Decode>(kCuMask64Or72));
    const auto standard = add(make_kernel_meta<Wfp4a8PrefillContract, V41EP8, Standard>(kCuMask64Or72));
    const auto generic = add(make_kernel_meta<Wfp4a8PrefillContract, Generic, Wfp4a8PrefillW4TileSpec<1>>(kCuMask64Or72));

    MegaMoeTensorArgs args{};
    auto rejected = [&](KernelHandle handle, LaunchConfig rt = {}) {
        try {
            registry.launch(handle, args, rt, 64, nullptr);
            assert(false && "Cross-phase launch accepted");
        } catch (const std::runtime_error&) {}
    };
    registry.launch(decode, args, {}, 64, nullptr);
    rejected(generic);
    rejected(standard);
    LaunchConfig empty_prefill{};
    empty_prefill.extra = Wfp4a8PrefillExtraLaunch{};
    rejected(decode, empty_prefill);
    rejected(standard, empty_prefill);
    args.prefill_input = PrefillInputKind::ManualLinear;
    registry.launch(generic, args, {}, 64, nullptr);
    rejected(decode);
    args.prefill_input = PrefillInputKind::K8;
    registry.launch(standard, args, empty_prefill, 64, nullptr);
    rejected(decode);
}

// Exercise exact and wildcard EP4 registrations in an isolated registry.
void check_prefill_topology() {
    using namespace deep_gemm::mega;
    using namespace deep_gemm::mega::wfp4a8;
    KernelRegistry registry;
    auto add = [&](KernelKeyMeta meta) {
        meta.launch = [](const MegaMoeTensorArgs&, const LaunchConfig&, int, hipStream_t) {};
        registry.register_kernel(std::move(meta));
    };
    PrefillOptions options;
    options.scheduler = true;
    auto select = [&](int ep, int epr, int cus = 64) {
        return select_prefill({ep, epr}, 4096, 6, 5120, 2304, cus, options, registry);
    };

    using Standard = Wfp4a8PrefillTileSpec<PrefillVariant::Standard, CombineType::Bf16>;
    auto select42 = [&](int cap, std::optional<bool> specialized = std::nullopt) {
        return select_prefill({8, 32}, cap, 8, 6144, 2048, 64, options, registry, specialized).path;
    };
    assert(select42(8192) == PrefillPath::Generic);
    add(make_kernel_meta<Wfp4a8PrefillContract, V42EP8, Standard>(kCuMask64Or72));
    for (int cap : {64, 128, 384, 768, 1024, 1536, 2048, 3072, 8192, 14336}) {
        assert(select42(cap) == PrefillPath::Specialized);
        options.ngroup = 1;
        assert(select42(cap) == PrefillPath::Specialized);
        options.ngroup.reset();
    }
    options.ngroup = 4;
    for (auto path : {std::optional<bool>{}, std::optional<bool>{true}}) {
        try {
            select42(1536, path);
            assert(false && "NG4 must not bypass the G256 specialization");
        } catch (const std::runtime_error& e) {
            assert(std::string(e.what()).find("W4A8_L1_NGROUP") != std::string::npos);
        }
    }
    assert(select42(8192, false) == PrefillPath::Generic);
    assert(select42(1536, false) == PrefillPath::Generic);
    assert(options.checked_ngroup(2048) == 4);
    options.ngroup.reset();
    assert(options.checked_ngroup(2048) == 1);
    for (int group : {1, 2, 3, 4}) {
        options.ngroup = group;
        assert(options.checked_ngroup(3072) == group);
    }
    // IH=2048 has eight L1 tiles, so NG3 cannot partition it.
    for (int group : {-1, 0, 3, 5}) {
        options.ngroup = group;
        try {
            options.checked_ngroup(2048);
            assert(false && "Invalid Generic NGROUP accepted");
        } catch (const std::runtime_error& e) {
            assert(std::string(e.what()).find("W4A8_L1_NGROUP") != std::string::npos);
        }
    }
    options.ngroup.reset();

    using Shape = ProblemSpec<6, 5120, 2304>;
    using EP4 = ProblemSpec<6, 5120, 2304, 96, 4>;
    using Tile = Wfp4a8PrefillTileSpec<PrefillVariant::Overlap, CombineType::Bf16>;
    using Fp8Tile = Wfp4a8PrefillTileSpec<PrefillVariant::Overlap, CombineType::Fp8>;
    static_assert(default_prefill_hash(PrefillVariant::Overlap) == Tile::kSpecHash);
    assert(select(4, 96).path == PrefillPath::Generic);
    add(make_kernel_meta<Wfp4a8PrefillContract, Shape, Tile>(kCuMask64Or72));
    add(make_kernel_meta<Wfp4a8PrefillContract, EP4, Fp8Tile>(kCuMask64Or72));
    // Neither wildcard BF16 nor exact FP8 can stand in for mandatory exact BF16.
    const auto fallback = select(4, 96);
    assert(fallback.path == PrefillPath::Generic && !fallback.model);
    add(make_kernel_meta<Wfp4a8PrefillContract, EP4, Tile>(kCuMask64));
    const auto config = select(4, 96);
    assert(config.path == PrefillPath::Specialized && config.model);
    assert(select(8, 96).path == PrefillPath::Generic && select(4, 48).path == PrefillPath::Generic);
    assert(select(4, 96, 72).path == PrefillPath::Generic);
    options.scheduler = false;
    assert(select(4, 96).path == PrefillPath::Generic);
    options.scheduler = true;
    options.cached_control = false;
    assert(select(4, 96).path == PrefillPath::Generic);
    options.cached_control = true;
    options.ngroup = 3;
    assert(select(4, 96).path == PrefillPath::Generic);
    options.ngroup.reset();
    options.eight_waves = 0;
    assert(select(4, 96).path == PrefillPath::Generic);
    options.eight_waves.reset();
    options.grid = 128;
    assert(select(4, 96).path == PrefillPath::Generic);
    auto generic = generic_prefill_plan(64);
    apply_launch_overrides(generic, options, 96);
    assert(generic.grid == 128);

    options.eight_waves = 1;
    options.grid = 240;
    options.dispatch_shards = 8;
    assert(select(4, 96).path == PrefillPath::Specialized);
    auto manual = resolve_prefill_plan(*config.model, 4096, 4096, 64, {});
    apply_launch_overrides(manual, options, 96);
    assert(manual.grid == 240 && manual.dispatch_shards == 8);

    // A tactic may select any of the 96 local experts and override the measured split.
    const auto& ep4 = *config.model;
    const auto base = resolve_prefill_plan(ep4, 1024, 4096, 64, {});
    assert(ep4.default_variant({1024, 4096, 64, CombineType::Fp8}) == PrefillVariant::Overlap && base.prepull_experts == 2 && base.pull_ctas == 14);
    assert(base.dispatch_shards == 13);
    // A new implementation can opt into a different set of launch options.
    constexpr auto ep2 = prefill_model<ProblemSpec<6, 5120, 2304, 96, 2>>(
        PrefillSchedules::WithOverlap, standard_capacity,
        [](const PrefillOptions& opts) { return opts.ngroup == 3; });
    PrefillOptions alternate;
    alternate.ngroup = 3;
    assert(ep2.accepts_options(alternate));
    assert(!ep4.accepts_options(alternate));
    assert(!find_prefill_model(6, 5120, 2304, 96, 2));
    const auto other = resolve_prefill_plan(ep2, 1024, 4096, 64, {});
    assert(!other.prepull_experts && !other.pull_ctas);
    LaunchConfig rt{};
    rt.num_dispatch_ctas = 17;
    rt.extra = Wfp4a8PrefillExtraLaunch{96, 12};
    const auto plan = resolve_prefill_plan(ep4, 1024, 4096, 64, rt);
    assert(plan.dispatch_shards == 17 && plan.prepull_experts == 96 && plan.pull_ctas == 12);
    rt.extra = Wfp4a8PrefillExtraLaunch{97, 12};
    assert(!valid_prefill_schedule(rt, ep4.epr, 64));
}

// Query and launch share this resolver. Cover both CU counts without a device.
void check_prefill_plans() {
    using namespace deep_gemm::mega;
    using namespace deep_gemm::mega::wfp4a8;
    const auto& v41 = *find_prefill_model(6, 5120, 2304, 48, 8);
    auto check = [&](int cus, int t, int capacity, PrefillVariant variant, int d, int e, int p) {
        const auto plan = resolve_prefill_plan(v41, t, capacity, cus, {});
        assert(plan.grid == 2 * cus);
        assert(v41.default_variant({t, capacity, cus, CombineType::Fp8}) == variant);
        assert(plan.dispatch_shards == d && plan.prepull_experts == e && plan.pull_ctas == p);
        const auto int8 = resolve_prefill_plan(v41, t, capacity, cus, {}, CombineType::Int8);
        assert(int8.grid == plan.grid);
        assert(v41.default_variant({t, capacity, cus, CombineType::Int8}) == variant);
        assert(int8.dispatch_shards == d && int8.prepull_experts == e && int8.pull_ctas == p);
    };
    check(64, 256, 256, PrefillVariant::Standard, 4, 6, 6);
    check(64, 512, 512, PrefillVariant::Standard, 8, 2, 14);
    check(64, 1024, 1024, PrefillVariant::Standard, 13, 1, 12);
    // V4.1 uses 11 pull CTAs for exact-size 2K/4K/8K buffers on both devices.
    check(64, 2048, 2048, PrefillVariant::Standard, 26, 1, 11);
    check(64, 2048, 8192, PrefillVariant::Overlap, 26, 1, 14);
    check(64, 2048, 20480, PrefillVariant::Overlap, 26, 1, 14);
    check(64, 4096, 4096, PrefillVariant::Overlap, 26, 1, 11);
    check(64, 8192, 8192, PrefillVariant::Overlap, 24, 1, 11);
    check(64, 256, 4096, PrefillVariant::Standard, 4, 6, 6);
    check(64, 256, 8192, PrefillVariant::Standard, 8, 2, 24);
    check(64, 0, 512, PrefillVariant::Standard, 8, 0, 0);
    check(72, 256, 4096, PrefillVariant::Standard, 24, 0, 0);
    check(72, 256, 8192, PrefillVariant::Standard, 4, 2, 12);
    check(72, 1024, 20480, PrefillVariant::Standard, 13, 1, 18);
    check(72, 8192, 20480, PrefillVariant::Overlap, 24, 1, 11);
    check(72, 2048, 2048, PrefillVariant::Standard, 26, 1, 11);
    check(72, 4096, 4096, PrefillVariant::Overlap, 24, 1, 11);
    check(72, 8192, 8192, PrefillVariant::Overlap, 24, 1, 11);
    check(72, 4096, 8192, PrefillVariant::Overlap, 24, 1, 11);
    check(64, 4096, 20480, PrefillVariant::Overlap, 26, 1, 11);
    check(72, 10240, 20480, PrefillVariant::Overlap, 24, 1, 11);
    assert(resolve_prefill_plan(v41, 4096, 4096, 64, {}, CombineType::Bf16).pull_ctas == 20);
    assert(resolve_prefill_plan(v41, 4096, 4096, 72, {}, CombineType::Bf16).pull_ctas == 22);
    using V = PrefillVariant;
    // Stage 1 may choose the other K8 implementation with an empty launch.
    const auto pinned = resolve_prefill_plan(v41, 1024, 8192, 64, {}, CombineType::Fp8, V::Overlap);
    assert(pinned.dispatch_shards == 13);
    assert(pinned.prepull_experts == 1 && pinned.pull_ctas == 12);
    LaunchConfig partial{};
    partial.num_dispatch_ctas = 27;
    partial.extra = Wfp4a8PrefillExtraLaunch{};
    const auto trial = resolve_prefill_plan(v41, 4096, 8192, 64, partial, CombineType::Fp8, V::Standard);
    assert(trial.dispatch_shards == 27);
    assert(trial.prepull_experts == 1 && trial.pull_ctas == 11);
    try {
        const auto& v42 = *find_prefill_model(8, 6144, 2048, 32, 8);
        resolve_prefill_plan(v42, 4096, 8192, 64, {}, CombineType::Fp8, V::Overlap);
        assert(false && "Unsupported Overlap schedule accepted");
    } catch (const std::runtime_error&) {}
    assert(v41.preferred(512, 80) == V::Generic);
    assert(find_prefill_model(3, 5120, 2304, 48, 8)->preferred(2048, 72) == V::Standard);
    assert(find_prefill_model(3, 5120, 2304, 48, 8)->preferred(3072, 72) == V::Generic);
    const auto& v42 = *find_prefill_model(8, 6144, 2048, 32, 8);
    constexpr int max_rows42 = UINT32_MAX / (8 * CombineLayout<CombineType::Int8, 6144>::kRowBytes);
    assert(v42.preferred(0, 64) == V::Generic);
    assert(v42.preferred(max_rows42 + 1, 64) == V::Generic);
    for (int cap : {128, 384, 768, 1024, 1536, 2048, 3072, 8192, 10240, 12288, 14336, max_rows42}) {
        assert(v42.preferred(cap, 64) == V::Standard);
    }
    assert(v41.supports(V::Overlap, 256, 64));
    assert(!v41.supports(V::Generic, 256, 64));
    constexpr int max_rows = UINT32_MAX / (6 * CombineLayout<CombineType::Int8, 5120>::kRowBytes);
    static_assert(fits_return_rows<V41EP8>(max_rows) && !fits_return_rows<V41EP8>(max_rows + 1));
    for (int cus : {64, 72}) {
        for (int cap : {64, 256, 320, 512, 576, 1024, 2048, 2112, 3072, 4096, 6144, 8192,
                        8256, 10240, 16384, 20480, 32768}) {
            const auto preferred = cap <= 2048 ? V::Standard : V::Overlap;
            for (int t : {0, 1, 256, 513, 1024, 2048, 4096, 8192, 10240, 20480, cap - 1, cap, cap + 1}) {
                for (auto fmt : {CombineType::Fp8, CombineType::Int8, CombineType::Bf16}) {
                    try {
                        auto p = resolve_prefill_plan(v41, t, cap, cus, {}, fmt);
                        assert(t <= cap && v41.preferred(cap, cus) == preferred &&
                               v41.supports(v41.default_variant({t, cap, cus, fmt}), cap, cus) && p.grid == 2 * cus);
                        assert(p.dispatch_shards > 0 && p.dispatch_shards <= kPrefillMaxShards);
                        assert(p.pull_ctas <= p.grid && (p.pull_ctas == 0) == (p.prepull_experts == 0));
                    } catch (const std::runtime_error&) {
                        assert(t > cap);
                    }
                }
            }
        }
    }
    LaunchConfig cfg{};
    cfg.num_dispatch_ctas = 240;
    cfg.extra = Wfp4a8PrefillExtraLaunch{0, 0};
    const auto plan = resolve_prefill_plan(v41, 256, 256, 64, cfg);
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

template <deep_gemm::mega::wfp4a8::CombineType C>
void append_prefill_specs(std::vector<deep_gemm::mega::KernelDescriptor>& specs) {
    using namespace deep_gemm::mega;
    using V = wfp4a8::PrefillVariant;
    specs.insert(specs.end(), {
        Wfp4a8PrefillTileSpec<V::Standard, C>::kDesc,
        Wfp4a8PrefillTileSpec<V::Overlap, C>::kDesc,
        Wfp4a8PrefillW4TileSpec<1, C>::kDesc,
        Wfp4a8PrefillW4TileSpec<2, C>::kDesc,
        Wfp4a8PrefillW4TileSpec<3, C>::kDesc,
        Wfp4a8PrefillW4TileSpec<4, C>::kDesc,
    });
}

int main() {
    check_prefill_phase_guard();
    check_prefill_topology();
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
    using wfp4a8::CombineType;
    using V = wfp4a8::PrefillVariant;
    append_prefill_specs<CombineType::Int8>(specs);
    append_prefill_specs<CombineType::Fp8>(specs);
    append_prefill_specs<CombineType::Bf16>(specs);
    for (auto v : {V::Standard, V::Overlap}) {
        for (const auto type : {CombineType::Int8, CombineType::Fp8, CombineType::Bf16}) {
            const auto d = parse_kernel_id(prefill + "_" + wfp4a8::variant_name(v) + "_" + wfp4a8::combine_name(type));
            assert(wfp4a8::descriptor_variant(d) == v);
            assert(wfp4a8::descriptor_combine(d) == type);
        }
    }
    for (const auto variant : {"matrix", "overlap"}) {
        for (const auto dtype : {"fp8", "int8"}) {
            const auto d = parse_kernel_id(prefill + "_cache_" + variant + "_" + dtype);
            assert(wfp4a8::descriptor_uses_cache(d));
            specs.push_back(d);
        }
    }
    for (const uint32_t extra : {wfp4a8::kCombineMask, 1u << 8, uint32_t{kTraitPackScatter}}) {
        auto d = parse_kernel_id(prefill + "_matrix_int8");
        d.traits |= extra;
        try {
            format_kernel_id(d);
            assert(false && "Invalid Prefill traits accepted");
        } catch (const std::invalid_argument&) {}
    }
    for (const auto* suffix : {"", "_generic_fp8", "_generic_int8", "_m80", "_b512_fp8", "_b4096_fp8",
                               "_cache_generic_fp8", "_cache_matrix_bf16", "_m80_fp8", "_matrix_fp16", "_matrix_fp8_int8", "_overlap_matrix_fp8", "_pf_matrix_fp8"}) {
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
