// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

#ifndef DG_MEGA_STANDALONE_TEST
#include <hip/hip_bfloat16.h>
#else
struct hip_bfloat16 { uint16_t data; };
#endif

namespace deep_gemm::mega {

namespace wfp4a8 {
// Only the Prefill entry can supply a valid input. Decode and other
// callers leave it Unset, even when their LaunchConfig is empty.
enum class PrefillInputKind : uint8_t { Unset, ManualLinear, Linear, K8 };
struct PrefillLaunch;
}  // namespace wfp4a8

// Unified Host Wrapper tensor & problem-size payload (POD, zero-copy).
struct MegaMoeTensorArgs {
    hip_bfloat16* y                       = nullptr;
    const void*   l1_weights              = nullptr;  // Cast to char* or uint8_t* inside Wrapper
    const void*   l2_weights              = nullptr;
    const float*  l1_weights_scale        = nullptr;  // W4A8 passes cached sf / 16 pointer
    const float*  l2_weights_scale        = nullptr;

    uint8_t*      sym_buffer              = nullptr;
    uint8_t*      local_buffer            = nullptr;
    int**         signal_buffers          = nullptr;

    int32_t       rank_idx                = 0;
    int32_t       num_experts_per_rank    = 0;
    int32_t       num_ranks               = 0;
    int32_t       num_tokens              = 0;
    int32_t       num_max_tokens_per_rank = 0;
    int32_t       num_topk                = 0;
    int32_t       hidden                  = 0;
    int32_t       intermediate_hidden     = 0;
    int64_t       tokens_all_ranks        = -1;       // -1 = unknown global sum

    float         activation_clamp        = 0.0f;
    bool          fast_math               = false;

    uint64_t*     prof_ptr                = nullptr;  // Unified / Decode phase profiling ptr
    void*         aux_diag_ptr            = nullptr;  // W4A8 BlockTimer / extra diagnostics

    // Host-only state borrowed for the duration of registry.launch().
    wfp4a8::PrefillInputKind prefill_input = wfp4a8::PrefillInputKind::Unset;
    wfp4a8::PrefillLaunch* prefill         = nullptr;

    // Optional fused Preprocess + Push inputs (WFP4A8 decode: when x_bf16 != nullptr,
    // quantize BF16 -> FP8 in registers and push directly without separate preprocess).
    const uint16_t* x_bf16                = nullptr;
    const void*     topk_idx              = nullptr;
    const void*     topk_weights          = nullptr;
    bool            topk_idx_i64          = true;
    bool            topk_weights_bf16     = false;
};

// Route-specific runtime knobs (inline std::variant, zero heap allocation).
struct NoExtraLaunch {};

struct W4a8ExtraLaunch {
    int32_t prepull_experts    = -1;  // -1 = default heuristic; >=0 explicit W4A8 BM64 pre_e
    int32_t pull_ctas          = -1;  // -1 = default heuristic; >=0 explicit W4A8 BM64 pre_p
    int8_t  use_cached_control = -1;  // -1 = default heuristic; 0/1 explicit cached control
};

struct Wfp4a8DecodeExtraLaunch {
    int32_t overlap_threshold  = 0;   // 0 = default (512 total_source_tokens)
    int32_t pull_blocks        = 0;   // 0 = default (48 pull CTAs)
    int32_t split_k_threshold  = 0;   // 0 = auto post-Push L1 Split-K=2 gate, <0 = disabled, >0 = explicit total_l1 max
    int32_t fused_preprocess   = -1;  // -1 = caller default, 0 = force sep, 1 = force fused (when x_bf16 != nullptr)
    int32_t enable_ragg        = -1;  // -1 = auto (T>=32 on ragg-capable tiles), 0 = off, 1 = force on (T>=16)
};

struct Wfp4a8PrefillExtraLaunch {
    int32_t prepull_experts = -1;  // -1/-1 uses the heuristic, 0/0 disables overlap
    int32_t pull_ctas       = -1;
};

using ExtraLaunchConfig = std::variant<NoExtraLaunch, W4a8ExtraLaunch,
                                       Wfp4a8DecodeExtraLaunch, Wfp4a8PrefillExtraLaunch>;

// Stage 2 tunable runtime schedule parameters (0 = use route's built-in default heuristic).
struct LaunchConfig {
    int32_t           ctas_per_cu       = 0;
    int32_t           grid_size         = 0;
    int32_t           num_dispatch_ctas = 0;
    ExtraLaunchConfig extra             = NoExtraLaunch{};
};

// Static hardware attributes + actual resolved Stage 1 defaults for a (num_cus, LaunchConfig).
struct HwKernelAttrs {
    int    num_regs       = 0;
    size_t spill_bytes    = 0;
    size_t smem_bytes     = 0;
    int    max_occ_per_cu = 0;
    int    resolved_grid  = 0;  // Actual grid_size used when LaunchConfig is default
    int    resolved_ndisp = 0;  // Actual num_dispatch_ctas used when LaunchConfig is default
    int    resolved_prepull_experts = -1;
    int    resolved_pull_ctas       = -1;
};

// Ordered coordinate-descent axis for Stage 2 runtime tuning.
struct LaunchAxis {
    std::string               axis_name;
    std::vector<LaunchConfig> candidates;
};

}  // namespace deep_gemm::mega
