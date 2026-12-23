// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Shared host-side parameter & BF8 Packed8 weight validation helpers for WFP4A8 MegaMoE
// (usable by both Decode and Prefill launchers).

#include <cstdint>
#include <torch/extension.h>

namespace deep_gemm::mega::wfp4a8_common {

struct ParsedBf8Weight {
    int64_t experts = 0;
    int64_t n = 0;
    int64_t k = 0;
};

inline ParsedBf8Weight parse_bf8_packed8_weight(const torch::Tensor& w, const char* tag) {
    TORCH_CHECK(w.scalar_type() == torch::kInt8 || w.scalar_type() == torch::kUInt8,
                "WFP4A8 MegaMoE: ", tag, " weights must be int8 or uint8, got ", w.scalar_type());
    TORCH_CHECK(w.is_contiguous(), "WFP4A8 MegaMoE: ", tag, " weights must be contiguous");
    const auto dim = w.dim();
    TORCH_CHECK((dim == 5 || dim == 8) && w.size(-1) == 1 && w.size(-2) == 1,
                "WFP4A8 MegaMoE: ", tag,
                " weights must be BF8 Packed8 ([E, N, K/2, 1, 1] or [E, K/64, N/32, 4, 32, 8, 1, 1])");
    ParsedBf8Weight out{};
    out.experts = w.size(0);
    if (dim == 5) {
        out.n = w.size(1);
        out.k = w.size(2) * 2;
    } else {
        TORCH_CHECK(w.size(3) == 4 && w.size(4) == 32 && w.size(5) == 8,
                    "WFP4A8 MegaMoE: invalid 8D BF8 Packed8 dims for ", tag);
        out.k = w.size(1) * 64;
        out.n = w.size(2) * 32;
    }
    return out;
}

inline void validate_buffer_bytes(
    const torch::Tensor& sym_buffer,
    const torch::Tensor& local_buffer,
    uint64_t required_ipc_bytes,
    uint64_t required_local_bytes) {
    const uint64_t got_ipc = static_cast<uint64_t>(sym_buffer.numel()) * sym_buffer.element_size();
    const uint64_t got_local = static_cast<uint64_t>(local_buffer.numel()) * local_buffer.element_size();
    TORCH_CHECK(got_ipc >= required_ipc_bytes,
                "WFP4A8 MegaMoE: sym_buffer too small (", got_ipc, " < ", required_ipc_bytes, " bytes)");
    TORCH_CHECK(got_local >= required_local_bytes,
                "WFP4A8 MegaMoE: local_buffer too small (", got_local, " < ", required_local_bytes, " bytes)");
}

inline void validate_preprocess_tensors(
    const torch::Tensor& x_bf16,
    const torch::Tensor& topk_idx,
    const torch::Tensor& topk_weights,
    const torch::Tensor& out_fp8,
    const torch::Tensor& out_scale,
    const torch::Tensor& out_topk_idx,
    const torch::Tensor& out_topk_weights,
    int64_t rows,
    bool require_hidden_mult8 = false) {
    TORCH_CHECK(x_bf16.dim() == 2, "mega_moe_preprocess: x_bf16 must be 2D");
    TORCH_CHECK(x_bf16.scalar_type() == torch::kBFloat16,
                "mega_moe_preprocess: x_bf16 must be BF16");
    TORCH_CHECK(topk_idx.dim() == 2 && topk_weights.dim() == 2 &&
                out_fp8.dim() == 2 && out_scale.dim() == 1 &&
                out_topk_idx.dim() == 2 && out_topk_weights.dim() == 2,
                "mega_moe_preprocess: invalid tensor rank for inputs/outputs");
    TORCH_CHECK(rows >= 0 &&
                rows <= x_bf16.size(0) &&
                rows <= topk_idx.size(0) &&
                rows <= topk_weights.size(0) &&
                rows <= out_fp8.size(0) &&
                rows <= out_scale.size(0) &&
                rows <= out_topk_idx.size(0) &&
                rows <= out_topk_weights.size(0),
                "mega_moe_preprocess: rows (", rows, ") exceed input or buffer capacity");
    TORCH_CHECK(x_bf16.size(1) == out_fp8.size(1) &&
                topk_idx.size(1) == topk_weights.size(1) &&
                topk_idx.size(1) == out_topk_idx.size(1) &&
                topk_idx.size(1) == out_topk_weights.size(1),
                "mega_moe_preprocess: hidden or topk does not match buffer layout");
    const int64_t hidden = x_bf16.size(1);
    const int64_t topk = topk_idx.size(1);
    if (require_hidden_mult8) {
        TORCH_CHECK(hidden % 8 == 0,
                    "mega_moe_preprocess: hidden must be a multiple of 8, got ", hidden);
    }
    TORCH_CHECK(topk >= 0 && topk <= 256,
                "mega_moe_preprocess: topk must be in [0, 256], got ", topk);
}

}  // namespace deep_gemm::mega::wfp4a8_common
