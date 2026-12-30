// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "core/mega_moe_contract.h"
#include "gemm_device_wfp4a8_w8.cuh"
#include "scheduler_wfp4a8.cuh"

#ifndef DG_W4A8_WATCHDOG
#define DG_W4A8_WATCHDOG 1
#endif

namespace deep_gemm::mega::wfp4a8 {

// Runtime dimensions passed by value to the generic device kernel.
struct Wfp4a8PrefillShape {
    uint32_t topk, hidden, ih;
};

// Compile-time properties of an instantiated kernel. The fast path bundles
// the one-expert-per-lane lookup, paired loads and the M144 ticket protocol.
// Tuning D/E/P never changes these properties.
template <typename Problem, typename Tile, bool Cache>
struct KernelTraits {
    static constexpr bool kDynamic = Problem::kTopK == 0;
    static constexpr bool kPairM = Tile::kTotalWarps == 8;
    static constexpr bool kUseM80 = kPairM && Tile::kVariant == PrefillVariant::LinearM80;
    static constexpr bool kMatrix = kPairM && uses_matrix(Tile::kVariant);
    static constexpr uint32_t kPairedMBlocks = !kPairM ? 0 : (kUseM80 ? 1 : 2);
    static constexpr bool kFoldRows = kMatrix && !DG_W4A8_WATCHDOG &&
        w8::kMatrixLayout<Tile::kVariant, false> && w8::kMatrixLayout<Tile::kVariant, true>;

    static constexpr bool kV41Shape = (Problem::kTopK == 6 || Problem::kTopK == 3) &&
        Problem::kHidden == 5120 && Problem::kIH == 2304;
    static constexpr bool kV42Shape = Problem::kTopK == 8 && Problem::kHidden == 6144 && Problem::kIH == 2048;
    static constexpr bool kQuantized = Tile::kCombineType != CombineType::Bf16;
    // The fast M144 GEMM implements the expanded BF8 loads for both M128
    // and M144. Its weight reader is independent of the return-row encoding.
    static constexpr bool kFastM144Tile = kMatrix && kQuantized && kV41Shape &&
        Problem::kTopK == 6 && Problem::kEPR <= kWarpSize;
    static constexpr bool kFastM144 = kFoldRows && kFastM144Tile;
    static constexpr bool kStoreReturnRow = kFastM144 && Problem::kEPR == 48 && Problem::kNR == 8;
#if defined(__FAST_MATH__) && !DG_W4A8_WATCHDOG
    static constexpr bool kHasCacheReader = kFastM144Tile && Tile::kFastFp4Activation;
#else
    static constexpr bool kHasCacheReader = false;
#endif
    static constexpr bool kUseCache = Cache && kHasCacheReader && kFoldRows;
    // Generic quantization uses the full BF16 slot as staging storage.
    using Layout = CombineLayout<kDynamic ? CombineType::Bf16 : Tile::kCombineType, Problem::kHidden>;
    static_assert(!kStoreReturnRow || Layout::kRowBytes % 8 == 0);
    static_assert(Tile::kBM == 64 && Tile::kBK == 64 && Tile::kL1BN == 512 &&
                  Tile::kL2BN == 512 && Tile::kPipeStage == 2);
    static_assert(Tile::kTotalWarps == 4 || kPairM, "BM64 requires four or eight waves");
    static_assert(!kPairM || (DG_W4A8_SCHED_OPT && (kV41Shape || kV42Shape) && Tile::kL1NGroup == 1),
                  "Eight-wave pairing requires a supported Packed8 NG1 shape");
    static_assert(kDynamic || !kQuantized || ((kMatrix || kUseM80) && (kV41Shape || kV42Shape)));
    static_assert(!kFoldRows || (kPairedMBlocks == 2 && kW8MergedTailRows == 16 && Problem::kIH / 256 == 9));
    static_assert(Tile::kL1NGroup >= 1 && Tile::kL1NGroup <= 4);
};

// The assembly addresses the A banks, L2 scales and row descriptors
// relative to a single aligned LDS object. M144 still stages five M32 loads.
template <typename Problem, typename Tile, typename Traits>
struct GemmLdsLayout {
    static constexpr uint32_t kGroupK = (Tile::kL1BN / 2) * Tile::kL1NGroup;
    static constexpr uint32_t kMathRows = Traits::kFoldRows ? 160u :
        (Traits::kPairM ? Traits::kPairedMBlocks * Tile::kBM + kW8MergedTailRows : Tile::kBM);
    static constexpr uint32_t kAStageRows = (Traits::kUseM80 || Traits::kMatrix) ? kMathRows :
        (Traits::kPairM ? 2 * Tile::kBM : Tile::kBM);
    static constexpr uint32_t kScaleOffset = kAStageRows * Tile::kBK * (Traits::kUseM80 ? 4 : 2);
    static constexpr uint32_t kScaleStride = (Traits::kDynamic ? kPrefillMaxIH : Problem::kIH) / kGroupK + 1;
    static constexpr uint32_t kScaleBytes = Traits::kPairM
        ? ((kMathRows * (Problem::kIH / kGroupK) * sizeof(float) + 255u) / 256u) * 256u
        : Tile::kBM * kScaleStride * sizeof(float);
    static constexpr uint32_t kDescOffset = kScaleOffset + kScaleBytes;
    static constexpr uint32_t kBytes = kDescOffset + kMathRows * sizeof(uint64_t);

    static_assert(Problem::kIH % kGroupK == 0, "L2 K must split into equal quant groups");
    static_assert(!Traits::kPairM || kMathRows * Tile::kTotalWarps * sizeof(float) <= kScaleOffset,
                  "L1 row maxima overlay the released A banks");
    static_assert(Tile::kCombineType != CombineType::Int8 || 10 * kMathRows * sizeof(float) <= kScaleOffset);
    static_assert((Traits::kPairM || kScaleBytes <= 3328) && kScaleBytes % 256 == 0);
    static_assert(kDescOffset % 8 == 0);
    static_assert(!Traits::kFoldRows || (kScaleOffset == 20480 && kDescOffset == 26368 && kBytes == 27648));
    // M144 assembly places the mask after the live 144 x 9 FP32 scale table.
    static constexpr uint32_t kMaskOffset = 25728;
    static_assert(!Traits::kFastM144 || (kScaleOffset + 144u * 9u * sizeof(float) <= kMaskOffset &&
                  kMaskOffset + sizeof(uint32_t) <= kDescOffset));
};

}  // namespace deep_gemm::mega::wfp4a8
