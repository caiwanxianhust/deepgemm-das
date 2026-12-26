// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef DG_MEGA_STANDALONE_TEST
#include <hip/hip_runtime.h>
#include <c10/util/Exception.h>
#else
using hipStream_t = void*;
#ifndef TORCH_CHECK
#define TORCH_CHECK(cond, ...)                                                \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::ostringstream _oss;                                          \
            auto _append = [&](auto&&... xs) { ((_oss << xs), ...); };        \
            _append(__VA_ARGS__);                                             \
            throw std::runtime_error(_oss.str());                             \
        }                                                                     \
    } while (0)
#endif
#endif

#include "mega_moe_args.h"
#include "mega_moe_contract.h"

namespace deep_gemm::mega {

using KernelHandle = int32_t;
constexpr KernelHandle kInvalidKernelHandle = -1;

struct KernelKeyMeta {
    // 1. Identity (auto-generated from KernelDescriptor, zero hand-typed strings)
    uint64_t         spec_hash = 0;
    std::string      kernel_id;  // e.g. "decode_phased.m16k128_n128x256_w4_s2_c3"
    KernelDescriptor desc{};

    // 2. Layer 0: Immutable initialization contract
    DType        act_dtype     = DType::FP8_E4M3;
    DType        weight_dtype  = DType::FP8_E4M3;
    WeightLayout weight_layout = WeightLayout::W6_INTERLEAVE8;
    ScaleMode    scale_mode    = ScaleMode::CHANNELWISE_FP32;
    BufferLayout buffer_layout = BufferLayout::UNIFIED_FULL;

    // 3. Layer 1: Problem dimensions & hardware/topology constraints (epr=0, nr=0 => generic)
    uint32_t topk              = 0;
    uint32_t hidden            = 0;
    uint32_t ih                = 0;
    uint32_t epr               = 0;
    uint32_t nr                = 0;
    uint32_t supported_cu_mask = 0;  // kCuMask64 | kCuMask72 | kCuMaskAny

    // 4. Runtime introspection (init/tune only, never hot path)
    std::vector<int32_t> supported_ndisp;

    // 5. Host Wrapper callbacks (hot path only invokes launch)
    void (*query_hw_attrs)(
        int num_cus, int num_tokens, int epr,
        const LaunchConfig& rt, HwKernelAttrs* out) = nullptr;
    std::vector<LaunchAxis> (*suggest_launch_axes)(
        int num_cus, int num_tokens, int epr) = nullptr;
    bool (*supports_runtime)(
        const MegaMoeTensorArgs& args, const LaunchConfig& rt, int num_cus) = nullptr;
    void (*launch)(
        const MegaMoeTensorArgs& args, const LaunchConfig& rt, int num_cus, hipStream_t stream) = nullptr;

    // Prefill buffers with the same input bucket can have different capacities.
    // Only kernels that need the actual capacity register these callbacks.
    void (*query_hw_attrs_with_capacity)(
        int num_cus, int num_tokens, int epr,
        const LaunchConfig& rt, HwKernelAttrs* out, int capacity) = nullptr;
    std::vector<LaunchAxis> (*suggest_launch_axes_with_capacity)(
        int num_cus, int num_tokens, int epr, int capacity) = nullptr;
};

// Zero-string factory: deterministically derives spec_hash & canonical kernel_id from Tile::kDesc.
template <typename Contract, typename Problem, typename Tile>
inline KernelKeyMeta make_kernel_meta(
    uint32_t supported_cu_mask,
    std::vector<int32_t> supported_ndisp = {}) {
    static_assert(std::is_base_of_v<TileSpecTag, Tile>,
                  "Tile must derive from BaseGemmTileSpec");
    KernelKeyMeta m{};
    m.spec_hash         = Tile::kSpecHash;
    m.desc              = Tile::kDesc;
    m.kernel_id         = format_kernel_id(Tile::kDesc);
    m.act_dtype         = Contract::kAct;
    m.weight_dtype      = Contract::kWeight;
    m.weight_layout     = Contract::kWLayout;
    m.scale_mode        = Contract::kScale;
    m.buffer_layout     = Contract::kBLayout;
    m.topk              = Problem::kTopK;
    m.hidden            = Problem::kHidden;
    m.ih                = Problem::kIH;
    m.epr               = Problem::kEPR;
    m.nr                = Problem::kNR;
    m.supported_cu_mask = supported_cu_mask;
    m.supported_ndisp   = std::move(supported_ndisp);
    return m;
}

class KernelRegistry {
public:
    static KernelRegistry& instance();

    KernelHandle register_kernel(KernelKeyMeta meta);

    // Query all valid candidates matching (contract + shape + current CU count).
    // Prefers exact (epr, nr) matches; falls back to generic (0, 0) instances.
    std::vector<std::pair<KernelHandle, const KernelKeyMeta*>> query_candidates(
        DType act, DType weight, WeightLayout wlayout, BufferLayout blayout,
        uint32_t topk, uint32_t hidden, uint32_t ih,
        uint32_t epr, uint32_t nr, int num_cus) const;

    // Zero-string O(1) resolution for C++ native fallbacks (exact (epr, nr) -> fallback (0, 0)).
    KernelHandle resolve_by_hash(
        uint64_t spec_hash, BufferLayout blayout,
        uint32_t topk, uint32_t hidden, uint32_t ih,
        uint32_t epr, uint32_t nr) const noexcept;

    // Canonical kernel_id resolution (parses to KernelDescriptor -> hashes -> resolve_by_hash).
    KernelHandle resolve(
        std::string_view kernel_id, BufferLayout blayout,
        uint32_t topk, uint32_t hidden, uint32_t ih,
        uint32_t epr, uint32_t nr) const;

    const KernelKeyMeta* get_meta(KernelHandle handle) const noexcept;
    size_t size() const noexcept { return kernels_.size(); }

    // Hot-path O(1) indexed launch: zero string copy, zero hash lookup.
    void launch(KernelHandle handle,
                const MegaMoeTensorArgs& args,
                const LaunchConfig& rt,
                int num_cus,
                hipStream_t stream) const;

private:
    struct NumericEntryKey {
        uint64_t     spec_hash;
        BufferLayout buffer_layout;
        uint32_t     topk;
        uint32_t     hidden;
        uint32_t     ih;
        uint32_t     epr;
        uint32_t     nr;

        bool operator==(const NumericEntryKey& o) const noexcept {
            return spec_hash == o.spec_hash &&
                   buffer_layout == o.buffer_layout &&
                   topk == o.topk &&
                   hidden == o.hidden &&
                   ih == o.ih &&
                   epr == o.epr &&
                   nr == o.nr;
        }
    };

    struct NumericEntryKeyHash {
        size_t operator()(const NumericEntryKey& k) const noexcept;
    };

    std::vector<KernelKeyMeta> kernels_;
    std::unordered_map<NumericEntryKey, KernelHandle, NumericEntryKeyHash> index_;
};

#if (defined(__HIPCC__) || defined(__CUDACC__)) && !defined(DG_MEGA_STANDALONE_TEST)
// Cached occupancy lookup keyed by (device, kernel_ptr, block_threads, smem_bytes)
// to avoid repeated HIP runtime occupancy queries on the hot launch path.
inline int cached_max_active_blocks_per_cu(
    const void* kernel_sym, int block_threads, size_t smem_bytes) {
    struct OccKey {
        int device;
        const void* sym;
        int threads;
        size_t smem;
        bool operator==(const OccKey& o) const noexcept {
            return device == o.device && sym == o.sym && threads == o.threads && smem == o.smem;
        }
    };
    struct OccKeyHash {
        size_t operator()(const OccKey& k) const noexcept {
            size_t h = static_cast<size_t>(k.device) * 0x9e3779b97f4a7c15ULL;
            h ^= reinterpret_cast<uintptr_t>(k.sym) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= static_cast<size_t>(k.threads) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= k.smem + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        }
    };
    int dev = 0;
    hipError_t err = hipGetDevice(&dev);
    TORCH_CHECK(err == hipSuccess, "hipGetDevice failed: ", hipGetErrorString(err));
    const OccKey key{dev, kernel_sym, block_threads, smem_bytes};
    static std::mutex cache_mu;
    static std::unordered_map<OccKey, int, OccKeyHash> cache;
    {
        std::lock_guard<std::mutex> lock(cache_mu);
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;
    }
    int occ = 0;
    err = hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel_sym, block_threads, smem_bytes);
    TORCH_CHECK(err == hipSuccess, "Occupancy query failed: ", hipGetErrorString(err));
    {
        std::lock_guard<std::mutex> lock(cache_mu);
        cache.emplace(key, occ);
    }
    return occ;
}

// Persistent grid_sync kernel residency check + launch helper.
template <typename KernelPtr, typename... Args>
inline void launch_with_residency_check(
    KernelPtr kernel_fn,
    int grid_blocks,
    int block_threads,
    size_t smem_bytes,
    int num_cus,
    hipStream_t stream,
    Args&&... kernel_args) {
    TORCH_CHECK(num_cus > 0 && grid_blocks > 0,
                "Invalid launch geometry: grid_blocks=", grid_blocks, ", num_cus=", num_cus);
    const int needed_per_cu = (grid_blocks + num_cus - 1) / num_cus;
    const int occ = cached_max_active_blocks_per_cu(
        reinterpret_cast<const void*>(kernel_fn), block_threads, smem_bytes);
    TORCH_CHECK(occ >= needed_per_cu,
                "Persistent grid_sync requires ", needed_per_cu,
                " resident CTAs/CU (grid=", grid_blocks, ", cus=", num_cus, "), got occ=", occ);

    kernel_fn<<<dim3(grid_blocks), dim3(block_threads), smem_bytes, stream>>>(
        std::forward<Args>(kernel_args)...);
    hipError_t err = hipGetLastError();
    TORCH_CHECK(err == hipSuccess, "MegaMoE kernel launch failed: ", hipGetErrorString(err));
}
#endif

}  // namespace deep_gemm::mega
