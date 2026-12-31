#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Config-driven AOT whitelist generator for MegaMoE Tune (kSpecHash pruning).

Scans deepgemm/mega/configs/**/*.json (both primary and fallbacks entries),
computes the exact 64-bit FNV-1a spec_hash matching C++ hash_kernel_descriptor(),
merges built-in safe fallback hashes, and writes build/generated_mega_aot_whitelist.h.

Usage:
    python3 csrc/megamoe/codegen_aot_whitelist.py \
        --config-root deepgemm/mega/configs \
        --output build/generated_mega_aot_whitelist.h
"""

import argparse
import json
from pathlib import Path
import re
import warnings
from typing import Dict, List, Optional, Set, Tuple

EXEC_SCHEDULE_MAP = {
    "decode_phased": 0,
    "split_ll": 1,
    "split_ht": 2,
    "w4a8_smem": 3,
    "w4a8_local": 4,
    "wfp4a8_decode": 5,
    "w4a8_decode_phased": 6,
    "w4a8_decode_pdl": 7,
    "wfp4a8_prefill": 8,
}

L1_TAIL_MAP = {
    "standard": 0,
    "tail12": 1,
    "mix4": 2,
}

TRAIT_NONE = 0
TRAIT_PACK_SCATTER = 1 << 0
TRAIT_FUSE_COMPLETION = 1 << 1
TRAIT_PACK_FUSED = TRAIT_PACK_SCATTER | TRAIT_FUSE_COMPLETION

# Mirror wfp4a8::prefill_traits in core/mega_moe_contract.h.
WFP4A8_PREFILL_VARIANTS = {"generic": 0, "matrix": 2, "overlap": 3}
WFP4A8_WEIGHT_CACHE = 1 << 5
WFP4A8_COMBINE_SHIFT = 6
WFP4A8_COMBINE_TYPES = {"int8": 0, "fp8": 1, "bf16": 2}

WFP4A8_PREFILL_TRAITS = {
    f"{name}_{dtype}": (variant << 3) | (combine << WFP4A8_COMBINE_SHIFT)
    for name, variant in WFP4A8_PREFILL_VARIANTS.items()
    for dtype, combine in WFP4A8_COMBINE_TYPES.items()
}

WFP4A8_PREFILL_TRAITS.update({
    f"cache_{suffix}": traits | WFP4A8_WEIGHT_CACHE
    for suffix, traits in WFP4A8_PREFILL_TRAITS.items()
    if not suffix.startswith("generic_") and not suffix.endswith("_bf16")
})

WFP4A8_PREFILL_DEFAULT_ID = "wfp4a8_prefill.m64k64_n512x512_w8_s2_c2_g256"

# Built-in C++ default fallback kernel_ids that must never be pruned away in release_pruned.
BUILTIN_SAFE_FALLBACK_IDS = (
    "wfp4a8_decode.m16k128_n512x256_w8_s2_c2",
    "wfp4a8_decode.m32k128_n512x256_w8_s2_c2",
    "wfp4a8_decode.m48k128_n512x256_w8_s2_c2",
    # Four-wave generic kernels support all three return formats.
    *(f"wfp4a8_prefill.m64k64_n512x512_w4_s2_c3_g{256 * ngroup}_generic_{dtype}"
      for ngroup in (1, 2, 3, 4) for dtype in WFP4A8_COMBINE_TYPES),

    # Exact topology specializations use the eight-wave variants.
    *(f"{WFP4A8_PREFILL_DEFAULT_ID}_{suffix}" for suffix in WFP4A8_PREFILL_TRAITS
      if not suffix.startswith("generic_")),
)

_KERNEL_ID_RE = re.compile(
    r"^(?P<sched>[a-z0-9_]+)\."
    r"m(?P<bm>\d+)k(?P<bk>\d+)_"
    r"n(?P<l1bn>\d+)x(?P<l2bn>\d+)_"
    r"w(?P<tw>\d+)(?:m(?P<l1mw>\d+)x(?P<l2mw>\d+))?_"
    r"s(?P<l1s>\d+)(?:x(?P<l2s>\d+))?_"
    r"c(?P<occ>\d+)"
    r"(?:_pin(?P<pin>\d+))?"
    r"(?:_g(?P<qg>\d+))?"
    r"(?:_(?P<tail>tail12|mix4))?"
    rf"(?:_(?P<trait>pf|ps|fc|t0x[0-9a-fA-F]+|{'|'.join(WFP4A8_PREFILL_TRAITS)}))?$"
)


def parse_kernel_id(kernel_id: str) -> Dict[str, int]:
    """Parse canonical kernel_id into exact KernelDescriptor integer fields."""
    m = _KERNEL_ID_RE.match(kernel_id.strip())
    if not m:
        raise ValueError("Invalid canonical MegaMoE kernel_id: {!r}".format(kernel_id))
    sched_str = m.group("sched")
    if sched_str not in EXEC_SCHEDULE_MAP:
        raise ValueError("Unknown ExecSchedule in kernel_id: {!r}".format(kernel_id))

    # Mirror the C++ descriptor widths before canonicalizing pin_warps.
    for field in ("bm", "bk", "l1bn", "l2bn", "qg", "tw", "l1mw", "l2mw", "l1s", "l2s", "occ", "pin"):
        value = m.group(field)
        limit = 65535 if field in ("bm", "bk", "l1bn", "l2bn", "qg") else 255
        if value is not None and int(value) > limit:
            raise ValueError(f"{field} out of range in kernel_id: {kernel_id}")

    tw = int(m.group("tw"))
    l1mw = int(m.group("l1mw")) if m.group("l1mw") else tw
    l2mw = int(m.group("l2mw")) if m.group("l2mw") else tw
    l1s = int(m.group("l1s"))
    l2s = int(m.group("l2s")) if m.group("l2s") else l1s
    pin = int(m.group("pin")) if m.group("pin") else 0
    if pin == tw:
        pin = 0
    qg = int(m.group("qg")) if m.group("qg") else 0
    tail_str = m.group("tail") or "standard"
    trait_str = m.group("trait")
    if sched_str == "wfp4a8_prefill":
        if trait_str not in WFP4A8_PREFILL_TRAITS or (
                tw != 4 and trait_str in ("generic_fp8", "generic_int8")):
            raise ValueError(f"Invalid WFP4A8 Prefill suffix in {kernel_id!r}")
        traits = WFP4A8_PREFILL_TRAITS[trait_str]
    elif trait_str is None:
        traits = TRAIT_NONE
    elif trait_str == "pf":
        traits = TRAIT_PACK_FUSED
    elif trait_str == "ps":
        traits = TRAIT_PACK_SCATTER
    elif trait_str == "fc":
        traits = TRAIT_FUSE_COMPLETION
    elif trait_str.startswith("t0x"):
        traits = int(trait_str[3:], 16)
    else:
        raise ValueError("Unknown trait token {!r} in {!r}".format(trait_str, kernel_id))

    return {
        "schedule": EXEC_SCHEDULE_MAP[sched_str],
        "bm": int(m.group("bm")),
        "bk": int(m.group("bk")),
        "l1_bn": int(m.group("l1bn")),
        "l2_bn": int(m.group("l2bn")),
        "total_warps": tw,
        "l1_math_warps": l1mw,
        "l2_math_warps": l2mw,
        "l1_stages": l1s,
        "l2_stages": l2s,
        "ctas_per_cu": int(m.group("occ")),
        "pin_warps": pin,
        "quant_group": qg,
        "l1_tail_mode": L1_TAIL_MAP[tail_str],
        "traits": traits,
    }


def hash_kernel_descriptor(desc: Dict[str, int]) -> int:
    """Exact bit-for-bit match with C++ deep_gemm::mega::hash_kernel_descriptor."""
    mask64 = (1 << 64) - 1
    h = 14695981039346656037
    prime = 1099511628211
    fields = (
        desc["schedule"],
        desc["bm"],
        desc["bk"],
        desc["l1_bn"],
        desc["l2_bn"],
        desc["total_warps"],
        desc["l1_math_warps"],
        desc["l2_math_warps"],
        desc["l1_stages"],
        desc["l2_stages"],
        desc["ctas_per_cu"],
        0 if desc["pin_warps"] == desc["total_warps"] else desc["pin_warps"],
        desc["quant_group"],
        desc["l1_tail_mode"],
        desc["traits"],
    )
    for v in fields:
        h = ((h ^ (int(v) & mask64)) * prime) & mask64
    return h


def hash_kernel_id(kernel_id: str) -> int:
    return hash_kernel_descriptor(parse_kernel_id(kernel_id))


def collect_whitelist_entries(
    config_root: Path,
    extra_fallback_ids: Tuple[str, ...] = BUILTIN_SAFE_FALLBACK_IDS,
    *,
    strict: bool = False,
) -> List[Tuple[int, int, int, int, int, int, str]]:
    """Return sorted unique (spec_hash, topk, hidden, ih, num_cus, ndisp, kernel_id) tuples."""
    config_root = Path(config_root)
    entries: Dict[Tuple[int, int, int, int, int, int], str] = {}

    for kid in extra_fallback_ids:
        h = hash_kernel_id(kid)
        entries[(h, 0, 0, 0, 0, 0)] = kid

    if not config_root.is_dir():
        message = f"MegaMoE config directory not found: {config_root}"
        if strict:
            raise FileNotFoundError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    else:
        tables = 0
        for path in sorted(config_root.rglob("*.json")):
            if path.name.startswith("init_policy"):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict) or not isinstance(data.get("buckets"), dict):
                    raise ValueError("expected a JSON object with a buckets mapping")
            except (OSError, ValueError) as exc:
                message = f"Invalid MegaMoE config {path}: {exc}"
                if strict:
                    raise ValueError(message) from exc
                warnings.warn(message, RuntimeWarning, stacklevel=2)
                continue
            tables += 1
            meta = data.get("meta", {}) if isinstance(data.get("meta"), dict) else {}
            shape = meta.get("shape", {}) if isinstance(meta.get("shape"), dict) else {}
            topk = int(shape.get("num_topk", 0) or 0)
            hidden = int(shape.get("hidden", 0) or 0)
            ih = int(shape.get("intermediate_hidden", 0) or 0)
            num_cus = int(meta.get("num_cus", 0) or 0)

            for item in data["buckets"].values():
                if not isinstance(item, dict):
                    continue
                chain = [item]
                fbs = item.get("fallbacks")
                if isinstance(fbs, list):
                    chain.extend(fb for fb in fbs if isinstance(fb, dict))
                for cand in chain:
                    if cand.get("mode") == "cpp_fallback":
                        continue
                    kid = str(cand.get("kernel_id", "")).strip()
                    if not kid:
                        continue
                    launch = cand.get("launch", {}) if isinstance(cand.get("launch"), dict) else {}
                    ndisp = int(launch.get("num_dispatch_ctas", 0) or 0)
                    sh = hash_kernel_id(kid)
                    # Wildcard num_cus for CU-agnostic tables/fallbacks so release_pruned
                    # works across CU64/CU72 unless explicitly restricted.
                    entries[(sh, topk, hidden, ih, 0, ndisp)] = kid
                    if num_cus > 0:
                        entries[(sh, topk, hidden, ih, num_cus, ndisp)] = kid

        if strict and tables == 0:
            warnings.warn(f"No MegaMoE tuning tables in {config_root}, using fallbacks only", RuntimeWarning)

    result = [
        (sh, tk, h, ih, cu, nd, kid)
        for (sh, tk, h, ih, cu, nd), kid in sorted(entries.items())
    ]
    return result


def generate_aot_whitelist(
    config_root: Path,
    output_header: Path,
    extra_fallback_ids: Tuple[str, ...] = BUILTIN_SAFE_FALLBACK_IDS,
    *,
    strict: bool = False,
) -> int:
    config_root = Path(config_root)
    output_header = Path(output_header)
    entries = collect_whitelist_entries(config_root, extra_fallback_ids=extra_fallback_ids, strict=strict)
    lines = [
        "// AUTO-GENERATED by csrc/megamoe/codegen_aot_whitelist.py — DO NOT EDIT.",
        "#pragma once",
        "#include <array>",
        "#include <cstdint>",
        "",
        "namespace deep_gemm::mega {",
        "",
        "struct AotWhitelistEntry {",
        "    uint64_t spec_hash;",
        "    uint32_t topk;     // 0 = wildcard",
        "    uint32_t hidden;   // 0 = wildcard",
        "    uint32_t ih;       // 0 = wildcard",
        "    int32_t  num_cus;  // 0 = wildcard",
        "    int32_t  ndisp;    // 0 = wildcard",
        "};",
        "",
        f"inline constexpr std::array<AotWhitelistEntry, {len(entries)}> kAotWhitelist = {{{{",
    ]
    for sh, tk, h, ih, cu, nd, kid in entries:
        lines.append(
            "    {{0x{:016x}ULL, {}u, {}u, {}u, {}, {}}},  // {}".format(
                sh, tk, h, ih, cu, nd, kid
            )
        )
    lines.extend([
        "}};",
        "",
        "constexpr bool aot_kernel_enabled(",
        "    uint64_t spec_hash,",
        "    uint32_t topk,",
        "    uint32_t hidden,",
        "    uint32_t ih,",
        "    int num_cus = 0,",
        "    int ndisp = 0) noexcept {",
        "    for (const auto& e : kAotWhitelist) {",
        "        if (e.spec_hash != spec_hash) continue;",
        "        if (e.topk != 0u && topk != 0u && e.topk != topk) continue;",
        "        if (e.hidden != 0u && hidden != 0u && e.hidden != hidden) continue;",
        "        if (e.ih != 0u && ih != 0u && e.ih != ih) continue;",
        "        if (e.num_cus != 0 && num_cus != 0 && e.num_cus != num_cus) continue;",
        "        if (e.ndisp != 0 && ndisp != 0 && e.ndisp != ndisp) continue;",
        "        return true;",
        "    }",
        "    return false;",
        "}",
        "",
        "}  // namespace deep_gemm::mega",
        "",
    ])
    output_header.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(lines)
    # Only rewrite if changed to avoid unnecessary Ninja recompilation.
    if not output_header.is_file() or output_header.read_text(encoding="utf-8") != content:
        output_header.write_text(content, encoding="utf-8")
    return len(entries)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate MegaMoE AOT kSpecHash whitelist header")
    p.add_argument(
        "--config-root",
        default=str(Path(__file__).resolve().parents[2] / "deepgemm" / "mega" / "configs"),
    )
    p.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parents[2] / "build" / "generated_mega_aot_whitelist.h"),
    )
    args = p.parse_args()
    n = generate_aot_whitelist(Path(args.config_root), Path(args.output))
    print("[codegen_aot_whitelist] wrote {} entries -> {}".format(n, args.output))


if __name__ == "__main__":
    main()
