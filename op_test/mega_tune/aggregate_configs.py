#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Aggregate raw MegaMoE tune CSV into Exact / Shape / Default JSON configs.

Implements:
  - Dynamic per-bucket baseline against __cpp_heuristic__ (zero hardcoded baseline_gemm_id)
  - Skew guard: reject candidates with med_skew_ms > 1.03 * heuristic_skew_ms
  - 1.5% hysteresis smoothing across sorted expected_tokens_per_expert buckets
  - Automatic bucket-level fallbacks list (runner-up / safe generic backup)
  - Multi-level config emission:
      * E{e}_EP{ep}_TK{tk}_H{h}_IH{ih}_CU{cu}.json  (exact topology)
      * TK{tk}_H{h}_IH{ih}_CU{cu}.json              (shape-level mode across EP)
      * DEFAULT_CU{cu}.json                         (layout-wide fallback mode)
  - WFP4A8 prefill: exact topology, capacity and return format, indexed by measured local T
  - Markdown summary report with per-bucket speedup vs __cpp_heuristic__
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Tuple
import warnings

CPP_HEURISTIC_ID = "__cpp_heuristic__"


def _write_text_atomic(path: Path, content: str) -> None:
    """Write text atomically via a same-directory temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp_path), str(path))
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _git_sha(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-c", f"safe.directory={repo_root}", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


_KERNEL_GEOM_RE = re.compile(
    r"^[a-z0-9_]+\.m(?P<bm>\d+)k(?P<bk>\d+)_n(?P<l1bn>\d+)x(?P<l2bn>\d+)_"
    r"w\d+(?:m\d+x\d+)?_s\d+(?:x\d+)?_c\d+(?:_pin\d+)?(?:_g(?P<qg>\d+))?"
)


def _parse_kernel_geom(kernel_id: str) -> Dict[str, int]:
    m = _KERNEL_GEOM_RE.match(kernel_id or "")
    if not m:
        return {"bm": 0, "bk": 0, "l1_bn": 0, "l2_bn": 0, "quant_group": 0}
    return {
        "bm": int(m.group("bm")),
        "bk": int(m.group("bk")),
        "l1_bn": int(m.group("l1bn")),
        "l2_bn": int(m.group("l2bn")),
        "quant_group": int(m.group("qg")) if m.group("qg") else 0,
    }


def _is_generic_aligned(kernel_id: str) -> bool:
    g = _parse_kernel_geom(kernel_id)
    return g["l1_bn"] <= 512 and g["l2_bn"] <= 512 and g["quant_group"] in (0, 256)


def _select_constraint_aware_fallbacks(
    chosen_kid: str,
    ranked_rows: List[Dict[str, Any]],
    base_score: Optional[float],
    max_regression: float,
    max_fallbacks: int = 2,
) -> List[Dict[str, Any]]:
    """Build up to ``max_fallbacks`` distinct-kernel_id fallbacks that pass the
    zero-regression gate, prioritizing generic-aligned and smaller-BM backups
    whenever the primary choice has special divisibility or large-BM constraints."""
    gated: List[Dict[str, Any]] = []
    seen_kids = {chosen_kid}
    for cand in ranked_rows:
        kid = cand["kernel_id"]
        if kid in seen_kids:
            continue
        cand_score = float(cand["score_ms"])
        if base_score is not None and cand_score > (1.0 + max_regression) * base_score:
            continue
        seen_kids.add(kid)
        gated.append(cand)

    if not gated:
        return []

    chosen_geom = _parse_kernel_geom(chosen_kid)
    need_generic = not _is_generic_aligned(chosen_kid)
    need_small_bm = chosen_geom["bm"] >= 64

    selected: List[Dict[str, Any]] = []
    used: set = set()

    def _add(cand: Dict[str, Any]) -> None:
        kid = cand["kernel_id"]
        if kid in used or len(selected) >= max_fallbacks:
            return
        used.add(kid)
        selected.append({
            "kernel_id": kid,
            "launch": json.loads(cand["launch_json"]) if cand["launch_json"] else {},
        })

    # 1. If primary is constrained (n>512 or non-standard quant_group), guarantee a generic-aligned backup first.
    if need_generic:
        for cand in gated:
            if _is_generic_aligned(cand["kernel_id"]):
                _add(cand)
                break

    # 2. If primary has large BM (>=64), guarantee a smaller-BM backup (for small pool_tokens).
    if need_small_bm:
        for cand in gated:
            c_bm = _parse_kernel_geom(cand["kernel_id"])["bm"]
            if 0 < c_bm < chosen_geom["bm"] and (not need_generic or _is_generic_aligned(cand["kernel_id"])):
                _add(cand)
                break
        if len(selected) < max_fallbacks and not any(
            0 < _parse_kernel_geom(s["kernel_id"])["bm"] < chosen_geom["bm"] for s in selected
        ):
            for cand in gated:
                c_bm = _parse_kernel_geom(cand["kernel_id"])["bm"]
                if 0 < c_bm < chosen_geom["bm"]:
                    _add(cand)
                    break

    # 3. Fill remaining slot (up to 1 for unconstrained primary, up to max_fallbacks for constrained/large-BM)
    # with the fastest runner-up.
    target_count = max_fallbacks if (need_generic or need_small_bm) else 1
    for cand in gated:
        if len(selected) >= target_count:
            break
        _add(cand)

    return selected


def _build_init_policy_rules(
    contract_scores_by_tokens: Dict[int, Dict[Tuple[str, str], float]],
    scale_mode: Optional[str] = None,
    include_tested_tokens: bool = False,
    enforce_wfp4a8_invariants: bool = False,
    decode_max_tokens: int = 512,
) -> List[Dict[str, Any]]:
    """Collapse per-token winning (weight_layout, buffer_layout) into ordered
    max_tokens_per_rank crossover rules for init_policy_CU{cu}.json."""
    if not contract_scores_by_tokens:
        return []
    ordered_tokens = sorted(contract_scores_by_tokens.keys())
    winners: List[Tuple[int, str, str]] = []
    for tok in ordered_tokens:
        c_map = contract_scores_by_tokens[tok]
        if not c_map:
            continue
        (wl, bl), _ = min(c_map.items(), key=lambda kv: (kv[1], kv[0]))
        winners.append((tok, wl, bl))
    if not winners:
        return []

    rules: List[Dict[str, Any]] = []
    for idx, (tok, wl, bl) in enumerate(winners):
        if rules and rules[-1]["weight_layout"] == wl and rules[-1]["buffer_layout"] == bl:
            rules[-1]["max_tokens_per_rank"] = tok if idx < len(winners) - 1 else None
            if include_tested_tokens:
                rules[-1]["tested_tokens_per_rank"].append(tok)
        else:
            rule: Dict[str, Any] = {
                "max_tokens_per_rank": tok if idx < len(winners) - 1 else None,
                "weight_layout": wl,
                "buffer_layout": bl,
            }
            if scale_mode:
                rule["scale_mode"] = scale_mode
            if include_tested_tokens:
                rule["tested_tokens_per_rank"] = [tok]
            rules.append(rule)
    if enforce_wfp4a8_invariants and rules:
        # 1) Runtime aligns capacity up to a multiple of 64 and caps decode_phased at decode_max_tokens.
        for r in rules:
            if r["buffer_layout"] == "decode_phased":
                raw_max = r["max_tokens_per_rank"]
                if raw_max is None:
                    raw_max = winners[-1][0]
                aligned_max = ((int(raw_max) + 63) // 64) * 64
                r["max_tokens_per_rank"] = min(aligned_max, decode_max_tokens)
        # 2) Trailing null fallback rule must always be wfp4a8_prefill.
        if rules[-1]["buffer_layout"] != "wfp4a8_prefill":
            fb_rule: Dict[str, Any] = {
                "max_tokens_per_rank": None,
                "weight_layout": rules[-1]["weight_layout"],
                "buffer_layout": "wfp4a8_prefill",
            }
            if scale_mode:
                fb_rule["scale_mode"] = scale_mode
            rules.append(fb_rule)
        else:
            rules[-1]["max_tokens_per_rank"] = None
    elif rules:
        rules[-1]["max_tokens_per_rank"] = None
    return rules


def _fmt_bucket_key(val: float) -> str:
    s = f"{val:.6f}".rstrip("0").rstrip(".")
    return s if "." in s else f"{s}.0"


def _select_with_hysteresis(
    buckets_rows: Dict[float, List[Dict[str, Any]]],
    min_gain: float,
    skew_guard_ratio: float,
    max_regression: float = 0.005,
    require_baseline: bool = True,
    bucket_tokens_map: Optional[Dict[float, int]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """Pick optimal (kernel_id, launch) + fallbacks per expected_tokens_per_expert.

    Enforces:
      - Baseline requirement (when require_baseline=True): require a valid OK
        __cpp_heuristic__ row before publishing; otherwise emit explicit cpp_fallback.
      - Skew guard: reject candidates with med_skew_ms > skew_guard_ratio * base_skew.
        If NO candidate passes, emit explicit cpp_fallback so runtime does not clamp
        to a neighboring bucket.
      - Zero-regression gate: reject publishing a primary OR fallback slower than
        (1 + max_regression) * base_score (also prevents hysteresis from holding a regression).
    """
    out_buckets: Dict[str, Dict[str, Any]] = {}
    report_rows: List[Dict[str, Any]] = []
    prev_choice: Optional[Tuple[str, str]] = None  # (kernel_id, launch_json)

    for epe in sorted(buckets_rows.keys()):
        all_rows = buckets_rows[epe]
        heur_rows = [r for r in all_rows if r["kernel_id"] == CPP_HEURISTIC_ID]
        heur_row = heur_rows[0] if heur_rows else None
        base_score = float(heur_row["score_ms"]) if heur_row else None
        base_skew = float(heur_row["med_skew_ms"]) if heur_row else None

        k_str = _fmt_bucket_key(epe)
        compiled_rows = [r for r in all_rows if r["kernel_id"] != CPP_HEURISTIC_ID]
        if not compiled_rows:
            # All compiled candidates failed (e.g. INVALID_ACC / TIMEOUT_HANG) — emit
            # explicit cpp_fallback so runtime does not clamp to a neighboring bucket.
            out_buckets[k_str] = {
                "kernel_id": "",
                "launch": {},
                "mode": "cpp_fallback",
            }
            if heur_row is not None:
                tok_val = int(heur_row["tokens"])
            elif all_rows:
                tok_val = int(all_rows[0]["tokens"])
            elif bucket_tokens_map is not None and epe in bucket_tokens_map:
                tok_val = int(bucket_tokens_map[epe])
            else:
                tok_val = 0
            report_rows.append({
                "tokens": tok_val,
                "epe": epe,
                "kernel_id": "<cpp_fallback: no_valid_candidate>",
                "score_us": (base_score * 1e3) if base_score is not None else None,
                "base_us": (base_score * 1e3) if base_score is not None else None,
                "speedup": 1.0 if base_score is not None else None,
            })
            prev_choice = None
            continue

        sample_row = compiled_rows[0]

        if require_baseline and base_score is None:
            out_buckets[k_str] = {
                "kernel_id": "",
                "launch": {},
                "mode": "cpp_fallback",
            }
            report_rows.append({
                "tokens": int(sample_row["tokens"]),
                "epe": epe,
                "kernel_id": "<cpp_fallback: missing_baseline>",
                "score_us": None,
                "base_us": None,
                "speedup": None,
            })
            prev_choice = None
            continue

        # Apply skew guard against dynamic __cpp_heuristic__ baseline.
        eligible = []
        for r in compiled_rows:
            if base_skew is not None and float(r["med_skew_ms"]) > skew_guard_ratio * base_skew:
                continue
            eligible.append(r)

        if not eligible:
            out_buckets[k_str] = {
                "kernel_id": "",
                "launch": {},
                "mode": "cpp_fallback",
            }
            report_rows.append({
                "tokens": int(sample_row["tokens"]),
                "epe": epe,
                "kernel_id": "<cpp_fallback: skew_guard>",
                "score_us": (base_score * 1e3) if base_score is not None else None,
                "base_us": (base_score * 1e3) if base_score is not None else None,
                "speedup": 1.0 if base_score is not None else None,
            })
            prev_choice = None
            continue

        by_choice: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for r in eligible:
            key = (r["kernel_id"], r["launch_json"])
            if key not in by_choice or float(r["score_ms"]) < float(by_choice[key]["score_ms"]):
                by_choice[key] = r

        ranked_rows = sorted(by_choice.values(), key=lambda r: float(r["score_ms"]))
        best_row = ranked_rows[0]
        chosen_row = best_row

        # Hysteresis: keep previous bucket's choice unless best improves score by > min_gain,
        # AND only if prev_row itself does not regress beyond max_regression vs C++ heuristic.
        if prev_choice is not None and prev_choice in by_choice:
            prev_row = by_choice[prev_choice]
            prev_score = float(prev_row["score_ms"])
            best_score = float(best_row["score_ms"])
            prev_within_gate = (
                base_score is None or prev_score <= (1.0 + max_regression) * base_score
            )
            if prev_within_gate and prev_score > 0 and (prev_score - best_score) / prev_score <= min_gain:
                chosen_row = prev_row

        # Zero-regression gate: do not publish a kernel significantly slower than __cpp_heuristic__.
        chosen_score = float(chosen_row["score_ms"])
        if base_score is not None and chosen_score > (1.0 + max_regression) * base_score:
            out_buckets[k_str] = {
                "kernel_id": "",
                "launch": {},
                "mode": "cpp_fallback",
            }
            report_rows.append({
                "tokens": int(chosen_row["tokens"]),
                "epe": epe,
                "kernel_id": f"<cpp_fallback: regressed {base_score / chosen_score:.3f}x>",
                "score_us": chosen_score * 1e3,
                "base_us": base_score * 1e3,
                "speedup": base_score / chosen_score if chosen_score > 0 else 1.0,
            })
            prev_choice = None
            continue

        prev_choice = (chosen_row["kernel_id"], chosen_row["launch_json"])

        # Build constraint-aware fallbacks (up to 2 distinct kernel_ids) that ALSO pass
        # the zero-regression gate against __cpp_heuristic__.
        fallbacks = _select_constraint_aware_fallbacks(
            chosen_kid=chosen_row["kernel_id"],
            ranked_rows=ranked_rows,
            base_score=base_score,
            max_regression=max_regression,
            max_fallbacks=2,
        )

        entry: Dict[str, Any] = {
            "kernel_id": chosen_row["kernel_id"],
            "launch": json.loads(chosen_row["launch_json"]) if chosen_row["launch_json"] else {},
        }
        if fallbacks:
            entry["fallbacks"] = fallbacks
        out_buckets[k_str] = entry

        speedup = (base_score / chosen_score) if (base_score is not None and chosen_score > 0) else None
        bal_cv = float(chosen_row["bal_cv"]) if chosen_row.get("bal_cv") not in (None, "") else None
        skew_cv = float(chosen_row["skew_cv"]) if chosen_row.get("skew_cv") not in (None, "") else None
        report_rows.append({
            "tokens": int(chosen_row["tokens"]),
            "epe": epe,
            "kernel_id": chosen_row["kernel_id"],
            "bal_us": float(chosen_row["med_balanced_ms"]) * 1e3 if chosen_row.get("med_balanced_ms") else None,
            "skew_us": float(chosen_row["med_skew_ms"]) * 1e3 if chosen_row.get("med_skew_ms") else None,
            "score_us": chosen_score * 1e3,
            "base_us": (base_score * 1e3) if base_score is not None else None,
            "speedup": speedup,
            "bal_cv": bal_cv,
            "skew_cv": skew_cv,
        })

    return out_buckets, report_rows


def _aggregate_mode_tables(
    tables: List[Dict[str, Dict[str, Any]]],
) -> Dict[str, Dict[str, Any]]:
    """Aggregate multiple exact/shape tables by majority vote per bucket key, preserving fallbacks."""
    all_keys = sorted({float(k) for t in tables for k in t.keys()})
    merged: Dict[str, Dict[str, Any]] = {}
    for kf in all_keys:
        k_str = _fmt_bucket_key(kf)
        votes: Counter = Counter()
        fb_votes: Counter = Counter()
        for t in tables:
            if k_str in t:
                item = t[k_str]
                mode = str(item.get("mode", ""))
                kid = str(item.get("kernel_id", ""))
                ljson = json.dumps(item.get("launch", {}), sort_keys=True)
                votes[(mode, kid, ljson)] += 1
                for fb in item.get("fallbacks", []):
                    fb_kid = str(fb.get("kernel_id", ""))
                    if fb_kid:
                        fb_votes[(fb_kid, json.dumps(fb.get("launch", {}), sort_keys=True))] += 1
        if not votes:
            continue
        ranked = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
        (win_mode, win_kid, win_ljson) = ranked[0][0]
        if win_mode == "cpp_fallback" or not win_kid:
            merged[k_str] = {
                "kernel_id": "",
                "launch": {},
                "mode": "cpp_fallback",
            }
            continue
        entry: Dict[str, Any] = {
            "kernel_id": win_kid,
            "launch": json.loads(win_ljson),
        }
        # Prefer second-most-voted primary (if distinct and not cpp_fallback) or top fallback votes.
        raw_fb_cands = [
            (kid, ljson) for (mode, kid, ljson), _ in ranked[1:]
            if mode != "cpp_fallback" and kid and kid != win_kid
        ] + [
            pair for pair, _ in sorted(fb_votes.items(), key=lambda kv: (-kv[1], kv[0][0]))
            if pair[0] != win_kid
        ]
        dedup_fb: List[Tuple[str, str]] = []
        seen_fb = {win_kid}
        for pair in raw_fb_cands:
            if pair[0] not in seen_fb:
                seen_fb.add(pair[0])
                dedup_fb.append(pair)
        if dedup_fb:
            need_gen = not _is_generic_aligned(win_kid)
            win_bm = _parse_kernel_geom(win_kid)["bm"]
            need_sbm = win_bm >= 64
            chosen_fbs: List[Tuple[str, str]] = []
            if need_gen:
                for pair in dedup_fb:
                    if _is_generic_aligned(pair[0]):
                        chosen_fbs.append(pair)
                        break
            if need_sbm:
                for pair in dedup_fb:
                    if pair not in chosen_fbs and 0 < _parse_kernel_geom(pair[0])["bm"] < win_bm:
                        chosen_fbs.append(pair)
                        break
            limit = 2 if (need_gen or need_sbm) else 1
            for pair in dedup_fb:
                if len(chosen_fbs) >= limit:
                    break
                if pair not in chosen_fbs:
                    chosen_fbs.append(pair)
            entry["fallbacks"] = [
                {"kernel_id": fb_kid, "launch": json.loads(fb_ljson)}
                for fb_kid, fb_ljson in chosen_fbs
            ]
        merged[k_str] = entry
    return merged


def aggregate_csv(
    csv_path: Path,
    config_root: Path,
    min_gain: float = 0.015,
    skew_guard_ratio: float = 1.03,
    max_regression: float = 0.005,
    require_baseline: bool = True,
    report_path: Optional[Path] = None,
    git_sha: Optional[str] = None,
    skip_bad_rows: bool = False,
    partial_run: bool = False,
    noisy_cv_threshold: float = 0.05,
) -> List[Path]:
    rows_all: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows_all.append(row)

    # Inherit provenance (git_sha, extension_sha256) from sidecar .meta.json when present.
    sidecar_meta: Dict[str, Any] = {}
    meta_path = csv_path.with_suffix(".meta.json")
    if meta_path.is_file():
        try:
            loaded_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded_meta, dict):
                sidecar_meta = loaded_meta
        except Exception:
            sidecar_meta = {}

    sha = git_sha or str(sidecar_meta.get("git_sha") or "") or _git_sha(Path(__file__).resolve().parents[2])
    ext_sha256 = str(sidecar_meta.get("extension_sha256") or "")
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # A prefill SymmBuffer fixes the input order and return format across all
    # forwards. Never mix capacities or publish contradictory metadata.
    prefill_buckets: Dict[Tuple[Any, ...], int] = {}
    prefill_cases = sidecar_meta.get("prefill_cases", {})
    prefill_layouts: Dict[Tuple[Any, ...], str] = {}

    def _row_gkey(r: Dict[str, Any]) -> Tuple[Any, ...]:
        prefill = r["buffer_layout"] == "wfp4a8_prefill"
        capacity = int(r["capacity"]) if prefill else 0
        return_format = r["return_format"] if prefill else ""
        key = (
            r["arch"],
            int(r["num_cus"]),
            r["quant_mode"],
            r["transport"],
            r["weight_layout"],
            r["buffer_layout"],
            int(r["num_experts"]),
            int(r["num_ranks"]),
            int(r["num_topk"]),
            int(r["hidden"]),
            int(r["intermediate_hidden"]),
            capacity,
            return_format,
        )
        if prefill:
            bucket = int(r["input_bucket"])
            tokens = int(r["tokens"])
            expected = round(tokens * int(r["num_ranks"]) * int(r["num_topk"]) / int(r["num_experts"]), 6)
            if (capacity % 64 or not 0 < tokens <= capacity
                    or float(r["expected_tokens_per_expert"]) != expected
                    or bucket not in (512, 1024, 8192)
                    or return_format not in ("fp8", "int8", "bf16") or int(r["l1_ngroup"]) != 1):
                raise ValueError(f"Invalid WFP4A8 prefill contract for {key}")
            if prefill_buckets.get(key, bucket) != bucket:
                raise ValueError(f"Conflicting input buckets for {key}")
            # A real run records its input order and eligible kernels together.
            # Standalone CSV imports lack that manifest. Accept only known
            # specializations there, never the retired b<capacity> IDs.
            case = prefill_cases.get(r.get("case_name"), {})
            layout = case.get("input_layout", "linear" if bucket == 512 else "k8")
            if layout not in ("linear", "k8") or prefill_layouts.get(key, layout) != layout:
                raise ValueError(f"Invalid or conflicting Prefill input layout for {key}")
            kid = r["kernel_id"] or ""
            if kid != CPP_HEURISTIC_ID:
                allowed = case.get("kernel_ids")
                if allowed is None:
                    variants = ("m80",) if layout == "linear" else ("matrix", "overlap")
                    allowed = {f"wfp4a8_prefill.m64k64_n512x512_w8_s2_c2_g256_{v}_{return_format}"
                               for v in variants}
                if kid not in allowed or not kid.startswith("wfp4a8_prefill.") or not kid.endswith(f"_{return_format}"):
                    raise ValueError(f"Prefill kernel {kid!r} does not match the buffer or return format")
            prefill_layouts[key] = layout
            prefill_buckets[key] = bucket
        return key

    grouped: Dict[Tuple[Any, ...], Dict[float, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    bucket_tokens_by_group: Dict[Tuple[Any, ...], Dict[float, int]] = defaultdict(dict)
    # Only Prefill rechecks individual candidates. A failed recheck invalidates
    # its previous score. Keep all successful measurements for other layouts.
    rows_ok: List[Dict[str, Any]] = []
    latest_prefill: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    # Preserve every attempted bucket (even if all candidates failed) so runtime emits explicit cpp_fallback.
    skipped_bad_rows = 0
    for row_idx, r in enumerate(rows_all, start=2):
        try:
            if not r.get("expected_tokens_per_expert"):
                raise ValueError("missing required field 'expected_tokens_per_expert'")
            gk = _row_gkey(r)
            epe_val = float(r["expected_tokens_per_expert"])
        except (KeyError, ValueError, TypeError) as exc:
            if not skip_bad_rows:
                raise
            skipped_bad_rows += 1
            warnings.warn(
                f"[aggregate_configs] Skipping malformed CSV row {row_idx} in {csv_path}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            continue
        grouped[gk].setdefault(epe_val, [])
        if r["buffer_layout"] == "wfp4a8_prefill":
            latest_prefill[gk, epe_val, r["kernel_id"], r["launch_json"]] = r
        elif r.get("status") == "OK" and r.get("score_ms"):
            rows_ok.append(r)
        if r.get("tokens"):
            bucket_tokens_by_group[gk].setdefault(epe_val, int(r["tokens"]))
    rows_ok.extend(r for r in latest_prefill.values() if r.get("status") == "OK" and r.get("score_ms"))
    if not rows_ok:
        raise ValueError(f"No valid OK rows found in {csv_path}")
    for r in rows_ok:
        grouped[_row_gkey(r)][float(r["expected_tokens_per_expert"])].append(r)

    # The crossover policy has no topology or return-format dimension.
    # Reject incompatible inputs before writing any table, even for --emit-only.
    if prefill_buckets and any(r.get("quant_mode") == "wfp4a8" and r.get("buffer_layout") == "decode_phased"
                               for r in rows_all):
        topologies = {}
        for arch, cu, mode, transport, _, layout, e, ep, tk, h, ih, _, fmt in grouped:
            if mode != "wfp4a8":
                continue
            if layout == "wfp4a8_prefill" and fmt != "fp8":
                raise ValueError("Tune INT8 and BF16 returns in a separate Prefill-only run")
            shape = (arch, cu, transport, tk, h, ih)
            if topologies.setdefault(shape, (e, ep)) != (e, ep):
                raise ValueError(f"Conflicting expert topologies in WFP4A8 crossover for {shape}")

    written_paths: List[Path] = []
    shape_buckets_pool: Dict[Tuple[Any, ...], List[Dict[str, Dict[str, Any]]]] = defaultdict(list)
    default_buckets_pool: Dict[Tuple[Any, ...], List[Dict[str, Dict[str, Any]]]] = defaultdict(list)
    md_lines: List[str] = ["# MegaMoE Tune Report\n"]
    if skipped_bad_rows:
        md_lines.append(f"> Warning: skipped {skipped_bad_rows} malformed CSV row(s) during aggregation.\n")

    for gkey, epe_map in sorted(grouped.items()):
        arch, num_cus, qmode, transport, wlayout, blayout, E, EP, TK, H, IH, capacity, return_format = gkey
        buckets, rep_rows = _select_with_hysteresis(
            epe_map,
            min_gain=min_gain,
            skew_guard_ratio=skew_guard_ratio,
            max_regression=max_regression,
            require_baseline=require_baseline,
            bucket_tokens_map=bucket_tokens_by_group.get(gkey),
        )
        out_dir = config_root / arch / qmode / transport / wlayout / blayout
        out_dir.mkdir(parents=True, exist_ok=True)

        cap_suffix = f"_CAP{capacity}" if capacity else ""
        fmt_suffix = f"_{return_format}" if capacity and return_format != "fp8" else ""
        exact_path = out_dir / f"E{E}_EP{EP}_TK{TK}_H{H}_IH{IH}{cap_suffix}_CU{num_cus}{fmt_suffix}.json"
        meta_obj: Dict[str, Any] = {
            "arch": arch,
            "num_cus": num_cus,
            "quant_mode": qmode,
            "transport": transport,
            "weight_layout": wlayout,
            "buffer_layout": blayout,
            "bucket_key": "expected_tokens_per_expert",
            "empty_rank_policy": "capacity_expected",
            "git_sha": sha,
            "tuned_at": now_iso,
            "shape": {
                "num_experts": E,
                "num_ranks": EP,
                "num_topk": TK,
                "hidden": H,
                "intermediate_hidden": IH,
            },
        }
        if capacity:
            meta_obj.update(
                **meta_obj["shape"], capacity=capacity, input_bucket=prefill_buckets[gkey],
                input_layout=prefill_layouts[gkey],
                return_format=return_format, l1_ngroup=1, scale_mode="channelwise_fp32",
                bucket_key="tokens_per_rank",
            )
            del meta_obj["empty_rank_policy"]
            buckets = {
                str(tokens): buckets[_fmt_bucket_key(epe)]
                for epe, tokens in sorted(bucket_tokens_by_group[gkey].items())
            }
        if ext_sha256:
            meta_obj["extension_sha256"] = ext_sha256
        payload = {
            "schema_version": 2,
            "meta": meta_obj,
            "buckets": buckets,
        }
        _write_text_atomic(exact_path, json.dumps(payload, indent=2) + "\n")
        written_paths.append(exact_path)

        if not capacity:
            shape_buckets_pool[(arch, num_cus, qmode, transport, wlayout, blayout, TK, H, IH)].append(buckets)
            default_buckets_pool[(arch, num_cus, qmode, transport, wlayout, blayout)].append(buckets)

        md_lines.append(f"## {qmode} `{exact_path.stem}` ({arch}, {transport})\n")
        md_lines.append("| Tokens | Exp Tok/Exp | Selected `kernel_id` | Balanced (us) | Skew (us) | Score (us) | C++ Heuristic (us) | Speedup |")
        md_lines.append("| ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |")
        for rr in rep_rows:
            bal_s = f"{rr['bal_us']:.1f}" if rr.get("bal_us") is not None else "-"
            skw_s = f"{rr['skew_us']:.1f}" if rr.get("skew_us") is not None else "-"
            score_s = f"{rr['score_us']:.1f}" if rr["score_us"] is not None else "-"
            base_s = f"{rr['base_us']:.1f}" if rr["base_us"] is not None else "-"
            sp_s = f"{rr['speedup']:.3f}x" if rr["speedup"] is not None else "N/A"
            max_cv = max(rr.get("bal_cv") or 0.0, rr.get("skew_cv") or 0.0)
            if max_cv > noisy_cv_threshold:
                sp_s = f"{sp_s} (NOISY cv={max_cv:.2f})"
            md_lines.append(
                f"| {rr['tokens']} | {rr['epe']:.3f} | `{rr['kernel_id']}` | "
                f"{bal_s} | {skw_s} | {score_s} | {base_s} | {sp_s} |"
            )
        md_lines.append("")

    for skey, tables in sorted(shape_buckets_pool.items()):
        arch, num_cus, qmode, transport, wlayout, blayout, TK, H, IH = skey
        out_dir = config_root / arch / qmode / transport / wlayout / blayout
        out_dir.mkdir(parents=True, exist_ok=True)
        shape_path = out_dir / f"TK{TK}_H{H}_IH{IH}_CU{num_cus}.json"
        payload = {
            "schema_version": 2,
            "meta": {
                "arch": arch,
                "num_cus": num_cus,
                "quant_mode": qmode,
                "transport": transport,
                "weight_layout": wlayout,
                "buffer_layout": blayout,
                "bucket_key": "expected_tokens_per_expert",
                "empty_rank_policy": "capacity_expected",
                "git_sha": sha,
                "tuned_at": now_iso,
                "shape": {"num_topk": TK, "hidden": H, "intermediate_hidden": IH},
            },
            "buckets": _aggregate_mode_tables(tables),
        }
        _write_text_atomic(shape_path, json.dumps(payload, indent=2) + "\n")
        written_paths.append(shape_path)

    if partial_run:
        print(
            "[aggregate_configs] partial_run=True: skipping shared DEFAULT_CU* and init_policy_CU* overwrite",
            flush=True,
        )
    else:
        for dkey, tables in sorted(default_buckets_pool.items()):
            arch, num_cus, qmode, transport, wlayout, blayout = dkey
            out_dir = config_root / arch / qmode / transport / wlayout / blayout
            out_dir.mkdir(parents=True, exist_ok=True)
            default_path = out_dir / f"DEFAULT_CU{num_cus}.json"
            payload = {
                "schema_version": 2,
                "meta": {
                    "arch": arch,
                    "num_cus": num_cus,
                    "quant_mode": qmode,
                    "transport": transport,
                    "weight_layout": wlayout,
                    "buffer_layout": blayout,
                    "bucket_key": "expected_tokens_per_expert",
                    "empty_rank_policy": "capacity_expected",
                    "git_sha": sha,
                    "tuned_at": now_iso,
                },
                "buckets": _aggregate_mode_tables(tables),
            }
            _write_text_atomic(default_path, json.dumps(payload, indent=2) + "\n")
            written_paths.append(default_path)

    # Cross-contract init_policy_CU{cu}.json generation (Tier 1) whenever multiple
    # (weight_layout, buffer_layout) contracts were benchmarked for the same (arch, cu, qmode, transport)
    # — including unified WFP4A8 Decode (decode_phased) vs Prefill (wfp4a8_prefill) crossover.
    policy_scores: Dict[Tuple[Any, ...], Dict[str, Dict[int, Dict[Tuple[str, str], float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(dict))
    )
    policy_pre_flags: Dict[Tuple[Any, ...], Dict[str, Dict[int, Dict[Tuple[str, str], int]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(dict))
    )
    policy_prefill_exact: Dict[Tuple[Any, ...], Dict[str, Dict[int, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    policy_contracts_seen: Dict[Tuple[Any, ...], set] = defaultdict(set)
    for r in rows_ok:
        if r["kernel_id"] == CPP_HEURISTIC_ID:
            continue
        pkey = (r["arch"], int(r["num_cus"]), r["quant_mode"], r["transport"])
        skey_str = f"TK{int(r['num_topk'])}_H{int(r['hidden'])}_IH{int(r['intermediate_hidden'])}"
        tok = int(r["tokens"])
        c_pair = (r["weight_layout"], r["buffer_layout"])
        policy_contracts_seen[pkey].add(c_pair)
        score = float(r["score_ms"])
        raw_inc = r.get("includes_preprocess")
        inc_flag = int(raw_inc) if raw_inc not in (None, "") else None
        if r["buffer_layout"] == "wfp4a8_prefill" and r.get("capacity"):
            cap_val = int(r["capacity"])
            aligned_tok = ((tok + 63) // 64) * 64
            if cap_val == aligned_tok:
                prev_ex = policy_prefill_exact[pkey][skey_str].get(tok)
                if prev_ex is None or score < prev_ex:
                    policy_prefill_exact[pkey][skey_str][tok] = score
        prev = policy_scores[pkey][skey_str][tok].get(c_pair)
        if prev is None or score < prev:
            policy_scores[pkey][skey_str][tok][c_pair] = score
            if inc_flag is not None:
                policy_pre_flags[pkey][skey_str][tok][c_pair] = inc_flag

    # Prefer exact-capacity prefill measurements over oversized long-lived buffers on overlap tokens.
    for pkey, shapes_map in policy_prefill_exact.items():
        for skey_str, tok_exact in shapes_map.items():
            for tok, exact_score in tok_exact.items():
                for c_pair in list(policy_scores[pkey][skey_str][tok].keys()):
                    if c_pair[1] == "wfp4a8_prefill":
                        policy_scores[pkey][skey_str][tok][c_pair] = exact_score

    # Drop overlap tokens whose competing contracts have explicitly mismatched timing envelopes
    # (one includes preprocess and the other excludes it) so crossover comparisons stay apples-to-apples.
    for pkey, shapes_map in list(policy_scores.items()):
        for skey_str, tok_map in list(shapes_map.items()):
            for tok in list(tok_map.keys()):
                if len(tok_map[tok]) < 2:
                    continue
                flags = policy_pre_flags[pkey][skey_str].get(tok, {})
                if len(flags) >= 2 and len(set(flags.values())) > 1:
                    warnings.warn(
                        f"[aggregate_configs] Skipping crossover comparison for {skey_str} T={tok}: "
                        f"mismatched includes_preprocess envelopes across contracts ({flags})",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    del tok_map[tok]

    if not partial_run:
        for pkey, contracts_set in sorted(policy_contracts_seen.items()):
            if len(contracts_set) < 2:
                continue
            arch, num_cus, qmode, transport = pkey
            policy_dir = config_root / arch / qmode / transport
            policy_dir.mkdir(parents=True, exist_ok=True)
            policy_path = policy_dir / f"init_policy_CU{num_cus}.json"
            shape_policies: Dict[str, Any] = {}
            scale_mode = "channelwise_fp32" if qmode == "wfp4a8" else None
            for skey_str, tok_map in sorted(policy_scores[pkey].items()):
                rules = _build_init_policy_rules(
                    tok_map,
                    scale_mode=scale_mode,
                    include_tested_tokens=(qmode == "wfp4a8"),
                    enforce_wfp4a8_invariants=(qmode == "wfp4a8"),
                )
                if rules:
                    shape_policies[skey_str] = {"rules": rules}
                    if qmode == "wfp4a8":
                        md_lines.append(f"## WFP4A8 Phase Crossover `{skey_str}` (`{arch}`, CU{num_cus})\n")
                        md_lines.append("| Tokens | Decode (us) | Prefill (us) | Winner |")
                        md_lines.append("| ---: | ---: | ---: | :--- |")
                        for tok in sorted(tok_map.keys()):
                            dec_s = next((v for (_, b), v in tok_map[tok].items() if b == "decode_phased"), None)
                            pre_s = next((v for (_, b), v in tok_map[tok].items() if b == "wfp4a8_prefill"), None)
                            win_bl = min(tok_map[tok].items(), key=lambda kv: (kv[1], kv[0]))[0][1]
                            d_str = f"{dec_s * 1e3:.2f}" if dec_s is not None else "-"
                            p_str = f"{pre_s * 1e3:.2f}" if pre_s is not None else "-"
                            md_lines.append(f"| {tok} | {d_str} | {p_str} | `{win_bl}` |")
                        md_lines.append("")
            if shape_policies:
                pol_payload = {
                    "schema_version": 2,
                    "meta": {
                        "arch": arch,
                        "num_cus": num_cus,
                        "quant_mode": qmode,
                        "transport": transport,
                        "git_sha": sha,
                        "tuned_at": now_iso,
                    },
                    "shape_policies": shape_policies,
                }
                _write_text_atomic(policy_path, json.dumps(pol_payload, indent=2) + "\n")
                written_paths.append(policy_path)

    if report_path is not None:
        _write_text_atomic(report_path, "\n".join(md_lines) + "\n")

    return written_paths


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Aggregate MegaMoE raw tune CSV into JSON config tables")
    p.add_argument("--input-csv", required=True)
    p.add_argument(
        "--config-root",
        default=str(Path(__file__).resolve().parents[2] / "deepgemm" / "mega" / "configs"),
    )
    p.add_argument("--min-gain", type=float, default=0.015)
    p.add_argument("--skew-guard-ratio", type=float, default=1.03)
    p.add_argument("--max-regression", type=float, default=0.005)
    p.add_argument("--allow-missing-baseline", action="store_true")
    p.add_argument(
        "--skip-bad-rows",
        action="store_true",
        help="Warn and skip malformed CSV rows instead of aborting aggregation",
    )
    p.add_argument(
        "--partial-run",
        action="store_true",
        help="Skip overwriting shared DEFAULT_CU* and init_policy_CU* tables",
    )
    p.add_argument("--report-md", default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    paths = aggregate_csv(
        csv_path=Path(args.input_csv),
        config_root=Path(args.config_root),
        min_gain=args.min_gain,
        skew_guard_ratio=args.skew_guard_ratio,
        max_regression=args.max_regression,
        require_baseline=not args.allow_missing_baseline,
        report_path=Path(args.report_md) if args.report_md else None,
        skip_bad_rows=args.skip_bad_rows,
        partial_run=args.partial_run,
    )
    print(f"[aggregate_configs] wrote {len(paths)} config files:")
    for p in paths:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
