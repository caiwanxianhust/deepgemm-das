#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Outer supervisor driver for MegaMoE offline tuning.

Features:
  - hy-smi / rocm-smi GPU idle pre-flight guard (double sample)
  - Per-case subprocess isolation with heartbeat hang watchdog + auto-resume
  - --emit-only mode to re-aggregate an existing CSV without running GPUs
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore

from aggregate_configs import aggregate_csv
from runners import WFP4A8_PREFILL, WFP4A8_PREFILL_FORMATS, create_runner
from worker_bench import (
    CSV_FIELDS,
    NO_PRUNE_HELP,
    PREFILL_FIELDS,
    _append_csv_row,
    assert_no_tactic_env_overrides,
)


def _load_cases_file(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    if yaml is None:
        raise RuntimeError(
            "PyYAML is required to load .yml case files (pip install pyyaml), "
            "or pass a .json case file."
        )
    return yaml.safe_load(text)


def _parse_gpu_util(output: str) -> Dict[int, float]:
    """Parse rocm-smi lines or the hy-smi table by device ID, never by row order."""
    values = {}
    column = None
    for line in output.splitlines():
        match = re.search(r"(?:HCU|GPU)\s*\[(\d+)\].*?(?:HCU|GPU) use[^:]*:\s*([\d.]+)\s*%?\s*$",
                          line, re.IGNORECASE)
        fields = line.split()
        if match:
            device, value = match.groups()
        elif fields and fields[0] in ("HCU", "GPU") and fields[0] + "%" in fields:
            column = fields.index(fields[0] + "%")
            continue
        elif column is not None and len(fields) > column and fields[0].isdigit():
            device, value = fields[0], fields[column].rstrip("%")
        else:
            continue
        util = float(value)
        if not 0 <= util <= 100 or int(device) in values:
            raise ValueError("invalid or duplicate utilization reading")
        values[int(device)] = util
    return values


def _parse_gpu_vram_mib(output: str) -> Dict[int, float]:
    """Parse per-device VRAM used (MiB) from rocm-smi / hy-smi --showmeminfo vram output."""
    values: Dict[int, float] = {}
    for line in output.splitlines():
        match = re.search(
            r"(?:HCU|GPU)\s*\[(\d+)\].*?vram Total Used Memory\s*\((MiB|B|KiB|GiB)\)\s*:\s*([\d.]+)\s*$",
            line,
            re.IGNORECASE,
        )
        if not match:
            continue
        device, unit, raw_val = match.groups()
        val = float(raw_val)
        unit_l = unit.lower()
        if unit_l == "b":
            val /= (1024.0 * 1024.0)
        elif unit_l == "kib":
            val /= 1024.0
        elif unit_l == "gib":
            val *= 1024.0
        if val < 0 or int(device) in values:
            raise ValueError("invalid or duplicate VRAM reading")
        values[int(device)] = val
    return values


def _sample_gpu_util(target_ids: List[int]) -> Dict[int, float]:
    util, _ = _sample_gpu_state(target_ids)
    return util


def _sample_gpu_state(
    target_ids: List[int],
    require_vram: bool = False,
) -> Tuple[Dict[int, float], Dict[int, float]]:
    errors = []
    for tool, default, flags in (
        ("rocm-smi", "/opt/dtk/bin/rocm-smi", ["--showuse", "--showmeminfo", "vram"]),
        ("hy-smi", "/opt/hyhal/bin/hy-smi", ["--showuse", "--showmeminfo", "vram"]),
    ):
        cmd = [shutil.which(tool) or default, *flags]
        try:
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=10)
            values = _parse_gpu_util(out)
            missing = sorted(set(target_ids) - values.keys())
            if missing:
                errors.append(f"{tool}: no utilization for {missing}")
                continue
            vram = _parse_gpu_vram_mib(out)
            if require_vram:
                missing_vram = sorted(set(target_ids) - vram.keys())
                if missing_vram:
                    errors.append(f"{tool}: no VRAM reading for {missing_vram}")
                    continue
            return values, vram
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            errors.append(f"{tool}: {exc}")
    raise RuntimeError("Cannot verify GPU idle state. Check SMI tools or explicitly pass "
                       "--skip-idle-check. " + ". ".join(errors))


def _check_gpus_idle(
    num_ranks: int,
    wait_idle: bool,
    max_util: float = 5.0,
    max_vram_mib: float = 2048.0,
) -> None:
    vis = os.environ.get("HIP_VISIBLE_DEVICES", "").strip()
    ids = vis.split(",")[:num_ranks] if vis else [str(i) for i in range(num_ranks)]
    if not all(i.strip().isdigit() for i in ids) or len(set(map(int, ids))) != num_ranks:
        raise RuntimeError(f"Expected {num_ranks} distinct device IDs in HIP_VISIBLE_DEVICES={vis!r}")
    target_ids = list(map(int, ids))
    require_vram = max_vram_mib > 0
    deadline = time.monotonic() + 600.0
    while True:
        s1, v1 = _sample_gpu_state(target_ids, require_vram=require_vram)
        time.sleep(2.0)
        s2, v2 = _sample_gpu_state(target_ids, require_vram=require_vram)
        busy = [(i, max(s1[i], s2[i])) for i in target_ids if max(s1[i], s2[i]) > max_util]
        busy_vram = [
            (i, round(max(v1[i], v2[i]), 1))
            for i in target_ids
            if require_vram and max(v1[i], v2[i]) > max_vram_mib
        ]
        if not busy and not busy_vram:
            return
        if not wait_idle or time.monotonic() >= deadline:
            reasons = []
            if busy:
                reasons.append(f"util > {max_util}%: {busy}")
            if busy_vram:
                reasons.append(f"vram > {max_vram_mib:.0f} MiB: {busy_vram}")
            raise RuntimeError(
                f"Target GPUs are not idle ({'; '.join(reasons)}). "
                "Wait for idle GPUs, pass --wait-gpu-idle, or pass --skip-idle-check."
            )
        print(f"[driver] waiting for idle GPUs (busy={busy}, busy_vram={busy_vram})...", flush=True)
        time.sleep(5.0)


def _append_hang_row(csv_path: Path, case: Dict[str, Any], cfg: Dict[str, Any], hb: Dict[str, Any]) -> None:
    T = int(hb.get("tokens", 0))
    E = int(case["num_experts"])
    EP = int(case["num_ranks"])
    TK = int(case["num_topk"])
    epe = round(float(T * EP * TK) / float(E), 6) if E > 0 else 0.0
    _append_csv_row(csv_path, {
        "case_name": case["name"],
        "arch": hb.get("arch", ""),
        "num_cus": hb.get("num_cus", ""),
        "quant_mode": hb.get("quant_mode", cfg["quant_mode"]),
        "transport": hb.get("transport", cfg.get("transport", "ipc")),
        "weight_layout": hb.get("weight_layout", cfg.get("weight_layout", "")),
        "buffer_layout": hb.get("buffer_layout", case.get("buffer_layout", cfg.get("buffer_layout", ""))),
        **{key: hb[key] for key in PREFILL_FIELDS if key in hb},
        "num_experts": E,
        "num_ranks": EP,
        "num_topk": TK,
        "hidden": case["hidden"],
        "intermediate_hidden": case["intermediate_hidden"],
        "tokens": T,
        "expected_tokens_per_expert": epe,
        "kernel_id": hb.get("kernel_id", ""),
        "launch_json": hb.get("launch_json", "{}"),
        "stage": hb.get("stage", ""),
        "status": "TIMEOUT_HANG",
    })


def _read_heartbeat(path: Path, case_name: str) -> Optional[Dict[str, Any]]:
    try:
        hb = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if (not isinstance(hb, dict) or hb.get("case_name") != case_name
            or not isinstance(hb.get("start_ts"), (int, float))
            or not isinstance(hb.get("stage"), str)):
        return None
    if hb["stage"] not in ("prepare", "shutdown") and not (
        isinstance(hb.get("kernel_id"), str) and hb["kernel_id"]
        and isinstance(hb.get("tokens"), int)
    ):
        return None
    return hb


def _watch_worker(proc, hb_path: Path, case_name: str, args: argparse.Namespace):
    # The worker's timestamp identifies progress. All deadlines use our own clock.
    last = None
    since = time.monotonic()
    while proc.poll() is None:
        hb = _read_heartbeat(hb_path, case_name)
        now = time.monotonic()
        if hb is not None and hb != last:
            last, since = hb, now
        stage = last["stage"] if last else "startup"
        timeout = args.startup_timeout if stage in ("startup", "prepare") else args.candidate_timeout
        if now - since >= timeout:
            # start_new_session=True makes the child the process group leader.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                print(
                    f"[driver] WARNING: timed out waiting for killed process group pid={proc.pid} "
                    f"(case={case_name})",
                    flush=True,
                )
            if hb is None or stage in ("prepare", "shutdown"):
                raise RuntimeError(f"Worker timeout after {timeout}s for {case_name} during {stage} "
                                   "(no active candidate heartbeat)")
            print(f"[driver] TIMEOUT_HANG after {timeout}s on case={case_name} "
                  f"T={hb['tokens']} kernel_id={hb['kernel_id']}", flush=True)
            return hb
        time.sleep(1.0)
    if proc.returncode != 0:
        raise RuntimeError(f"worker_bench.py failed for case={case_name} with exit code {proc.returncode}")
    return None


def _validate_prefill_run(cfg: Dict[str, Any], override: Optional[str], csv_path: Path,
                          only_cases: Optional[set] = None) -> None:
    """Validate before auto expansion, including when --emit-only skips workers."""
    wfp4a8 = cfg.get("quant_mode") == "wfp4a8"
    if not wfp4a8 and not override:
        return
    layout = cfg.get("buffer_layout")
    cases = cfg.get("cases", [])
    layouts = {case.get("buffer_layout") or layout for case in cases} or {layout}
    prefill_only = wfp4a8 and layout in (None, WFP4A8_PREFILL) and layouts == {WFP4A8_PREFILL}
    for item in [cfg, *cases]:
        if (override or "return_format" in item) and not prefill_only:
            raise ValueError("--combine-dtype and return_format require a WFP4A8 Prefill-only run")
        if "return_format" in item and item["return_format"] not in WFP4A8_PREFILL_FORMATS:
            raise ValueError(f"Invalid WFP4A8 Prefill return_format: {item['return_format']!r}")

    if not layouts.intersection(("auto", WFP4A8_PREFILL)) or not csv_path.is_file():
        return
    # The driver aggregates the entire file, including rows from earlier runs.
    # A Prefill-only invocation must never republish Decode or init_policy.
    if only_cases and not prefill_only:
        selected = {c["buffer_layout"] for c in expand_unified_cases(cfg, cases)
                    if c["name"] in only_cases or c["name"].split("__", 1)[0] in only_cases}
        prefill_only = selected == {WFP4A8_PREFILL}
    default = cfg.get("return_format", "fp8")
    formats = {case["name"]: case.get("return_format", default) for case in cases}
    with csv_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("buffer_layout") == WFP4A8_PREFILL:
                expected = override or formats.get(row.get("case_name"), default)
                if row.get("return_format") != expected:
                    raise ValueError(f"Prefill return format mismatch in {csv_path}. Use a separate output directory.")
            elif prefill_only:
                raise ValueError(f"Non-Prefill rows in {csv_path}. Use a separate output directory.")


def _run_case_with_watchdog(
    case: Dict[str, Any],
    cfg: Dict[str, Any],
    csv_path: Path,
    hb_path: Path,
    args: argparse.Namespace,
) -> None:
    worker_py = Path(__file__).resolve().parent / "worker_bench.py"
    tokens_str = ",".join(str(t) for t in case["tokens"])
    max_restarts = 8

    for attempt in range(max_restarts):
        case_layout = str(case.get("buffer_layout") or cfg.get("buffer_layout", "decode_phased"))
        cmd: List[str] = [
            sys.executable,
            str(worker_py),
            "--case-name", str(case["name"]),
            "--quant-mode", str(cfg["quant_mode"]),
            "--buffer-layout", case_layout,
            "--num-experts", str(case["num_experts"]),
            "--num-ranks", str(case["num_ranks"]),
            "--num-topk", str(case["num_topk"]),
            "--hidden", str(case["hidden"]),
            "--intermediate-hidden", str(case["intermediate_hidden"]),
            "--tokens", tokens_str,
            "--transport", str(cfg.get("transport", "ipc")),
            "--cache-mode", str(args.cache_mode),
            "--output-csv", str(csv_path),
            "--heartbeat-file", str(hb_path),
            "--warmup", str(args.warmup),
            "--iters", str(args.iters),
            "--repeats", str(args.repeats),
            "--port", str(args.base_port + attempt),
        ]
        if case_layout == WFP4A8_PREFILL:
            dtype = args.combine_dtype or case.get("return_format", cfg.get("return_format", "fp8"))
            cmd.extend(["--combine-dtype", dtype])
        if "capacity" in case:
            cmd.extend(["--capacity", str(case["capacity"])])
        if args.resume or attempt > 0:
            cmd.append("--resume")
        if args.force_resume:
            cmd.append("--force-resume")
        if args.gemm_only:
            cmd.append("--gemm-only")
        if args.no_prune:
            cmd.append("--no-prune")
        if args.adaptive_anchors:
            cmd.append("--adaptive-anchors")
        if args.check_rank_imbalance:
            cmd.append("--check-rank-imbalance")

        if hb_path.exists():
            hb_path.unlink(missing_ok=True)

        print(f"[driver] launching case={case['name']} attempt={attempt + 1}", flush=True)
        proc = subprocess.Popen(cmd, start_new_session=True)
        hang = _watch_worker(proc, hb_path, case["name"], args)
        if hang is None:
            return
        _append_hang_row(csv_path, case, cfg, hang)

    raise RuntimeError(f"case={case['name']} exceeded max_restarts={max_restarts} due to hangs")




def expand_unified_cases(
    cfg: Dict[str, Any],
    cases: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Expand ``buffer_layout: auto`` WFP4A8 cases into Decode + Prefill sub-cases.

    A single unified case with e.g. ``tokens: [1, 2, ..., 512, 1024, ..., 8192]``
    is expanded so one driver run benchmarks:
      1. ``decode_phased`` for all ``T <= decode_max_tokens`` (default hardware cap 512)
      2. ``wfp4a8_prefill`` for overlap tokens (``>= prefill_min_tokens``, default 256)
         and large tokens (exact-cap runs plus a long-lived max-cap run when >1 token).
    ``aggregate_configs.py`` then compares both layouts on overlap tokens and emits
    all Decode tables, Prefill CAP tables, and the crossover ``init_policy_CU<cu>.json``.
    """
    from deepgemm.mega.tune.policy import WFP4A8_DECODE_MAX_TOKENS

    qmode = str(cfg.get("quant_mode", ""))
    top_layout = str(cfg.get("buffer_layout", "decode_phased"))
    expanded: List[Dict[str, Any]] = []
    for case in cases:
        layout = str(case.get("buffer_layout") or top_layout)
        if qmode != "wfp4a8" or layout != "auto":
            expanded.append(dict(case, buffer_layout=layout))
            continue

        tokens = sorted({int(x) for x in case["tokens"]})
        decode_max = min(int(case.get("decode_max_tokens", WFP4A8_DECODE_MAX_TOKENS)), WFP4A8_DECODE_MAX_TOKENS)
        prefill_min = int(case.get("prefill_min_tokens", 256))
        gap_tokens = [tok for tok in tokens if decode_max < tok < prefill_min]
        if gap_tokens:
            raise ValueError(
                f"Unified case {case['name']!r} has uncovered token(s) {gap_tokens} between "
                f"decode_max_tokens={decode_max} and prefill_min_tokens={prefill_min}"
            )
        decode_tokens = [tok for tok in tokens if 0 < tok <= decode_max]
        prefill_tokens = [tok for tok in tokens if tok >= prefill_min]

        if decode_tokens:
            dec_case = dict(case)
            dec_case["name"] = f"{case['name']}__decode"
            dec_case["buffer_layout"] = "decode_phased"
            dec_case["tokens"] = decode_tokens
            dec_case.pop("capacity", None)
            expanded.append(dec_case)

        if prefill_tokens:
            raw_caps = case.get("prefill_capacities")
            if raw_caps is not None:
                caps = sorted({((int(c) + 63) // 64) * 64 for c in raw_caps})
            else:
                caps = sorted({((tok + 63) // 64) * 64 for tok in prefill_tokens})
            max_cap = caps[-1]
            for cap in caps:
                sub_tokens = (
                    [tok for tok in prefill_tokens if tok <= cap]
                    if cap == max_cap and len(prefill_tokens) > 1
                    else [tok for tok in prefill_tokens if ((tok + 63) // 64) * 64 == cap]
                )
                if not sub_tokens:
                    sub_tokens = [tok for tok in prefill_tokens if tok <= cap]
                if not sub_tokens:
                    continue
                pre_case = dict(case)
                pre_case["name"] = f"{case['name']}__prefill_cap{cap}"
                pre_case["buffer_layout"] = WFP4A8_PREFILL
                pre_case["capacity"] = cap
                pre_case["tokens"] = sub_tokens
                expanded.append(pre_case)
    return expanded


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MegaMoE offline tune supervisor")
    p.add_argument("--cases", required=True, help="Path to YAML/JSON cases file")
    p.add_argument("--output-dir", default="/tmp/mega_tune_out")
    p.add_argument(
        "--config-root",
        default=str(Path(__file__).resolve().parents[2] / "deepgemm" / "mega" / "configs"),
    )
    p.add_argument("--only-cases", default="", help="Comma-separated case names to run")
    p.add_argument("--combine-dtype", choices=WFP4A8_PREFILL_FORMATS, help="Override the WFP4A8 Prefill return format")
    p.add_argument("--cache-mode", default="cold", choices=["cold", "warm"])
    p.add_argument("--startup-timeout", type=float, default=300.0,
                   help="Seconds allowed for worker startup and preparation of each token bucket")
    p.add_argument("--candidate-timeout", type=float, default=60.0)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--min-gain", type=float, default=0.015)
    p.add_argument("--gemm-only", action="store_true")
    p.add_argument("--no-prune", action="store_true", help=NO_PRUNE_HELP)
    p.add_argument("--adaptive-anchors", action="store_true")
    p.add_argument("--check-rank-imbalance", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--force-resume", action="store_true")
    p.add_argument("--allow-missing-baseline", action="store_true")
    p.add_argument(
        "--allow-partial-shared-overwrite",
        action="store_true",
        help="Allow --only-cases aggregation to overwrite shared DEFAULT and init_policy JSONs",
    )
    p.add_argument("--max-idle-vram-mib", type=float, default=2048.0,
                   help="Reject GPUs with used VRAM above this MiB threshold during idle check (<=0 disables)")
    p.add_argument("--emit-only", action="store_true", help="Skip GPU runs; only aggregate existing CSV")
    p.add_argument("--skip-aggregate", action="store_true")
    p.add_argument("--wait-gpu-idle", action="store_true")
    p.add_argument("--skip-idle-check", action="store_true")
    p.add_argument("--base-port", type=int, default=29561)
    args = p.parse_args()
    if not all(math.isfinite(t) and t > 0 for t in (args.startup_timeout, args.candidate_timeout)):
        p.error("watchdog timeouts must be finite and positive")
    return args


def main() -> None:
    args = parse_args()
    cfg = _load_cases_file(Path(args.cases))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "raw_results.csv"
    hb_path = out_dir / "heartbeat.json"
    only_set = {x.strip() for x in args.only_cases.split(",") if x.strip()}
    _validate_prefill_run(cfg, args.combine_dtype, csv_path, only_set)
    if not args.emit_only:
        expanded_all = expand_unified_cases(cfg, list(cfg["cases"]))
        selected_cases = [
            c for c in expanded_all
            if not only_set
            or c["name"] in only_set
            or c["name"].split("__", 1)[0] in only_set
        ]
        layouts_used = sorted({
            str(c.get("buffer_layout") or cfg.get("buffer_layout", "decode_phased"))
            for c in selected_cases
        }) or [str(cfg.get("buffer_layout", "decode_phased"))]
        for layout in layouts_used:
            create_runner(str(cfg["quant_mode"]), layout)
            assert_no_tactic_env_overrides(str(cfg["quant_mode"]), layout)
        if not args.skip_idle_check and selected_cases:
            max_ranks = max(int(c["num_ranks"]) for c in selected_cases)
            _check_gpus_idle(max_ranks, wait_idle=args.wait_gpu_idle, max_vram_mib=args.max_idle_vram_mib)

        for idx, case in enumerate(selected_cases):
            args.base_port += idx * 10
            _run_case_with_watchdog(case, cfg, csv_path, hb_path, args)

    if not args.skip_aggregate and csv_path.is_file():
        report_md = out_dir / "tune_report.md"
        partial_run = bool(only_set and not args.allow_partial_shared_overwrite)
        paths = aggregate_csv(
            csv_path=csv_path,
            config_root=Path(args.config_root),
            min_gain=args.min_gain,
            require_baseline=not args.allow_missing_baseline,
            report_path=report_md,
            partial_run=partial_run,
        )
        print(f"[driver] aggregated {len(paths)} JSON configs; report -> {report_md}", flush=True)


if __name__ == "__main__":
    main()
