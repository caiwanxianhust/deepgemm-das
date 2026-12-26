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
from typing import Any, Dict, List, Optional

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore

from aggregate_configs import aggregate_csv
from runners import create_runner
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


def _sample_gpu_util(target_ids: List[int]) -> Dict[int, float]:
    errors = []
    for tool, default, flags in (("rocm-smi", "/opt/dtk/bin/rocm-smi", ["--showuse"]),
                                 ("hy-smi", "/opt/hyhal/bin/hy-smi", [])):
        cmd = [shutil.which(tool) or default, *flags]
        try:
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=10)
            values = _parse_gpu_util(out)
            missing = sorted(set(target_ids) - values.keys())
            if not missing:
                return values
            errors.append(f"{tool}: no utilization for {missing}")
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            errors.append(f"{tool}: {exc}")
    raise RuntimeError("Cannot verify GPU idle state. Check SMI tools or explicitly pass "
                       "--skip-idle-check. " + ". ".join(errors))


def _check_gpus_idle(num_ranks: int, wait_idle: bool, max_util: float = 5.0) -> None:
    vis = os.environ.get("HIP_VISIBLE_DEVICES", "").strip()
    ids = vis.split(",")[:num_ranks] if vis else [str(i) for i in range(num_ranks)]
    if not all(i.strip().isdigit() for i in ids) or len(set(map(int, ids))) != num_ranks:
        raise RuntimeError(f"Expected {num_ranks} distinct device IDs in HIP_VISIBLE_DEVICES={vis!r}")
    target_ids = list(map(int, ids))
    deadline = time.monotonic() + 600.0
    while True:
        s1 = _sample_gpu_util(target_ids)
        time.sleep(2.0)
        s2 = _sample_gpu_util(target_ids)
        busy = [(i, max(s1[i], s2[i])) for i in target_ids if max(s1[i], s2[i]) > max_util]
        if not busy:
            return
        if not wait_idle or time.monotonic() >= deadline:
            raise RuntimeError(
                f"Target GPUs are not idle (util > {max_util}%): {busy}. "
                "Wait for idle GPUs, pass --wait-gpu-idle, or pass --skip-idle-check."
            )
        print(f"[driver] waiting for idle GPUs (busy={busy})...", flush=True)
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
        "buffer_layout": hb.get("buffer_layout", cfg.get("buffer_layout", "")),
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
            proc.wait(timeout=10)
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
        cmd: List[str] = [
            sys.executable,
            str(worker_py),
            "--case-name", str(case["name"]),
            "--quant-mode", str(cfg["quant_mode"]),
            "--buffer-layout", str(cfg.get("buffer_layout", "decode_phased")),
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MegaMoE offline tune supervisor")
    p.add_argument("--cases", required=True, help="Path to YAML/JSON cases file")
    p.add_argument("--output-dir", default="/tmp/mega_tune_out")
    p.add_argument(
        "--config-root",
        default=str(Path(__file__).resolve().parents[2] / "deepgemm" / "mega" / "configs"),
    )
    p.add_argument("--only-cases", default="", help="Comma-separated case names to run")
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

    if not args.emit_only:
        layout = cfg.get("buffer_layout", "decode_phased")
        create_runner(str(cfg["quant_mode"]), layout)
        assert_no_tactic_env_overrides(str(cfg["quant_mode"]), layout)
        only_set = {x.strip() for x in args.only_cases.split(",") if x.strip()}
        selected_cases = [
            c for c in cfg["cases"]
            if not only_set or c["name"] in only_set
        ]
        if not args.skip_idle_check and selected_cases:
            max_ranks = max(int(c["num_ranks"]) for c in selected_cases)
            _check_gpus_idle(max_ranks, wait_idle=args.wait_gpu_idle)

        for idx, case in enumerate(selected_cases):
            args.base_port += idx * 10
            _run_case_with_watchdog(case, cfg, csv_path, hb_path, args)

    if not args.skip_aggregate and csv_path.is_file():
        report_md = out_dir / "tune_report.md"
        paths = aggregate_csv(
            csv_path=csv_path,
            config_root=Path(args.config_root),
            min_gain=args.min_gain,
            require_baseline=not args.allow_missing_baseline,
            report_path=report_md,
        )
        print(f"[driver] aggregated {len(paths)} JSON configs; report -> {report_md}", flush=True)


if __name__ == "__main__":
    main()
