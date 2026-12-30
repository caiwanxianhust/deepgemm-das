#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Multi-GPU resident worker for MegaMoE offline kernel tuning.

Features:
  - Pluggable multi-precision MegaMoeRunner (zero deep_ep / rocshmem dependency)
  - Dynamic ground-truth baseline __cpp_heuristic__ (kernel_handle = -1) per bucket
  - Resident SymmBuffer + packed weights reused across all token buckets (L3)
  - L0 static hw-attr query (registers, spill bytes, max occupancy/CU, resolved defaults)
  - L1 successive halving (fast warm round 1 -> cold-L2 dual-dist alternating round 2)
  - Cold-L2 flush (pre-allocated 256MB buffer) + per-iter dist.barrier + per-iter cross-rank MAX median
  - Stage 2 true coordinate descent via _C.suggest_mega_moe_launch_axes (skipping Stage 1 default)
  - Fixed --resume state machine (merges cached Stage 1 scores before Stage 2)
  - Supports both single-node mp.spawn and multi-node torchrun (RANK/WORLD_SIZE/LOCAL_RANK)
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from runners import MegaMoeRunner, WFP4A8_PREFILL, WFP4A8_PREFILL_FORMATS, create_runner

if TYPE_CHECKING:
    import torch
    from deepgemm.mega.tune import MoeTactic

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from deepgemm.mega.tune.policy import WFP4A8_FUSED_PREPROCESS_MAX_TOKENS

CPP_HEURISTIC_ID = "__cpp_heuristic__"
NO_PRUNE_HELP = "Disable performance heuristics, retaining mandatory CTA residency checks."


def _sample_cv(samples: List[float]) -> float:
    """Return coefficient of variation (stdev / mean) for repeat latency samples."""
    if len(samples) < 2:
        return 0.0
    mean_v = statistics.mean(samples)
    if mean_v <= 0.0:
        return 0.0
    return statistics.stdev(samples) / mean_v


def _eval_distributed_accuracy(
    y: "torch.Tensor",
    ref: "torch.Tensor",
    min_cos_sim: float,
    max_rel_l2: Optional[float],
) -> Tuple[bool, float, float, float]:
    """Evaluate distributed accuracy (cos_sim, rel_l2, max_abs, finite) across all ranks."""
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    has_nan = bool(torch.isnan(y).any().item() or torch.isinf(y).any().item())
    if has_nan:
        cos_sim, rel_l2, max_abs = 0.0, float("inf"), float("inf")
    else:
        y_f = y.float()
        r_f = ref.float()
        cos_sim = float(F.cosine_similarity(y_f.reshape(1, -1), r_f.reshape(1, -1)).item())
        rel_l2 = float((y_f - r_f).norm().item() / max(r_f.norm().item(), 1e-12))
        max_abs = float((y_f - r_f).abs().max().item())

    acc_vec = torch.tensor(
        [cos_sim, -rel_l2, -max_abs, 0.0 if has_nan else 1.0], device="cuda"
    )
    dist.all_reduce(acc_vec, op=dist.ReduceOp.MIN)
    min_cos = float(acc_vec[0].item())
    worst_rel_l2 = float(-acc_vec[1].item())
    worst_abs = float(-acc_vec[2].item())
    any_nan = bool(acc_vec[3].item() < 0.5)
    rel_l2_bad = (max_rel_l2 is not None) and (worst_rel_l2 > max_rel_l2)
    passed = (not any_nan) and (min_cos >= min_cos_sim) and (not rel_l2_bad)
    return passed, min_cos, worst_rel_l2, worst_abs


@dataclass
class ValidCandidate:
    kernel_id: str
    tactic: Any
    min_cos: float
    rel_l2: float
    max_abs: float


def _file_sha256(path: Optional[str]) -> str:
    if not path:
        return "unknown"
    p = Path(path)
    if not p.is_file():
        return "unknown"
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_no_tactic_env_overrides(quant_mode: str, buffer_layout: str = "decode_phased") -> None:
    """Refuse to run offline tuning if tactic-overriding env vars are active."""
    from deepgemm.mega.tune.dispatcher import _LEGACY_OVERRIDE_ENVS

    bad = []
    for key in ("DG_MEGA_TACTIC", "DG_MEGA_CONFIG", *_LEGACY_OVERRIDE_ENVS.get(quant_mode, ())):
        if os.environ.get(key, "").strip() != "":
            bad.append(f"{key}={os.environ[key]!r}")
    if buffer_layout == WFP4A8_PREFILL:
        for key in ("W4A8_GRID", "W4A8_NDISP", "W4A8_WFP4A8_W8",
                    "W4A8_L1_PREPULL_EXPERTS", "W4A8_L1_PULL_SMS"):
            if os.environ.get(key, ""):
                bad.append(f"{key}={os.environ[key]!r}")
        for key in ("W4A8_L1_NGROUP", "DG_EXPERIMENT_WFP4A8_PACKED8", "W4A8_LOCAL_CONTROL_CACHED"):
            if os.environ.get(key, "1") != "1":
                bad.append(f"{key}={os.environ[key]!r}")
    if bad:
        raise RuntimeError(
            "Unset tactic-override environment variables before offline tuning "
            f"(they would override all benchmark candidates and pollute CSV): {', '.join(bad)}"
        )


BASE_CSV_FIELDS = [
    "case_name",
    "arch",
    "num_cus",
    "quant_mode",
    "transport",
    "weight_layout",
    "buffer_layout",
    "num_experts",
    "num_ranks",
    "num_topk",
    "hidden",
    "intermediate_hidden",
    "tokens",
    "expected_tokens_per_expert",
    "kernel_id",
    "launch_json",
    "stage",
    "status",
    "cos_sim",
    "rel_l2",
    "max_abs",
    "med_balanced_ms",
    "med_skew_ms",
    "score_ms",
    "num_regs",
    "spill_bytes",
    "max_occ_per_cu",
]
PREFILL_FIELDS = ("capacity", "input_bucket", "return_format", "l1_ngroup")
DIAG_FIELDS = ("bal_cv", "skew_cv", "includes_preprocess")
LEGACY_PREFILL_CSV_FIELDS = [*BASE_CSV_FIELDS, *PREFILL_FIELDS]
CSV_FIELDS = [*BASE_CSV_FIELDS, *PREFILL_FIELDS, *DIAG_FIELDS]


def _make_routing_inputs(
    tokens: int,
    hidden: int,
    num_experts: int,
    num_topk: int,
    rank: int,
    dist_mode: str,
    seed_base: int,
    world_size: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import torch

    eff_tokens = 0 if (dist_mode == "skew_rank_imbalance" and world_size > 1 and rank == world_size - 1) else tokens
    g = torch.Generator(device="cuda").manual_seed(seed_base + tokens * 31 + rank)
    x_bf16 = (torch.randn((eff_tokens, hidden), generator=g, device="cuda", dtype=torch.float32) * 0.2).to(torch.bfloat16)
    logits = torch.randn((eff_tokens, num_experts), generator=g, device="cuda", dtype=torch.float32)
    if dist_mode == "skew_hot_expert":
        hot_experts = [0, 1, max(2, num_experts // 4), max(3, num_experts // 2)]
        for he in hot_experts:
            logits[:, he % num_experts] += 2.2
    if eff_tokens == 0:
        topk_idx = torch.empty((0, num_topk), device="cuda", dtype=torch.int64)
        topk_weights = torch.empty((0, num_topk), device="cuda", dtype=torch.float32)
        return x_bf16, topk_idx, topk_weights
    scores, topk_idx = torch.topk(logits, num_topk, dim=-1)
    topk_weights = torch.softmax(scores, dim=-1).to(torch.float32)
    return x_bf16, topk_idx.to(torch.int64), topk_weights


def _common_candidates(active: List[str], world_size: int) -> List[str]:
    """All ranks must launch the same sequence, even when local resources differ."""
    if world_size == 1:
        return active
    import torch.distributed as dist

    by_rank = [None] * world_size
    dist.all_gather_object(by_rank, active)
    return sorted(set(active).intersection(*by_rank))


def _check_imbalance_output(y: torch.Tensor, tokens: int, kernel_id: str) -> None:
    import torch
    import torch.distributed as dist

    # Empty ranks contribute zero and still participate in the collective.
    failed = (~torch.isfinite(y).all()).to(torch.int32)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    if failed.item():
        raise RuntimeError(f"skew_rank_imbalance check failed (NaN/Inf) for T={tokens} kernel={kernel_id}")


def _prune_by_spill_bytes(
    active_cands: List[str],
    valid_metas: Dict[str, Any],
    hw_attrs: Dict[str, Dict[str, int]],
    max_spill_bytes: int = 128,
) -> Tuple[List[str], List[Tuple[str, int]]]:
    """L0 spill pruning: drop candidates with spill_bytes > max_spill_bytes when
    a zero-spill candidate exists in the same schedule."""
    sched_has_zero_spill: Dict[str, bool] = {}
    for kid in active_cands:
        sched = str(valid_metas[kid].get("schedule", kid.split(".")[0]))
        if int(hw_attrs.get(kid, {}).get("spill_bytes", 0)) == 0:
            sched_has_zero_spill[sched] = True
    kept: List[str] = []
    pruned: List[Tuple[str, int]] = []
    for kid in active_cands:
        sched = str(valid_metas[kid].get("schedule", kid.split(".")[0]))
        spill = int(hw_attrs.get(kid, {}).get("spill_bytes", 0))
        if sched_has_zero_spill.get(sched, False) and spill > max_spill_bytes:
            pruned.append((kid, spill))
            continue
        kept.append(kid)
    return kept, pruned


def _select_log_anchor_indices(tokens_list: List[int], ratio: float = 4.0) -> List[int]:
    """L2 adaptive anchor selector: pick sparse log-spaced indices including both endpoints."""
    n = len(tokens_list)
    if n <= 2:
        return list(range(n))
    anchors = [0]
    last_t = max(1, tokens_list[0])
    for i in range(1, n - 1):
        if float(tokens_list[i]) >= float(last_t) * ratio:
            anchors.append(i)
            last_t = max(1, tokens_list[i])
    if anchors[-1] != n - 1:
        anchors.append(n - 1)
    return anchors


def _git_sha(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-c", f"safe.directory={repo_root}", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
        ).decode("utf-8").strip()
    except Exception:
        return "unknown"


def _meta_path_for_csv(csv_path: Path) -> Path:
    return csv_path.with_suffix(".meta.json")


def _validate_or_write_run_meta(
    csv_path: Path,
    run_meta: Dict[str, Any],
    resume: bool,
    force_resume: bool,
    rank: int,
    case_name: Optional[str] = None,
    case_meta: Optional[Dict[str, Any]] = None,
) -> None:
    meta_path = _meta_path_for_csv(csv_path)
    cases = {}
    csv_has_data = csv_path.is_file() and csv_path.stat().st_size > 0
    if csv_has_data:
        action = "--resume" if resume else "appending to existing CSV"
        # --force-resume can waive provenance checks, but changing the CSV
        # column layout mid-file would silently lose the Prefill context.
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            existing_header = next(csv.reader(f), None)
        valid_headers = (CSV_FIELDS, LEGACY_PREFILL_CSV_FIELDS, BASE_CSV_FIELDS)
        if case_name is None and "buffer_layout" in run_meta:
            allowed = (
                (CSV_FIELDS, LEGACY_PREFILL_CSV_FIELDS)
                if run_meta["buffer_layout"] == WFP4A8_PREFILL
                else (BASE_CSV_FIELDS,)
            )
            if existing_header not in allowed:
                raise RuntimeError(f"Incompatible CSV header in {csv_path}. Use a separate output file.")
        elif existing_header == BASE_CSV_FIELDS and run_meta.get("buffer_layout") == WFP4A8_PREFILL:
            raise RuntimeError(f"Incompatible CSV header in {csv_path}. Use a separate output file.")
        elif existing_header not in valid_headers:
            raise RuntimeError(f"Incompatible CSV header in {csv_path}. Use a separate output file.")
        if not meta_path.is_file():
            if not force_resume:
                raise RuntimeError(
                    f"Refusing {action} on {csv_path}: missing sidecar metadata {meta_path}. "
                    "Legacy or potentially tainted CSV cannot be verified against current "
                    "build/hardware/timing settings. Start a fresh output file or pass --force-resume."
                )
        else:
            existing = json.loads(meta_path.read_text(encoding="utf-8"))
            mismatches = []
            cases = existing.get("prefill_cases", {})
            if case_name in cases and cases[case_name] != case_meta:
                mismatches.append(f"prefill contract changed for case {case_name!r}")
            # Unified WFP4A8 runs append both decode_phased and wfp4a8_prefill cases to one CSV;
            # buffer_layout/compiled_spec_hashes/check_rank_imbalance are tracked per case in prefill_cases.
            per_case_keys = {"buffer_layout", "compiled_spec_hashes", "check_rank_imbalance"}
            for key, expected_val in run_meta.items():
                if case_name is not None and key in per_case_keys:
                    continue
                actual_val = existing.get(key, False if key == "check_rank_imbalance" else None)
                if actual_val != expected_val:
                    mismatches.append(f"{key}: existing={actual_val!r} != current={expected_val!r}")
            if mismatches and not force_resume:
                raise RuntimeError(
                    f"Refusing {action} on {csv_path}: run metadata mismatch in {meta_path}: "
                    + "; ".join(mismatches)
                    + ". Use a new output file or pass --force-resume."
                )
    # A driver invocation can append several capacities to the same CSV.
    # Keep the shared provenance strict and isolate per-case bucket/spec hashes.
    if rank == 0 and (not csv_has_data or force_resume or case_name is not None):
        if case_name is not None:
            cases[case_name] = case_meta
            if meta_path.is_file() and csv_has_data and not force_resume:
                # Preserve existing top-level provenance; only update per-case entries.
                base_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                base_meta["prefill_cases"] = cases
                run_meta = base_meta
            else:
                run_meta = dict(run_meta, prefill_cases=cases)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = meta_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(run_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(meta_path)


def _row_matches_context(row: Dict[str, Any], expected_ctx: Optional[Dict[str, Any]]) -> bool:
    if not expected_ctx:
        return True
    for k, v in expected_ctx.items():
        if str(row.get(k, "")).strip() != str(v).strip():
            return False
    return True


def _load_resume_state(
    csv_path: Path,
    expected_ctx: Optional[Dict[str, Any]] = None,
) -> Tuple[
    set,
    Dict[Tuple[str, int], Dict[str, float]],
    Dict[Tuple[str, int], Dict[Tuple[str, str], float]],
]:
    """Return (completed_keys, cached_stage1_scores, cached_stage2_scores).

    Only rows whose hardware/contract/shape columns exactly match ``expected_ctx``
    are accepted, preventing stale results from different CU counts, shapes, or
    quantization modes from being reused under the same case_name.
    """
    done = set()
    stage1_scores: Dict[Tuple[str, int], Dict[str, float]] = {}
    stage2_scores: Dict[Tuple[str, int], Dict[Tuple[str, str], float]] = {}
    if not csv_path.is_file():
        return done, stage1_scores, stage2_scores
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if not _row_matches_context(row, expected_ctx):
                continue
            cname = row["case_name"]
            tok = int(row["tokens"])
            kid = row["kernel_id"]
            ljson = row["launch_json"]
            done.add((cname, tok, kid, ljson))
            if row.get("status") == "OK" and row.get("score_ms"):
                if str(row.get("stage")) == "1":
                    stage1_scores.setdefault((cname, tok), {})[kid] = float(row["score_ms"])
                elif str(row.get("stage")) == "2":
                    stage2_scores.setdefault((cname, tok), {})[(kid, ljson)] = float(row["score_ms"])
            elif row.get("buffer_layout") == WFP4A8_PREFILL:
                if ljson == "{}":
                    stage1_scores.get((cname, tok), {}).pop(kid, None)
                else:
                    stage2_scores.get((cname, tok), {}).pop((kid, ljson), None)
    return done, stage1_scores, stage2_scores


def _append_csv_row(csv_path: Path, row: Dict[str, Any]) -> None:
    write_header = not csv_path.is_file() or csv_path.stat().st_size == 0
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = CSV_FIELDS
    if not write_header:
        with csv_path.open("r", encoding="utf-8", newline="") as rf:
            existing_header = next(csv.reader(rf), None)
        if existing_header in (BASE_CSV_FIELDS, LEGACY_PREFILL_CSV_FIELDS, CSV_FIELDS):
            fields = existing_header
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def _write_heartbeat(hb_path: Optional[Path], payload: Dict[str, Any]) -> None:
    if hb_path is None:
        return
    hb_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = hb_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(hb_path)


def _check_rank_imbalance(
    runner: MegaMoeRunner, megamoe: Any, y: torch.Tensor, packed_weights: Any,
    sym_buf: Any, clamp: float, tactic: MoeTactic, inputs: Tuple[Any, ...],
    hb_path: Optional[Path], heartbeat: Dict[str, Any],
) -> bool:
    """Check finite outputs across all ranks, including an empty last rank."""
    import torch
    import torch.distributed as dist

    _write_heartbeat(hb_path, dict(heartbeat, stage="rank_imbalance", start_ts=time.time()))
    n = int(inputs[0].shape[0])
    want_fused = (
        tactic is not None
        and isinstance(getattr(tactic, "launch", None), dict)
        and int(tactic.launch.get("fused_preprocess", 0)) == 1
    )
    if want_fused:
        runner.launch(megamoe, y[:n], packed_weights, sym_buf, clamp, tactic, inputs=inputs)
    else:
        runner.preprocess(megamoe, *inputs, sym_buf, n)
        torch.cuda.synchronize()
        dist.barrier()
        runner.launch(megamoe, y[:n], packed_weights, sym_buf, clamp, tactic)
    finite = torch.isfinite(y[:n]).all().int()
    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    passed = bool(finite.item())
    if hb_path is not None:
        hb_path.unlink(missing_ok=True)
    return passed


def _time_candidate_hip_graph(
    runner: MegaMoeRunner,
    y: torch.Tensor,
    packed_weights: Any,
    sym_buf: Any,
    tactic: Optional[MoeTactic],
    warmup: int,
    iters: int,
    clamp: float,
    cache_mode: str,
    l2_flush_buf: Optional[torch.Tensor],
    inputs: Optional[Tuple[Any, ...]] = None,
    include_preprocess: bool = False,
) -> float:
    """Capture single fused kernel call in HIP Graph and return cross-rank MAX latency (ms).

    - cache_mode == 'cold': per-iter L2 flush + dist.barrier + per-iter hipEvent +
      per-iter cross-rank MAX -> median across iters (matches test_mega_moe_fp8.py).
    - cache_mode == 'warm': batched graph replay for fast L1 coarse screening.
    """
    import torch
    import torch.distributed as dist

    import deepgemm.mega as megamoe

    is_fused = (
        inputs is not None
        and tactic is not None
        and isinstance(getattr(tactic, "launch", None), dict)
        and tactic.launch.get("fused_preprocess") == 1
    )

    def _run_once():
        if is_fused:
            runner.launch(megamoe, y, packed_weights, sym_buf, clamp, tactic, inputs=inputs)
        else:
            if include_preprocess and inputs is not None:
                runner.preprocess(megamoe, inputs[0], inputs[1], inputs[2], sym_buf, int(inputs[0].shape[0]))
            runner.launch(megamoe, y, packed_weights, sym_buf, clamp, tactic)

    for _ in range(max(2, warmup)):
        _run_once()
    torch.cuda.synchronize()
    dist.barrier()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _run_once()
    torch.cuda.synchronize()
    dist.barrier()

    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    dist.barrier()

    if cache_mode == "warm":
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            g.replay()
        end.record()
        torch.cuda.synchronize()
        local_ms = float(start.elapsed_time(end)) / float(iters)
        t_ms = torch.tensor([local_ms], device="cuda", dtype=torch.float32)
        dist.all_reduce(t_ms, op=dist.ReduceOp.MAX)
        return float(t_ms.item())

    # Cold-L2 synchronized per-iteration measurement
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        if l2_flush_buf is not None:
            l2_flush_buf.zero_()
        torch.cuda.synchronize()
        dist.barrier()
        starts[i].record()
        g.replay()
        ends[i].record()
    torch.cuda.synchronize()

    local_times = torch.tensor(
        [float(s.elapsed_time(e)) for s, e in zip(starts, ends)],
        device="cuda",
        dtype=torch.float32,
    )
    dist.all_reduce(local_times, op=dist.ReduceOp.MAX)
    return float(statistics.median(local_times.cpu().tolist()))


def _canonical_launch_json(launch_dict: Dict[str, Any]) -> str:
    return json.dumps(launch_dict, sort_keys=True, separators=(",", ":"))


def _aligned_capacity(tokens: List[int], requested: Optional[int]) -> int:
    if not tokens or min(tokens) <= 0:
        raise ValueError("Provide positive token counts for offline tuning")
    capacity = max(tokens) if requested is None else requested
    aligned = ((capacity + 63) // 64) * 64
    if max(tokens) > aligned:
        raise ValueError(f"T={max(tokens)} exceeds aligned capacity={aligned}")
    return aligned


def _prefill_context(sym_buf: Any, capacity: int) -> Dict[str, Any]:
    # input_bucket labels the buffer in CSV/JSON. Both K8 variants can
    # compete for the same buffer, regardless of the default implementation.
    bucket = sym_buf._wfp4a8_bucket
    layout = sym_buf._wfp4a8_layout
    dispatcher = sym_buf.dispatcher
    if sym_buf.num_max_tokens_per_rank != capacity or not bucket or dispatcher is None:
        raise RuntimeError(f"No tunable WFP4A8 Prefill specialization for capacity={capacity}, layout={layout}")
    if dispatcher.contract.buffer_layout != WFP4A8_PREFILL or not dispatcher.valid_metas:
        raise RuntimeError(f"No prefill kernels for capacity={capacity}, input_bucket={bucket}")
    fmt = dispatcher.return_format
    for kid, meta in dispatcher.valid_metas.items():
        if meta["input_layout"] != layout or meta["return_format"] != fmt:
            raise RuntimeError(f"Incompatible prefill kernel {kid} for layout={layout}, return_format={fmt}")
    return dict(capacity=capacity, input_bucket=bucket, return_format=fmt, l1_ngroup=1)


def _normalize_launch(cfg: Dict[str, int], defaults: Dict[str, int]) -> Dict[str, int]:
    """Drop default axes without losing explicit E/P zeros or half a pair."""
    result = {key: v for key, v in cfg.items() if v != defaults.get(key)}
    pair = ("prepull_experts", "pull_ctas")
    if any(key in result for key in pair):
        result.update({key: cfg[key] for key in pair if key in cfg})
    return result


def _worker_main(rank: int, world_size: int, local_rank: int, args: argparse.Namespace) -> None:
    runner = create_runner(args.quant_mode, args.buffer_layout)

    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    import deepgemm.mega as megamoe
    from deepgemm.mega import _C
    from deepgemm.mega.tune import MoeTactic, detect_device_arch_and_cus

    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(args.port))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    else:
        torch.cuda.set_device(local_rank)

    try:
        assert_no_tactic_env_overrides(args.quant_mode, args.buffer_layout)
        prefill = args.buffer_layout == WFP4A8_PREFILL
        if prefill:
            os.environ["W4A8_L1_NGROUP"] = "1"
        cmeta = runner.contract_meta(args.transport)
        min_cos_sim = args.min_cos_sim if args.min_cos_sim > 0 else runner.default_min_cos_sim
        max_rel_l2 = args.max_rel_l2 if args.max_rel_l2 > 0 else getattr(runner, "default_max_rel_l2", None)

        arch, num_cus = detect_device_arch_and_cus()
        H = args.hidden
        IH = args.intermediate_hidden
        E = args.num_experts
        topk = args.num_topk
        epr = E // world_size
        tokens_list = [int(x) for x in args.tokens.split(",") if x.strip()]
        cap = _aligned_capacity(tokens_list, args.capacity) if prefill else max(64, max(tokens_list))
        clamp = 10.0

        csv_path = Path(args.output_csv)
        hb_path = Path(args.heartbeat_file) if args.heartbeat_file else None
        # Pre-allocate reusable 256MB L2 flush buffer once per rank (zero hipMalloc during timing).
        l2_flush_buf = (
            torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")
            if args.cache_mode == "cold"
            else None
        )

        # L3: Resident SymmBuffer + packed weights reused across all token buckets.
        prefill_args = {"combine_dtype": args.combine_dtype or "fp8"} if prefill else {}
        sym_buf = runner.build_symm_buffer(
            megamoe, dist.group.WORLD, E, cap, topk, H, IH, args.transport, **prefill_args
        )
        dispatcher = sym_buf.dispatcher
        if prefill:
            cmeta.update(_prefill_context(sym_buf, cap))
            if cmeta["return_format"] != prefill_args["combine_dtype"]:
                raise RuntimeError("Prefill dispatcher did not select the requested return format")
        if dispatcher is None:
            raise RuntimeError(f"SymmBuffer.dispatcher not initialized for {args.quant_mode}")

        resume_ctx = {
            "arch": arch,
            "num_cus": num_cus,
            **cmeta,
            "num_experts": E,
            "num_ranks": world_size,
            "num_topk": topk,
            "hidden": H,
            "intermediate_hidden": IH,
        }
        hb_ctx = {
            "arch": arch,
            "num_cus": num_cus,
            **cmeta,
        }

        compiled_spec_hashes = sorted(
            int(m.get("spec_hash", 0)) for m in dispatcher.valid_metas.values()
        )
        run_meta = {
            "git_sha": _git_sha(_REPO_ROOT),
            "extension_sha256": _file_sha256(getattr(_C, "__file__", None)),
            "arch": arch,
            "num_cus": num_cus,
            "quant_mode": args.quant_mode,
            "transport": args.transport,
            "weight_layout": cmeta["weight_layout"],
            "buffer_layout": cmeta["buffer_layout"],
            "cache_mode": args.cache_mode,
            "warmup": int(args.warmup),
            "iters": int(args.iters),
            "repeats": int(args.repeats),
            "min_cos_sim": round(float(min_cos_sim), 6),
            "max_rel_l2": round(float(max_rel_l2), 6) if max_rel_l2 is not None else None,
            "gemm_only": bool(args.gemm_only),
            "tactic_env_clean": True,
        }
        run_meta["check_rank_imbalance"] = bool(args.check_rank_imbalance)
        case_meta = dict(resume_ctx, compiled_spec_hashes=compiled_spec_hashes)
        if prefill:
            # Store non-CSV fields in the sidecar only. Every resume_ctx
            # entry must still match a column in the shared result file.
            case_meta.update(input_layout=sym_buf._wfp4a8_layout,
                             kernel_ids=sorted(dispatcher.valid_metas),
                             check_rank_imbalance=bool(args.check_rank_imbalance))
        else:
            run_meta["compiled_spec_hashes"] = compiled_spec_hashes
        _validate_or_write_run_meta(
            csv_path=csv_path,
            run_meta=run_meta,
            resume=bool(args.resume),
            force_resume=bool(args.force_resume),
            rank=rank,
            case_name=args.case_name,
            case_meta=case_meta,
        )
        dist.barrier()

        completed, cached_stage1, cached_stage2 = (
            _load_resume_state(csv_path, expected_ctx=resume_ctx) if args.resume else (set(), {}, {})
        )

        raw_weights, packed_weights = runner.alloc_and_pack_weights(megamoe, epr, H, IH, rank)

        # L0: Static hardware attribute query for all compiled candidates.
        cand_ids = sorted(dispatcher.valid_metas.keys())
        hw_attrs: Dict[str, Dict[str, int]] = {}
        active_cands: List[str] = []
        query_kwargs = {"capacity": cap} if prefill else {}
        for kid in cand_ids:
            meta = dispatcher.valid_metas[kid]
            attr = _C.query_mega_moe_kernel_hw_attrs(
                int(meta["handle"]), num_cus, tokens_list[0] if prefill else 16, epr, **query_kwargs
            )
            hw_attrs[kid] = {
                "num_regs": int(attr.get("num_regs", 0)),
                "spill_bytes": int(attr.get("spill_bytes", 0)),
                "max_occ_per_cu": int(attr.get("max_occ_per_cu", 0)),
                "resolved_grid": int(attr.get("resolved_grid", 0)),
                "resolved_ndisp": int(attr.get("resolved_ndisp", 0)),
            }
            # BM64 dispatch does not need all grid CTAs to reside concurrently.
            # A persistent decode grid with global barriers must fit concurrently, even with --no-prune.
            required_occ = 1 if prefill else int(meta["ctas_per_cu"])
            occ = hw_attrs[kid]["max_occ_per_cu"]
            if occ < required_occ and (prefill or occ > 0):
                print(
                    f"[rank {rank} residency] skip {kid}: max_occ_per_cu={occ} "
                    f"< required occupancy={required_occ}",
                    flush=True,
                )
                continue
            active_cands.append(kid)

        if prefill and not active_cands:
            raise RuntimeError(f"No resident prefill kernel for capacity={cap}")
        if not args.no_prune:
            active_cands, spill_pruned = _prune_by_spill_bytes(active_cands, dispatcher.valid_metas, hw_attrs, 128)
            if rank == 0:
                for kid, spill in spill_pruned:
                    print(
                        f"[L0 prune spill] {kid}: spill_bytes={spill} > 128B (zero-spill peer exists)",
                        flush=True,
                    )

        active_cands = _common_candidates(active_cands, world_size)
        hw_attrs[CPP_HEURISTIC_ID] = {
            "num_regs": 0,
            "spill_bytes": 0,
            "max_occ_per_cu": 0,
            "resolved_grid": 0,
            "resolved_ndisp": 0,
        }

        if rank == 0:
            print(
                f"[mega_tune] case={args.case_name} mode={args.quant_mode} cache={args.cache_mode} "
                f"arch={arch} cus={num_cus} E={E} EP={world_size} TK={topk} H={H} IH={IH} "
                f"capacity={cap} layout={args.buffer_layout} candidates={len(active_cands)} (+1 __cpp_heuristic__)",
                flush=True,
            )

        def _eval_token_bucket(T: int, candidate_subset: Optional[List[str]] = None) -> Optional[Tuple[str, str]]:
            if rank == 0:
                _write_heartbeat(hb_path, {"case_name": args.case_name, "stage": "prepare",
                                           "tokens": T, "start_ts": time.time()})
            expected_tpe = round(float(T * world_size * topk) / float(E), 6)

            # L0 tile utilization gate (optional, overridable via --no-prune).
            if candidate_subset is not None:
                filtered_sub = [k for k in candidate_subset if k in active_cands]
                base_cands = filtered_sub if filtered_sub else active_cands
            else:
                base_cands = active_cands
            bucket_cands: List[str] = []
            for kid in base_cands:
                bm = int(dispatcher.valid_metas[kid]["bm"])
                if not args.no_prune and candidate_subset is None:
                    if expected_tpe <= 8.0 and bm >= 128 and any(
                        int(dispatcher.valid_metas[c]["bm"]) <= 64 for c in active_cands
                    ):
                        continue
                    if expected_tpe >= 128.0 and bm <= 16 and any(
                        int(dispatcher.valid_metas[c]["bm"]) >= 64 for c in active_cands
                    ):
                        continue
                bucket_cands.append(kid)

            # Always include dynamic C++ heuristic baseline as candidate #0.
            stage1_targets = [CPP_HEURISTIC_ID] + bucket_cands
            pending_stage1 = [
                kid for kid in stage1_targets
                if (args.case_name, T, kid, "{}") not in completed
            ]

            # Prepare balanced + skew inputs once per token bucket (needed for Stage 1 or Stage 2).
            x_bal, idx_bal, wt_bal = _make_routing_inputs(T, H, E, topk, rank, "balanced", 10000)
            x_skw, idx_skw, wt_skw = _make_routing_inputs(T, H, E, topk, rank, "skew_hot_expert", 20000)
            y = torch.empty((T, H), device="cuda", dtype=torch.bfloat16)

            # Check each Prefill candidate before recording OK. The skew
            # and hysteresis gates can pick a different winner at aggregation.
            imbalance_inputs = None

            def _imbalance_ok(kid: str, ljson: str, tactic: MoeTactic) -> bool:
                nonlocal imbalance_inputs
                if not args.check_rank_imbalance or world_size <= 1:
                    return True
                if imbalance_inputs is None:
                    imbalance_inputs = _make_routing_inputs(
                        T, H, E, topk, rank, "skew_rank_imbalance", 30000, world_size=world_size
                    )
                point = dict(resume_ctx, case_name=args.case_name, tokens=T, kernel_id=kid, launch_json=ljson)
                # Unwritten rows must not inherit finite data from the timed launch.
                y.fill_(float("nan"))
                passed = _check_rank_imbalance(
                    runner, megamoe, y, packed_weights, sym_buf, clamp, tactic, imbalance_inputs,
                    hb_path if rank == 0 else None, point,
                )
                if not passed and rank == 0:
                    _append_csv_row(csv_path, dict(
                        point, expected_tokens_per_expert=expected_tpe, stage=1 if ljson == "{}" else 2,
                        status="INVALID_IMBALANCE",
                    ))
                    print(f"  [T={T}] {kid} {ljson}: INVALID_IMBALANCE", flush=True)
                return passed

            # Resume must not reintroduce a kernel excluded by another rank.
            stage1_scores = {k: v for k, v in cached_stage1.get((args.case_name, T), {}).items()
                             if k in stage1_targets}
            stage2_scores = {k: v for k, v in cached_stage2.get((args.case_name, T), {}).items()
                             if k[0] in bucket_cands}
            ref_bal: Optional[torch.Tensor] = None

            if pending_stage1:
                ref_bal = runner.compute_reference(
                    x_bal, idx_bal, wt_bal, raw_weights, rank, world_size, E, clamp
                )

                # Correctness gate on balanced input for each pending Stage 1 candidate.
                runner.preprocess(megamoe, x_bal, idx_bal, wt_bal, sym_buf, T)
                torch.cuda.synchronize()
                dist.barrier()

                valid_stage1: List[ValidCandidate] = []
                for kid in pending_stage1:
                    if rank == 0:
                        _write_heartbeat(hb_path, {
                            **hb_ctx,
                            "case_name": args.case_name,
                            "tokens": T,
                            "kernel_id": kid,
                            "launch_json": "{}",
                            "stage": "stage1_acc",
                            "start_ts": time.time(),
                        })
                    tactic = (
                        MoeTactic(kernel_id="", kernel_handle=-1, source="cpp_heuristic")
                        if kid == CPP_HEURISTIC_ID
                        else dispatcher.make_tactic(kid, {}, source="tune")
                    )
                    y.zero_()
                    runner.launch(megamoe, y, packed_weights, sym_buf, clamp, tactic)
                    torch.cuda.synchronize()
                    dist.barrier()

                    passed, min_cos, worst_rel_l2, worst_abs = _eval_distributed_accuracy(
                        y, ref_bal, min_cos_sim, max_rel_l2
                    )

                    if not passed:
                        if rank == 0:
                            _append_csv_row(csv_path, {
                                "case_name": args.case_name,
                                "arch": arch,
                                "num_cus": num_cus,
                                **cmeta,
                                "num_experts": E,
                                "num_ranks": world_size,
                                "num_topk": topk,
                                "hidden": H,
                                "intermediate_hidden": IH,
                                "tokens": T,
                                "expected_tokens_per_expert": expected_tpe,
                                "kernel_id": kid,
                                "launch_json": "{}",
                                "stage": 1,
                                "status": "INVALID_ACC",
                                "cos_sim": round(min_cos, 6),
                                "rel_l2": round(worst_rel_l2, 6) if math.isfinite(worst_rel_l2) else "inf",
                                "max_abs": round(worst_abs, 6) if math.isfinite(worst_abs) else "inf",
                                "med_balanced_ms": "",
                                "med_skew_ms": "",
                                "score_ms": "",
                                "num_regs": hw_attrs[kid]["num_regs"],
                                "spill_bytes": hw_attrs[kid]["spill_bytes"],
                                "max_occ_per_cu": hw_attrs[kid]["max_occ_per_cu"],
                            })
                        continue
                    valid_stage1.append(ValidCandidate(kid, tactic, min_cos, worst_rel_l2, worst_abs))

                # L1 Round 1 (Successive Halving) when candidate pool is large (>5 including heuristic).
                survivors: List[ValidCandidate] = valid_stage1
                if not args.no_prune and len(valid_stage1) > 5:
                    quick_ms: Dict[str, float] = {}
                    for cand in valid_stage1:
                        kid, tactic = cand.kernel_id, cand.tactic
                        if rank == 0:
                            _write_heartbeat(hb_path, {
                                **hb_ctx,
                                "case_name": args.case_name,
                                "tokens": T,
                                "kernel_id": kid,
                                "launch_json": "{}",
                                "stage": "stage1_l1_quick",
                                "start_ts": time.time(),
                            })
                        use_e2e_pre = (
                            args.quant_mode == "wfp4a8"
                            and args.buffer_layout == "decode_phased"
                            and T <= WFP4A8_FUSED_PREPROCESS_MAX_TOKENS
                        )
                        quick_ms[kid] = _time_candidate_hip_graph(
                            runner, y, packed_weights, sym_buf, tactic,
                            warmup=2, iters=6, clamp=clamp,
                            cache_mode="warm", l2_flush_buf=None,
                            inputs=(x_bal, idx_bal, wt_bal) if use_e2e_pre else None,
                            include_preprocess=use_e2e_pre,
                        )
                    best_q = min(quick_ms.values())
                    kept_kids = {
                        kid for kid, ms in quick_ms.items()
                        if kid == CPP_HEURISTIC_ID or ms <= best_q * 1.15
                    }
                    # Keep at least top-4 compiled candidates plus __cpp_heuristic__
                    top4 = [
                        k for k, _ in sorted(
                            ((k, v) for k, v in quick_ms.items() if k != CPP_HEURISTIC_ID),
                            key=lambda kv: kv[1],
                        )[:4]
                    ]
                    kept_kids.update(top4)
                    survivors = [cand for cand in valid_stage1 if cand.kernel_id in kept_kids]

                if survivors:
                    bal_samples: Dict[str, List[float]] = {cand.kernel_id: [] for cand in survivors}
                    skw_samples: Dict[str, List[float]] = {cand.kernel_id: [] for cand in survivors}

                    for dist_name, x_in, idx_in, wt_in, sample_map in (
                        ("balanced", x_bal, idx_bal, wt_bal, bal_samples),
                        ("skew_hot_expert", x_skw, idx_skw, wt_skw, skw_samples),
                    ):
                        runner.preprocess(megamoe, x_in, idx_in, wt_in, sym_buf, T)
                        torch.cuda.synchronize()
                        dist.barrier()

                        for rep in range(args.repeats):
                            order = survivors if (rep % 2 == 0) else list(reversed(survivors))
                            for cand in order:
                                kid, tactic = cand.kernel_id, cand.tactic
                                if rank == 0:
                                    _write_heartbeat(hb_path, {
                                        **hb_ctx,
                                        "case_name": args.case_name,
                                        "tokens": T,
                                        "kernel_id": kid,
                                        "launch_json": "{}",
                                        "stage": f"stage1_{dist_name}_rep{rep}",
                                        "start_ts": time.time(),
                                    })
                                use_e2e_pre = (
                                    args.quant_mode == "wfp4a8"
                                    and args.buffer_layout == "decode_phased"
                                    and T <= WFP4A8_FUSED_PREPROCESS_MAX_TOKENS
                                )
                                ms = _time_candidate_hip_graph(
                                    runner, y, packed_weights, sym_buf, tactic,
                                    warmup=args.warmup, iters=args.iters, clamp=clamp,
                                    cache_mode=args.cache_mode, l2_flush_buf=l2_flush_buf,
                                    inputs=(x_in, idx_in, wt_in) if use_e2e_pre else None,
                                    include_preprocess=use_e2e_pre,
                                )
                                sample_map[kid].append(ms)

                    s1_e2e_pre = (
                        args.quant_mode == "wfp4a8"
                        and args.buffer_layout == "decode_phased"
                        and T <= WFP4A8_FUSED_PREPROCESS_MAX_TOKENS
                    )
                    for cand in survivors:
                        kid = cand.kernel_id
                        min_cos, worst_rel_l2, worst_abs = cand.min_cos, cand.rel_l2, cand.max_abs
                        med_bal = statistics.median(bal_samples[kid])
                        med_skw = statistics.median(skw_samples[kid])
                        bal_cv = _sample_cv(bal_samples[kid])
                        skw_cv = _sample_cv(skw_samples[kid])
                        score = 0.6 * med_bal + 0.4 * med_skw
                        completed.add((args.case_name, T, kid, "{}"))
                        if prefill and not _imbalance_ok(kid, "{}", cand.tactic):
                            continue
                        stage1_scores[kid] = score
                        if rank == 0:
                            _append_csv_row(csv_path, {
                                "case_name": args.case_name,
                                "arch": arch,
                                "num_cus": num_cus,
                                **cmeta,
                                "num_experts": E,
                                "num_ranks": world_size,
                                "num_topk": topk,
                                "hidden": H,
                                "intermediate_hidden": IH,
                                "tokens": T,
                                "expected_tokens_per_expert": expected_tpe,
                                "kernel_id": kid,
                                "launch_json": "{}",
                                "stage": 1,
                                "status": "OK",
                                "cos_sim": round(min_cos, 6),
                                "rel_l2": round(worst_rel_l2, 6),
                                "max_abs": round(worst_abs, 6),
                                "med_balanced_ms": round(med_bal, 6),
                                "med_skew_ms": round(med_skw, 6),
                                "score_ms": round(score, 6),
                                "bal_cv": round(bal_cv, 6),
                                "skew_cv": round(skw_cv, 6),
                                "includes_preprocess": int(s1_e2e_pre),
                                "num_regs": hw_attrs[kid]["num_regs"],
                                "spill_bytes": hw_attrs[kid]["spill_bytes"],
                                "max_occ_per_cu": hw_attrs[kid]["max_occ_per_cu"],
                            })
                            print(
                                f"  [T={T:3d} epe={expected_tpe:6.3f}] {kid:<42s}: "
                                f"bal={med_bal*1e3:6.1f}us skw={med_skw*1e3:6.1f}us "
                                f"score={score*1e3:6.1f}us cos={min_cos:.5f}",
                                flush=True,
                            )

            # Stage 2: C++ LaunchAxis-driven coordinate descent on Top-K compiled kernels.
            # Uses merged stage1_scores (cached + newly measured) so --resume never skips Stage 2.
            if not args.gemm_only:
                ranked_compiled = sorted(
                    ((sc, kid) for kid, sc in stage1_scores.items()
                     if kid != CPP_HEURISTIC_ID and kid in dispatcher.valid_metas),
                    key=lambda x: x[0],
                )
                for base_score, kid in ranked_compiled[: args.stage2_topk]:
                    handle = int(dispatcher.valid_metas[kid]["handle"])
                    axes = _C.suggest_mega_moe_launch_axes(handle, num_cus, T, epr, **query_kwargs)
                    if not axes:
                        continue

                    anchor_launch: Dict[str, Any] = {}
                    anchor_score = base_score
                    # Track Stage 1 default point so coordinate descent skips redundant re-timing
                    # while never filtering out newly added runtime launch axes.
                    if prefill:
                        defaults = _C.query_mega_moe_kernel_hw_attrs(handle, num_cus, T, epr, capacity=cap)
                        stage1_defaults = {
                            "num_dispatch_ctas": defaults["resolved_ndisp"],
                            "prepull_experts": defaults["resolved_prepull_experts"],
                            "pull_ctas": defaults["resolved_pull_ctas"],
                        }
                    elif args.quant_mode == "wfp4a8" and args.buffer_layout == "decode_phased":
                        stage1_defaults = {
                            "grid_size": hw_attrs[kid]["resolved_grid"],
                            "split_k_threshold": 0,
                        }
                        if T <= WFP4A8_FUSED_PREPROCESS_MAX_TOKENS:
                            stage1_defaults["fused_preprocess"] = 0
                        if T >= 16:
                            stage1_defaults["enable_ragg"] = 1 if T >= 32 else 0
                    else:
                        stage1_defaults = {
                            "num_dispatch_ctas": hw_attrs[kid]["resolved_ndisp"],
                            "grid_size": hw_attrs[kid]["resolved_grid"],
                        }

                    for axis in axes:
                        best_axis_launch = dict(anchor_launch)
                        best_axis_score = anchor_score
                        norm_anchor = _normalize_launch(anchor_launch, stage1_defaults)
                        for cand_patch in axis["candidates"]:
                            trial = _normalize_launch({**anchor_launch, **cand_patch}, stage1_defaults)
                            # Skip if trial resolves to the same effective point as current anchor
                            if trial == norm_anchor:
                                continue
                            if not dispatcher._launch_is_supported(kid, trial):
                                continue
                            ljson = _canonical_launch_json(trial)
                            if (args.case_name, T, kid, ljson) in completed:
                                prev_s2 = stage2_scores.get((kid, ljson))
                                if prev_s2 is not None and prev_s2 < best_axis_score:
                                    best_axis_score = prev_s2
                                    best_axis_launch = trial
                                continue
                            tactic = dispatcher.make_tactic(kid, trial, source="tune_s2")
                            # Stage 2 accuracy gate on balanced input before timing (same criteria as Stage 1).
                            if ref_bal is None:
                                ref_bal = runner.compute_reference(
                                    x_bal, idx_bal, wt_bal, raw_weights, rank, world_size, E, clamp
                                )
                            runner.preprocess(megamoe, x_bal, idx_bal, wt_bal, sym_buf, T)
                            torch.cuda.synchronize()
                            dist.barrier()
                            if rank == 0:
                                _write_heartbeat(hb_path, {
                                    **hb_ctx,
                                    "case_name": args.case_name,
                                    "tokens": T,
                                    "kernel_id": kid,
                                    "launch_json": ljson,
                                    "stage": f"stage2_{axis['axis_name']}_acc",
                                    "start_ts": time.time(),
                                })
                            y.zero_()
                            runner.launch(
                                megamoe, y, packed_weights, sym_buf, clamp, tactic,
                                inputs=(x_bal, idx_bal, wt_bal) if (args.quant_mode == "wfp4a8" and args.buffer_layout == "decode_phased") else None,
                            )
                            torch.cuda.synchronize()
                            dist.barrier()
                            passed, min_cos, worst_rel_l2, worst_abs = _eval_distributed_accuracy(
                                y, ref_bal, min_cos_sim, max_rel_l2
                            )
                            if not passed:
                                completed.add((args.case_name, T, kid, ljson))
                                if rank == 0:
                                    _append_csv_row(csv_path, {
                                        "case_name": args.case_name,
                                        "arch": arch,
                                        "num_cus": num_cus,
                                        **cmeta,
                                        "num_experts": E,
                                        "num_ranks": world_size,
                                        "num_topk": topk,
                                        "hidden": H,
                                        "intermediate_hidden": IH,
                                        "tokens": T,
                                        "expected_tokens_per_expert": expected_tpe,
                                        "kernel_id": kid,
                                        "launch_json": ljson,
                                        "stage": 2,
                                        "status": "INVALID_ACC",
                                        "cos_sim": round(min_cos, 6),
                                        "rel_l2": round(worst_rel_l2, 6) if math.isfinite(worst_rel_l2) else "inf",
                                        "max_abs": round(worst_abs, 6) if math.isfinite(worst_abs) else "inf",
                                        "med_balanced_ms": "",
                                        "med_skew_ms": "",
                                        "score_ms": "",
                                        "num_regs": hw_attrs[kid]["num_regs"],
                                        "spill_bytes": hw_attrs[kid]["spill_bytes"],
                                        "max_occ_per_cu": hw_attrs[kid]["max_occ_per_cu"],
                                    })
                                continue

                            s2_bal, s2_skw = [], []
                            for dist_name, x_in, idx_in, wt_in, buf in (
                                ("balanced", x_bal, idx_bal, wt_bal, s2_bal),
                                ("skew_hot_expert", x_skw, idx_skw, wt_skw, s2_skw),
                            ):
                                runner.preprocess(megamoe, x_in, idx_in, wt_in, sym_buf, T)
                                torch.cuda.synchronize()
                                dist.barrier()
                                for rep in range(args.repeats):
                                    if rank == 0:
                                        _write_heartbeat(hb_path, {
                                            **hb_ctx,
                                            "case_name": args.case_name,
                                            "tokens": T,
                                            "kernel_id": kid,
                                            "launch_json": ljson,
                                            "stage": f"stage2_{axis['axis_name']}_{dist_name}_rep{rep}",
                                            "start_ts": time.time(),
                                        })
                                    use_e2e_pre = (
                                        args.quant_mode == "wfp4a8"
                                        and args.buffer_layout == "decode_phased"
                                        and T <= WFP4A8_FUSED_PREPROCESS_MAX_TOKENS
                                    )
                                    buf.append(_time_candidate_hip_graph(
                                        runner, y, packed_weights, sym_buf, tactic,
                                        warmup=args.warmup, iters=args.iters, clamp=clamp,
                                        cache_mode=args.cache_mode, l2_flush_buf=l2_flush_buf,
                                        inputs=(x_in, idx_in, wt_in) if use_e2e_pre else None,
                                        include_preprocess=use_e2e_pre,
                                    ))
                            s2_e2e_pre = (
                                args.quant_mode == "wfp4a8"
                                and args.buffer_layout == "decode_phased"
                                and T <= WFP4A8_FUSED_PREPROCESS_MAX_TOKENS
                            )
                            med_bal = statistics.median(s2_bal)
                            med_skw = statistics.median(s2_skw)
                            bal_cv = _sample_cv(s2_bal)
                            skw_cv = _sample_cv(s2_skw)
                            score = 0.6 * med_bal + 0.4 * med_skw
                            completed.add((args.case_name, T, kid, ljson))
                            if prefill and not _imbalance_ok(kid, ljson, tactic):
                                continue
                            stage2_scores[(kid, ljson)] = score
                            if score < best_axis_score:
                                best_axis_score = score
                                best_axis_launch = trial
                            if rank == 0:
                                _append_csv_row(csv_path, {
                                    "case_name": args.case_name,
                                    "arch": arch,
                                    "num_cus": num_cus,
                                    **cmeta,
                                    "num_experts": E,
                                    "num_ranks": world_size,
                                    "num_topk": topk,
                                    "hidden": H,
                                    "intermediate_hidden": IH,
                                    "tokens": T,
                                    "expected_tokens_per_expert": expected_tpe,
                                    "kernel_id": kid,
                                    "launch_json": ljson,
                                    "stage": 2,
                                    "status": "OK",
                                    "cos_sim": round(min_cos, 6),
                                    "rel_l2": round(worst_rel_l2, 6),
                                    "max_abs": round(worst_abs, 6),
                                    "med_balanced_ms": round(med_bal, 6),
                                    "med_skew_ms": round(med_skw, 6),
                                    "score_ms": round(score, 6),
                                    "bal_cv": round(bal_cv, 6),
                                    "skew_cv": round(skw_cv, 6),
                                    "includes_preprocess": int(s2_e2e_pre),
                                    "num_regs": hw_attrs[kid]["num_regs"],
                                    "spill_bytes": hw_attrs[kid]["spill_bytes"],
                                    "max_occ_per_cu": hw_attrs[kid]["max_occ_per_cu"],
                                })
                                print(
                                    f"  [T={T:3d} S2:{axis['axis_name']}] {kid:<38s} {ljson}: "
                                    f"bal={med_bal*1e3:6.1f}us skw={med_skw*1e3:6.1f}us "
                                    f"score={score*1e3:6.1f}us cos={min_cos:.5f}",
                                    flush=True,
                                )
                        anchor_launch = best_axis_launch
                        anchor_score = best_axis_score

            # Pick overall winning (kernel_id, launch_json) for this token bucket (used by L2 adaptive anchors).
            best_pair: Optional[Tuple[str, str]] = None
            best_val = float("inf")
            for k, v in stage1_scores.items():
                if k != CPP_HEURISTIC_ID and v < best_val:
                    best_val = v
                    best_pair = (k, "{}")
            for (k, lj), v in stage2_scores.items():
                if k != CPP_HEURISTIC_ID and v < best_val:
                    best_val = v
                    best_pair = (k, lj)

            # Optional empty-rank imbalance sanity check on winning candidate.
            if not prefill and args.check_rank_imbalance and best_pair is not None and world_size > 1:
                win_kid, win_ljson = best_pair
                x_imb, idx_imb, wt_imb = _make_routing_inputs(
                    T, H, E, topk, rank, "skew_rank_imbalance", 30000, world_size=world_size
                )
                eff_T = int(x_imb.shape[0])
                # A missing store must fail the check even when the allocator returns zeros.
                y_imb = torch.full((eff_T, H), float("nan"), device="cuda", dtype=torch.bfloat16)
                win_tactic = dispatcher.make_tactic(win_kid, json.loads(win_ljson) if win_ljson else {}, source="tune")
                win_fused = (
                    isinstance(getattr(win_tactic, "launch", None), dict)
                    and int(win_tactic.launch.get("fused_preprocess", 0)) == 1
                )
                if win_fused:
                    runner.launch(
                        megamoe,
                        y_imb,
                        packed_weights,
                        sym_buf,
                        clamp,
                        win_tactic,
                        inputs=(x_imb, idx_imb, wt_imb),
                    )
                else:
                    runner.preprocess(megamoe, x_imb, idx_imb, wt_imb, sym_buf, eff_T)
                    torch.cuda.synchronize()
                    dist.barrier()
                    runner.launch(megamoe, y_imb, packed_weights, sym_buf, clamp, win_tactic)
                torch.cuda.synchronize()
                dist.barrier()
                _check_imbalance_output(y_imb, T, win_kid)

            return best_pair

        if args.adaptive_anchors and len(tokens_list) >= 3:
            sorted_tokens = sorted(tokens_list)
            anchors = _select_log_anchor_indices(sorted_tokens)
            winners: Dict[int, Optional[Tuple[str, str]]] = {}
            for a_idx in anchors:
                winners[a_idx] = _eval_token_bucket(sorted_tokens[a_idx], candidate_subset=None)
            intervals: List[Tuple[int, int]] = [
                (anchors[i], anchors[i + 1]) for i in range(len(anchors) - 1)
            ]
            while intervals:
                lo, hi = intervals.pop(0)
                if hi - lo <= 1:
                    continue
                if winners.get(lo) is not None and winners.get(lo) == winners.get(hi):
                    win_kid = winners[lo][0]
                    for mid in range(lo + 1, hi):
                        if rank == 0:
                            print(
                                f"[L2 anchor skip] T={sorted_tokens[mid]}: same winner {win_kid} "
                                f"across [{sorted_tokens[lo]}, {sorted_tokens[hi]}], verifying winner vs baseline only",
                                flush=True,
                            )
                        winners[mid] = _eval_token_bucket(sorted_tokens[mid], candidate_subset=[win_kid])
                else:
                    mid = (lo + hi) // 2
                    if rank == 0:
                        print(
                            f"[L2 anchor bisect] T={sorted_tokens[mid]}: inflection between "
                            f"T={sorted_tokens[lo]} ({winners.get(lo)}) and T={sorted_tokens[hi]} ({winners.get(hi)})",
                            flush=True,
                        )
                    winners[mid] = _eval_token_bucket(sorted_tokens[mid], candidate_subset=None)
                    intervals.append((lo, mid))
                    intervals.append((mid, hi))
        else:
            for T in tokens_list:
                _eval_token_bucket(T, candidate_subset=None)

        if rank == 0:
            _write_heartbeat(hb_path, {"case_name": args.case_name, "stage": "shutdown",
                                       "start_ts": time.time()})
        sym_buf.destroy()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    if rank == 0 and hb_path is not None:
        hb_path.unlink(missing_ok=True)


def _mp_entry(local_rank: int, world_size: int, args: argparse.Namespace) -> None:
    _worker_main(local_rank, world_size, local_rank, args)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MegaMoE multi-GPU offline benchmark worker")
    p.add_argument("--case-name", required=True)
    p.add_argument("--quant-mode", required=True)
    p.add_argument("--buffer-layout", default="decode_phased")
    p.add_argument("--combine-dtype", choices=WFP4A8_PREFILL_FORMATS, help="WFP4A8 Prefill return format")
    p.add_argument("--capacity", type=int, help="SymmBuffer capacity (defaults to largest T, rounded up to 64)")
    p.add_argument("--num-experts", type=int, required=True)
    p.add_argument("--num-ranks", type=int, required=True)
    p.add_argument("--num-topk", type=int, required=True)
    p.add_argument("--hidden", type=int, required=True)
    p.add_argument("--intermediate-hidden", type=int, required=True)
    p.add_argument("--tokens", required=True, help="Comma-separated token counts, e.g. 1,2,4,8,16,32,64")
    p.add_argument("--transport", default="ipc", choices=["ipc", "fabric"])
    p.add_argument("--cache-mode", default="cold", choices=["cold", "warm"])
    p.add_argument("--output-csv", required=True)
    p.add_argument("--heartbeat-file", default="")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--force-resume", action="store_true", help="Bypass run metadata validation on --resume")
    p.add_argument("--gemm-only", action="store_true")
    p.add_argument("--no-prune", action="store_true", help=NO_PRUNE_HELP)
    p.add_argument("--adaptive-anchors", action="store_true", help="L2 sparse log-anchor + binary-search refinement")
    p.add_argument("--check-rank-imbalance", action="store_true", help="Check the winner (each candidate for WFP4A8 Prefill) with an empty last rank")
    p.add_argument("--stage2-topk", type=int, default=2)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--min-cos-sim", type=float, default=0.0, help="0 => use runner default")
    p.add_argument("--max-rel-l2", type=float, default=0.0, help="0 => use runner default")
    p.add_argument("--port", type=int, default=29561)
    args = p.parse_args()
    if args.combine_dtype and (args.quant_mode != "wfp4a8" or args.buffer_layout != WFP4A8_PREFILL):
        p.error("--combine-dtype requires WFP4A8 Prefill")
    return args


def main() -> None:
    args = parse_args()
    create_runner(args.quant_mode, args.buffer_layout)

    import torch.multiprocessing as mp

    # Auto-detect torchrun / multi-node launch vs single-node mp.spawn.
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        _worker_main(rank, world_size, local_rank, args)
    else:
        mp.spawn(_mp_entry, args=(args.num_ranks, args), nprocs=args.num_ranks, join=True)


if __name__ == "__main__":
    main()
