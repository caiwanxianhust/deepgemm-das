#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""CI-ready regression test suite for MegaMoE Tune framework.

Covers:
  1. Tier-1 policy.py (resolve_init_contract priority, corrupted JSON fallback, layout fingerprint)
  2. Tier-2 dispatcher.py (explicit cpp_fallback, ctas_per_cu/grid_size launch validation,
     corrupted JSON graceful degradation, 3-mode DG_MEGA_TACTIC selector)
  3. aggregate_configs.py (missing baseline gate, skew/regression gate -> explicit cpp_fallback,
     fallback zero-regression gate, constraint-aware fallbacks for n>512 & bm>=64,
     cross-contract init_policy_CU{cu}.json generation)
  4. worker_bench.py (L0 spill_bytes pruning, L2 log-anchor selection, --resume sidecar
     metadata validation & full-context row filtering)
  5. codegen_aot_whitelist.py (exact 64-bit FNV-1a hash parity with C++ _C extension,
     header generation including primary + fallbacks + built-in safe fallbacks)

Usage:
    python3 op_test/mega_tune/tests/test_tune_framework.py
"""

from __future__ import annotations

import csv
import importlib.util
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import warnings

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "op_test" / "mega_tune") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "op_test" / "mega_tune"))

# Load the Python-only tune package from the checkout for host-only tests.
_tune_spec = importlib.util.spec_from_file_location(
    "megamoe_tune", REPO_ROOT / "deepgemm" / "mega" / "tune" / "__init__.py"
)
_tune_module = importlib.util.module_from_spec(_tune_spec)
sys.modules[_tune_spec.name] = _tune_module
_tune_spec.loader.exec_module(_tune_module)

from megamoe_tune.dispatcher import InitContract, MegaMoeDispatcher
from megamoe_tune.policy import (
    resolve_init_contract,
    stamp_weight_layout,
    verify_weight_layout,
)
import driver
from aggregate_configs import aggregate_csv
from runners import WFP4A8_PREFILL, create_runner
from worker_bench import (
    CSV_FIELDS,
    _aligned_capacity,
    _check_imbalance_output,
    _check_rank_imbalance,
    _common_candidates,
    _normalize_launch,
    _prefill_context,
    assert_no_tactic_env_overrides,
    _include_preprocess,
    _time_candidate_hip_graph,
    _load_resume_state,
    _prune_by_spill_bytes,
    _select_log_anchor_indices,
    _validate_or_write_run_meta,
)

# Load codegen_aot_whitelist dynamically
_cg_spec = importlib.util.spec_from_file_location(
    "codegen_aot_whitelist", str(REPO_ROOT / "csrc" / "megamoe" / "codegen_aot_whitelist.py")
)
_cg_mod = importlib.util.module_from_spec(_cg_spec)
_cg_spec.loader.exec_module(_cg_mod)

try:
    import deepgemm.mega._C as _C
except ImportError:
    _C = None


CONTRACT_WFP4A8 = InitContract(
    quant_mode="wfp4a8",
    weight_layout="hipc_n32_tile256_bf8",
    buffer_layout="decode_phased",
    transport="ipc",
)
ARCH = "gfx938"
NUM_CUS = 72
E, EP, TK, H, IH = 384, 8, 6, 5120, 2304


def _prefill_id(bucket, fmt="fp8"):
    variant = {1024: "matrix", 8192: "overlap"}[bucket]
    return f"wfp4a8_prefill.m64k64_n512x512_w8_s2_c2_g256_{variant}_{fmt}"


def _prefill_dispatcher(root, cap=1024, bucket=1024, fmt="fp8", *, extra_metas=None):
    contract = resolve_init_contract("wfp4a8", num_max_tokens_per_rank=cap, decode=False)
    return MegaMoeDispatcher(
        contract=contract, arch=ARCH, num_cus=64,
        num_experts=E, num_ranks=EP, num_topk=TK, hidden=H, intermediate_hidden=IH,
        num_max_tokens_per_rank=cap, pool_tokens=0, ring_pool_tokens=0, input_bucket=bucket,
        input_layout="k8", return_format=fmt,
        kernel_metas={
            _prefill_id(b, dtype): dict(handle=i, bm=64, ctas_per_cu=2,
                                        input_layout="k8", return_format=dtype)
            for i, (b, dtype) in enumerate(itertools.product((1024, 8192), ("fp8", "int8", "bf16")))
        } | (extra_metas or {}),
        build_launch_config=lambda mode, launch, layout: (mode, launch, layout),
        config_root=root,
    )


def _mock_metas():
    return {
        "wfp4a8_decode.m16k128_n128x128_w4_s2_c4": {
            "handle": 0, "schedule": "wfp4a8_decode", "bm": 16, "bk": 128,
            "l1_bn": 128, "l2_bn": 128, "ctas_per_cu": 4, "supported_ndisp": [],
            "spec": {"schedule": "wfp4a8_decode", "bm": 16, "l1_bn": 128, "l2_bn": 128, "ctas_per_cu": 4},
        },
        "wfp4a8_decode.m16k128_n128x256_w4_s2_c4": {
            "handle": 1, "schedule": "wfp4a8_decode", "bm": 16, "bk": 128,
            "l1_bn": 128, "l2_bn": 256, "ctas_per_cu": 4, "supported_ndisp": [],
            "spec": {"schedule": "wfp4a8_decode", "bm": 16, "l1_bn": 128, "l2_bn": 256, "ctas_per_cu": 4},
        },
        "wfp4a8_decode.m16k128_n256x256_w4_s2_c4": {
            "handle": 2, "schedule": "wfp4a8_decode", "bm": 16, "bk": 128,
            "l1_bn": 256, "l2_bn": 256, "ctas_per_cu": 4, "supported_ndisp": [],
            "spec": {"schedule": "wfp4a8_decode", "bm": 16, "l1_bn": 256, "l2_bn": 256, "ctas_per_cu": 4},
        },
    }


def _make_row(tokens, kid, score_ms, skew_ms=None, stage=1, status="OK", launch_json="{}", **overrides):
    epe = round(float(tokens * EP * TK) / float(E), 6)
    row = {k: "" for k in CSV_FIELDS}
    row.update({
        "case_name": "test_case",
        "arch": ARCH,
        "num_cus": NUM_CUS,
        "quant_mode": "wfp4a8",
        "transport": "ipc",
        "weight_layout": "hipc_n32_tile256_bf8",
        "buffer_layout": "decode_phased",
        "num_experts": E,
        "num_ranks": EP,
        "num_topk": TK,
        "hidden": H,
        "intermediate_hidden": IH,
        "tokens": tokens,
        "expected_tokens_per_expert": epe,
        "kernel_id": kid,
        "launch_json": launch_json,
        "stage": stage,
        "status": status,
        "cos_sim": 0.9999,
        "max_abs": 0.01,
        "med_balanced_ms": score_ms,
        "med_skew_ms": skew_ms if skew_ms is not None else score_ms,
        "score_ms": score_ms,
        "num_regs": 128,
        "spill_bytes": 0,
        "max_occ_per_cu": 5,
    })
    row.update(overrides)
    return row


def _write_csv(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)


class TestTuneFramework(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for key in (
            "DG_MEGA_TACTIC", "DG_MEGA_CONFIG", "DG_MEGA_LOG_TACTIC",
            "DG_MEGA_HT_ON_EMPTY", "DG_MEGA_CFG_ACTUAL", "DG_MEGA_ENABLE_RING",
            "DG_MEGA_DISABLE_RING", "MEGAMOE_W8A8_DECODE_OPT_ENABLE",
        ):
            os.environ.pop(key, None)

    def test_wfp4a8_init_policy(self):
        policy_args = dict(
            quant_mode="wfp4a8", transport="ipc", arch=ARCH, num_cus=NUM_CUS,
            num_topk=TK, hidden=H, intermediate_hidden=IH,
        )
        config_root = REPO_ROOT / "deepgemm" / "mega" / "configs"
        policy_file = config_root / ARCH / "wfp4a8" / "ipc" / "init_policy.json"
        data = json.loads(policy_file.read_text(encoding="utf-8"))
        rules = data["shape_policies"][f"TK{TK}_H{H}_IH{IH}"]["rules"]
        tested_tokens = rules[0]["tested_tokens_per_rank"]
        self.assertEqual(tested_tokens, [1, 2, 4, 8, 16, 32, 64, 128, 256, 512])
        # Test base init_policy.json in isolation so a tuned init_policy_CU*.json override
        # with a tighter crossover does not break this fallback contract test.
        with tempfile.TemporaryDirectory() as iso_tmp:
            iso_root = Path(iso_tmp)
            iso_pol = iso_root / policy_file.relative_to(config_root)
            iso_pol.parent.mkdir(parents=True)
            iso_pol.write_text(policy_file.read_text(encoding="utf-8"), encoding="utf-8")
            for cap in tested_tokens:
                contract = resolve_init_contract(**policy_args, config_root=iso_root, num_max_tokens_per_rank=cap)
                self.assertEqual(contract.weight_layout, "hipc_n32_tile256_bf8")
                self.assertEqual(contract.buffer_layout, "decode_phased")
                self.assertEqual(contract.scale_mode, "channelwise_fp32")
        # Above Decode cutoff, init_policy.json automatically selects wfp4a8_prefill.
        auto_pre = resolve_init_contract(**policy_args, num_max_tokens_per_rank=513)
        self.assertEqual(auto_pre.buffer_layout, "wfp4a8_prefill")
        self.assertEqual(auto_pre.weight_layout, "hipc_n32_tile256_bf8")
        self.assertEqual(auto_pre.scale_mode, "channelwise_fp32")
        # Explicit phase overrides remain strict.
        self.assertEqual(
            resolve_init_contract(**policy_args, num_max_tokens_per_rank=64, decode=False).buffer_layout,
            "wfp4a8_prefill",
        )
        with self.assertRaisesRegex(ValueError, "exceeding hardware decode limit"):
            resolve_init_contract(**policy_args, num_max_tokens_per_rank=513, decode=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / policy_file.relative_to(config_root)
            path.parent.mkdir(parents=True)
            rules[:] = [
                {
                    "max_tokens_per_rank": 128, "weight_layout": "hipc_n32_tile256_bf8",
                    "buffer_layout": "decode_phased", "scale_mode": "channelwise_fp32",
                },
                {
                    "max_tokens_per_rank": None, "weight_layout": "prefill_test_layout",
                    "buffer_layout": "wfp4a8_prefill", "scale_mode": "prefill_test_scale",
                },
            ]
            path.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(
                resolve_init_contract(**policy_args, config_root=root, num_max_tokens_per_rank=128).buffer_layout,
                "decode_phased",
            )
            prefill = resolve_init_contract(**policy_args, config_root=root, num_max_tokens_per_rank=256)
            self.assertEqual(prefill.buffer_layout, "wfp4a8_prefill")
            self.assertEqual(prefill.weight_layout, "prefill_test_layout")
            self.assertEqual(prefill.scale_mode, "prefill_test_scale")

    def test_empty_registry_ignores_tune_overrides(self):
        with patch.dict(os.environ, DG_MEGA_TACTIC="unregistered", DG_MEGA_CONFIG="invalid.json"):
            dispatcher = MegaMoeDispatcher(
                contract=InitContract("w8a8_fp8", "w6_interleave8", "unified_full", "ipc"),
                arch=ARCH, num_cus=NUM_CUS, num_experts=E, num_ranks=EP,
                num_topk=TK, hidden=H, intermediate_hidden=IH,
                num_max_tokens_per_rank=64, pool_tokens=0, ring_pool_tokens=0,
                kernel_metas={}, build_launch_config=None,
            )
            self.assertFalse(dispatcher.has_env_override)
            self.assertFalse(dispatcher.loaded_table_paths)
            self.assertEqual(dispatcher.select(4).kernel_handle, -1)

    def test_policy_resolution_and_fingerprint(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            pol_dir = td / ARCH / "wfp4a8" / "ipc"
            pol_dir.mkdir(parents=True, exist_ok=True)
            pol_path = pol_dir / f"init_policy_CU{NUM_CUS}.json"
            pol_path.write_text(json.dumps({
                "schema_version": 2,
                "shape_policies": {
                    f"TK{TK}_H{H}_IH{IH}": {
                        "rules": [
                            {"max_tokens_per_rank": 128, "weight_layout": "hipc_n32_tile256_bf8", "buffer_layout": "decode_phased"},
                            {"max_tokens_per_rank": None, "weight_layout": "hipc_n32_tile256_bf8", "buffer_layout": "wfp4a8_prefill"},
                        ]
                    }
                }
            }), encoding="utf-8")

            c_small = resolve_init_contract(
                "wfp4a8", "ipc", ARCH, NUM_CUS, TK, H, IH, num_max_tokens_per_rank=64, config_root=td
            )
            self.assertEqual(c_small.weight_layout, "hipc_n32_tile256_bf8")
            self.assertEqual(c_small.buffer_layout, "decode_phased")

            c_large = resolve_init_contract(
                "wfp4a8", "ipc", ARCH, NUM_CUS, TK, H, IH, num_max_tokens_per_rank=256, config_root=td
            )
            self.assertEqual(c_large.buffer_layout, "wfp4a8_prefill")

            # Corrupted policy JSON falls back gracefully to built-in default
            pol_path.write_text("{corrupt", encoding="utf-8")
            with warnings.catch_warnings(record=True) as wlist:
                warnings.simplefilter("always")
                c_def = resolve_init_contract(
                    "wfp4a8", "ipc", ARCH, NUM_CUS, TK, H, IH, num_max_tokens_per_rank=64, config_root=td
                )
                self.assertTrue(any("corrupted init policy" in str(w.message) for w in wlist))
            self.assertEqual(c_def.buffer_layout, "decode_phased")

            # Non-onboarded modes must reject even a matching policy file.
            for unused in ("w4a8", "w8a8_fp8", "w8a8_int8"):
                path = td / ARCH / unused / "ipc" / "init_policy.json"
                for hit in (False, True):
                    if hit:
                        path.parent.mkdir(parents=True)
                        path.write_text(json.dumps({"shape_policies": {"DEFAULT": {"rules": [
                            {"weight_layout": "test", "buffer_layout": "test"},
                        ]}}}), encoding="utf-8")
                    for decode in (None, False, True):
                        with self.subTest(mode=unused, hit=hit, decode=decode):
                            with self.assertRaisesRegex(ValueError, "Unsupported quant_mode"):
                                resolve_init_contract(unused, "ipc", ARCH, NUM_CUS, TK, H, IH,
                                                      num_max_tokens_per_rank=64, config_root=td, decode=decode)

            import runners as _runners_mod
            self.assertEqual(set(_runners_mod.RUNNER_TYPES.keys()), {"wfp4a8"})
            r = _runners_mod.create_runner("wfp4a8")
            self.assertEqual(r.default_min_cos_sim, 0.999)
            self.assertEqual(r.default_max_rel_l2, 0.03)

            # Layout fingerprint stamp & mismatch detection
            class DummyTensor:
                pass
            t = DummyTensor()
            stamp_weight_layout(t, "hipc_n32_tile256_bf8")
            verify_weight_layout(t, "hipc_n32_tile256_bf8")
            with self.assertRaises(RuntimeError):
                verify_weight_layout(t, "w6_interleave8")

    def test_prefill_runner_and_reference(self):
        api = Mock()
        for layout in ("decode_phased", WFP4A8_PREFILL):
            runner = create_runner("wfp4a8", layout)
            runner.build_symm_buffer(api, None, E, 256, TK, H, IH, "ipc")
            kwargs = api.get_symm_buffer_for_mega_moe.call_args.kwargs
            self.assertEqual(kwargs["wfp4a8_decode"], layout == "decode_phased")
        with self.assertRaises(ValueError):
            create_runner("wfp4a8", "unknown")

        runner = create_runner("wfp4a8", WFP4A8_PREFILL)
        ref = Mock()
        with patch.dict(sys.modules, {
            "op_test.ci_test.test_mega_moe_wfp4a8": SimpleNamespace(reference_wfp4a8_ep=ref),
        }):
            runner.compute_reference("x", "idx", "w", (1, 2, 3, 4), 0, EP, E, 10.)
            ref.assert_called_once_with("x", "idx", "w", 1, 2, 3, 4, 0, EP, E // EP, 10., l1_ngroup=1)
        with patch.dict(sys.modules, {"deepgemm.mega.tune.dispatcher": sys.modules["megamoe_tune.dispatcher"]}):
            with patch.dict(os.environ, {"W4A8_NDISP": "24"}):
                assert_no_tactic_env_overrides("wfp4a8")
                with self.assertRaisesRegex(RuntimeError, "W4A8_NDISP"):
                    assert_no_tactic_env_overrides("wfp4a8", WFP4A8_PREFILL)

    def test_prefill_capacity_and_launch(self):
        self.assertEqual(_aligned_capacity([1], None), 64)
        self.assertEqual(_aligned_capacity([256], 257), 320)
        with self.assertRaises(ValueError):
            _aligned_capacity([321], 257)
        with tempfile.TemporaryDirectory() as td:
            disp = _prefill_dispatcher(td)
            sym = SimpleNamespace(num_max_tokens_per_rank=1024, _wfp4a8_bucket=1024, _wfp4a8_layout="k8", dispatcher=disp)
            self.assertEqual(_prefill_context(sym, 1024)["input_bucket"], 1024)
            with self.assertRaises(RuntimeError):
                _prefill_context(sym, 512)
            kid = _prefill_id(1024)
            self.assertEqual(list(disp.valid_metas), [kid, _prefill_id(8192)])
            for launch in ({"num_dispatch_ctas": 240}, {"prepull_experts": 48, "pull_ctas": 128},
                           {"prepull_experts": 0, "pull_ctas": 0}):
                self.assertEqual(disp.make_tactic(kid, launch).launch_config, ("wfp4a8", launch, WFP4A8_PREFILL))
            for launch in ({"num_dispatch_ctas": 241}, {"prepull_experts": 1},
                           {"prepull_experts": 0, "pull_ctas": 1}, {"prepull_experts": 49, "pull_ctas": 1},
                           {"prepull_experts": 1, "pull_ctas": 129}, {"pull_blocks": 1}, {"grid_size": 129}):
                with self.assertRaises(ValueError):
                    disp.make_tactic(kid, launch)
        defaults = dict(num_dispatch_ctas=13, prepull_experts=1, pull_ctas=12)
        self.assertEqual(_normalize_launch(defaults, defaults), {})
        for e, p in ((0, 0), (1, 14), (2, 12)):
            pair = dict(prepull_experts=e, pull_ctas=p)
            self.assertEqual(_normalize_launch(dict(pair, num_dispatch_ctas=13), defaults), pair)

    def test_prefill_exact_capacity_tables(self):
        rows = []
        launch = dict(num_dispatch_ctas=4, prepull_experts=0, pull_ctas=0)
        for cap, bucket in ((256, 1024), (1024, 1024), (8192, 8192)):
            ctx = dict(num_cus=64, capacity=cap, input_bucket=bucket, buffer_layout=WFP4A8_PREFILL,
                       return_format="fp8", l1_ngroup=1)
            rows.append(_make_row(256, "__cpp_heuristic__", 1., **ctx))
            rows.append(_make_row(256, _prefill_id(bucket), .9, launch_json=json.dumps(launch), **ctx))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            csv_path = root / "raw.csv"
            _write_csv(csv_path, rows)
            paths = aggregate_csv(csv_path, root)
            self.assertEqual(len(paths), 3)
            for cap, bucket in ((256, 1024), (1024, 1024), (8192, 8192)):
                disp = _prefill_dispatcher(root, cap, bucket)
                self.assertEqual(disp.select(256).kernel_id, _prefill_id(bucket))
                self.assertEqual(disp.select(256).launch, launch)
                self.assertEqual(disp.select(255, tokens_all_ranks=1).launch, launch)
                for t in (0, 257):
                    self.assertEqual(disp.select(t, tokens_all_ranks=256 * EP).kernel_handle, -1)
            self.assertEqual(_prefill_dispatcher(root, 2048, 1024).select(256).kernel_handle, -1)
            self.assertEqual(_prefill_dispatcher(root, 1024, 512).select(256).kernel_handle, -1)
            path = next(p for p in paths if "_CAP1024_CU64" in p.name)
            doc = json.loads(path.read_text())
            self.assertEqual(doc["schema_version"], 2)
            self.assertEqual(doc["meta"]["bucket_key"], "tokens_per_rank")
            self.assertEqual(list(doc["buckets"]), ["256"])
            self.assertTrue(_cg_mod.collect_whitelist_entries(root, extra_fallback_ids=()))
            entry = doc["buckets"]["256"]
            external = root / "external.json"
            with patch.dict(os.environ, DG_MEGA_CONFIG=str(external)):
                for malformed in (
                    dict(doc, schema_version=3),
                    {k: v for k, v in doc.items() if k != "schema_version"},
                    dict(doc, buckets={k: entry for k in ("0", "0256", "２５６")}),
                ):
                    external.write_text(json.dumps(malformed))
                    self.assertFalse(_prefill_dispatcher(root).loaded_table_paths)
            with patch.dict(os.environ, DG_MEGA_CONFIG="/tmp/" + "a" * 4096), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                self.assertEqual(_prefill_dispatcher(root).select(256).kernel_handle, -1)
            entry["fallbacks"] = [dict(entry)]
            entry["launch"] = {"prepull_experts": 1}
            path.write_text(json.dumps(doc))
            self.assertEqual(_prefill_dispatcher(root).select(256).source, "exact_fb1")
            doc["meta"]["num_cus"] = 72
            path.write_text(json.dumps(doc))
            self.assertEqual(_prefill_dispatcher(root).select(256).kernel_handle, -1)
            _write_csv(csv_path, rows + [dict(rows[-1], input_bucket=1024)])
            with self.assertRaisesRegex(ValueError, "Conflicting input buckets"):
                aggregate_csv(csv_path, root)

    def test_prefill_weight_cache(self):
        ctx = dict(num_cus=64, capacity=1024, input_bucket=1024, buffer_layout=WFP4A8_PREFILL,
                   return_format="fp8", l1_ngroup=1)
        plain = _prefill_id(1024)
        cached = plain.replace("_matrix", "_cache_matrix")
        meta = dict(handle=9, bm=64, ctas_per_cu=2, input_layout="k8", return_format="fp8", weight_cache=True)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            path = root / "raw.csv"
            _write_csv(path, [_make_row(512, kid, score, **ctx)
                              for kid, score in (("__cpp_heuristic__", 1.), (cached, .8), (plain, .9))])
            case = {"input_layout": "k8", "kernel_ids": [plain, cached]}
            path.with_suffix(".meta.json").write_text(json.dumps({"prefill_cases": {"test_case": case}}))
            table, = aggregate_csv(path, root)
            disp = _prefill_dispatcher(root, extra_metas={cached: meta})
            # Adjacent layers may share a SymmBuffer but use different weights.
            for dual in (False, True, False):
                self.assertEqual(disp.select(475, prefill_cache=dual).kernel_id, cached if dual else plain)
            self.assertEqual(_prefill_dispatcher(root).select(512).kernel_id, plain)
            doc = json.loads(table.read_text())
            del doc["buckets"]["512"]["fallbacks"]
            table.write_text(json.dumps(doc))
            disp = _prefill_dispatcher(root, extra_metas={cached: meta})
            self.assertEqual(disp.select(512).kernel_handle, -1)
            self.assertEqual(disp.select(512, prefill_cache=True).kernel_id, cached)

    def test_prefill_upper_bucket(self):
        ctx = dict(num_cus=64, capacity=8192, input_bucket=8192, buffer_layout=WFP4A8_PREFILL,
                   return_format="fp8", l1_ngroup=1)
        rows = []
        for t, ndisp in ((3584, 8), (4096, 12), (6144, 16)):
            rows.append(_make_row(t, "__cpp_heuristic__", 1., **ctx))
            rows.append(_make_row(t, _prefill_id(8192), .9,
                                  launch_json=json.dumps(dict(num_dispatch_ctas=ndisp)), **ctx))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            path = root / "raw.csv"
            _write_csv(path, rows)
            table, = aggregate_csv(path, root)
            disp = _prefill_dispatcher(root, 8192, 8192)
            for t, ndisp in ((3500, 8), (3584, 8), (3721, 12), (4096, 12), (4103, 16)):
                self.assertEqual(disp.select(t, tokens_all_ranks=8192 * EP).launch["num_dispatch_ctas"], ndisp)
            for t in (0, 7168):
                self.assertEqual(disp.select(t).kernel_handle, -1)

            # A bad or explicitly disabled bucket must not inherit the next launch.
            doc = json.loads(table.read_text())
            for entry in ({"kernel_id": "missing"}, {"mode": "cpp_fallback"}):
                doc["buckets"]["4096"] = entry
                table.write_text(json.dumps(doc))
                disp = _prefill_dispatcher(root, 8192, 8192)
                self.assertEqual(disp.select(3721).kernel_handle, -1)
                self.assertEqual(disp.select(4103).launch["num_dispatch_ctas"], 16)

    def test_prefill_format_and_variant_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows = []
            # Matrix remains eligible on an Overlap-preferred K8 buffer.
            for fmt in ("fp8", "bf16", "int8"):
                ctx = dict(num_cus=64, capacity=8192, input_bucket=8192, buffer_layout=WFP4A8_PREFILL,
                           return_format=fmt, l1_ngroup=1)
                rows.append(_make_row(1024, "__cpp_heuristic__", 1., **ctx))
                rows.append(_make_row(1024, _prefill_id(1024, fmt), .9, **ctx))
            _write_csv(root / "raw.csv", rows)
            paths = aggregate_csv(root / "raw.csv", root)
            self.assertEqual(len(paths), 3)
            for fmt in ("fp8", "bf16", "int8"):
                disp = _prefill_dispatcher(root, 8192, 8192, fmt)
                self.assertEqual(disp.select(1024).kernel_id, _prefill_id(1024, fmt))
                self.assertEqual(disp.select(1025).kernel_handle, -1)
                self.assertEqual(len(disp.valid_metas), 2)
            self.assertFalse(list(root.rglob("init_policy*.json")))

    def test_prefill_csv_contract(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            csv_path = root / "raw.csv"
            ctx = dict(buffer_layout=WFP4A8_PREFILL, capacity=512, input_bucket=1024,
                       return_format="fp8", l1_ngroup=1)
            baseline = _make_row(256, "__cpp_heuristic__", 1., **ctx)
            winner = _make_row(256, _prefill_id(1024), .9, **ctx)
            for variant in ("b512", "unknown", "m80"):
                invalid = _prefill_id(1024).replace("matrix", variant)
                _write_csv(csv_path, [baseline, dict(winner, kernel_id=invalid)])
                with self.assertRaisesRegex(ValueError, "Prefill kernel"):
                    aggregate_csv(csv_path, root)
            _write_csv(csv_path, [baseline, winner])
            manifest = {"input_layout": "k8", "kernel_ids": [_prefill_id(1024)]}
            csv_path.with_suffix(".meta.json").write_text(json.dumps({"prefill_cases": {"test_case": manifest}}))
            table, = aggregate_csv(csv_path, root)
            self.assertEqual(json.loads(table.read_text())["meta"]["input_layout"], "k8")
            manifest["kernel_ids"] = []
            csv_path.with_suffix(".meta.json").write_text(json.dumps({"prefill_cases": {"test_case": manifest}}))
            with self.assertRaisesRegex(ValueError, "Prefill kernel"):
                aggregate_csv(csv_path, root)

    def test_prefill_partial_run_protects_decode(self):
        cfg = dict(quant_mode="wfp4a8", buffer_layout="auto",
                   cases=[dict(name="mixed", tokens=[256, 512])])
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "raw_results.csv"
            _write_csv(path, [_make_row(256, "__cpp_heuristic__", 1.)])
            driver._validate_prefill_run(cfg, None, path, {"mixed"})
            with self.assertRaisesRegex(ValueError, "Non-Prefill rows"):
                driver._validate_prefill_run(cfg, None, path, {"mixed__prefill_cap512"})

    def test_prefill_driver_worker_cases(self):
        import driver
        import worker_bench
        if driver.yaml is None:
            self.skipTest("PyYAML unavailable")
        cases = Path(driver.__file__).parent / "cases" / "wfp4a8_prefill_cases.yml"
        cfg = driver._load_cases_file(cases)
        with patch.object(sys, "argv", ["driver.py", "--cases", str(cases)]):
            args = driver.parse_args()
        points = {c["capacity"]: c["tokens"] for c in cfg["cases"] if c["name"].startswith("v41_ep8_")}
        for cap in (256, 512, 1024, 2048, 4096, 6144, 8192, 10240, 12288, 14336, 20480):
            self.assertEqual(max(points[cap]), cap)
        self.assertEqual(points[8192], [t for t in points[14336] if t <= 8192])
        self.assertTrue({1500, 3584, 4608, 11264, 13312}.issubset(points[14336]))
        with tempfile.TemporaryDirectory() as td, patch("driver.subprocess.Popen") as spawn, patch("builtins.print"):
            spawn.return_value.poll.return_value = 0
            spawn.return_value.returncode = 0
            for case in cfg["cases"]:
                driver._run_case_with_watchdog(case, cfg, Path(td) / "raw.csv", Path(td) / "heartbeat.json", args)
                with patch.object(sys, "argv", spawn.call_args.args[0][1:]):
                    worker = worker_bench.parse_args()
                self.assertEqual(worker.buffer_layout, WFP4A8_PREFILL)
                self.assertEqual(worker.capacity, case["capacity"])
                tokens = [int(t) for t in worker.tokens.split(",")]
                self.assertEqual(tokens, case["tokens"])
                self.assertEqual((worker.num_experts, worker.num_ranks, worker.num_topk, worker.hidden,
                                  worker.intermediate_hidden),
                                 (case["num_experts"], case["num_ranks"], case["num_topk"],
                                  case["hidden"], case["intermediate_hidden"]))

    def test_prefill_timing(self):
        for t in (64, 256, 3500, 14336):
            self.assertTrue(_include_preprocess("wfp4a8", WFP4A8_PREFILL, t))
            self.assertEqual(_include_preprocess("wfp4a8", "decode_phased", t), t <= 64)
            self.assertFalse(_include_preprocess("w4a8", "decode_phased", t))
        with self.assertRaisesRegex(ValueError, "input tensors"):
            _time_candidate_hip_graph(None, None, None, None, None, 0, 1, 10., "warm", None,
                                      include_preprocess=True)

    def test_prefill_rejects_old_scores(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "raw.csv"
            ctx = dict(buffer_layout=WFP4A8_PREFILL)
            row = _make_row(256, "__cpp_heuristic__", 1., **ctx)
            for flag in ("", "0"):
                _write_csv(path, [dict(row, includes_preprocess=flag)])
                for resume in (False, True):
                    with self.assertRaisesRegex(RuntimeError, "preprocessing"):
                        _validate_or_write_run_meta(path, ctx, resume, True, 0)
            _write_csv(path, [dict(row, includes_preprocess=1), dict(row, buffer_layout="decode_phased")])
            _validate_or_write_run_meta(path, ctx, True, True, 0)

    def test_prefill_resume_and_timeout(self):
        from driver import _append_hang_row
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "raw.csv"
            common = dict(buffer_layout=WFP4A8_PREFILL, extension_sha256="1234")
            small = dict(capacity=256, input_bucket=1024, return_format="fp8", l1_ngroup=1)
            large = dict(small, capacity=8192, input_bucket=8192)
            _validate_or_write_run_meta(path, common, False, False, 0, "small", small)
            case = dict(name="small", num_experts=E, num_topk=TK, num_ranks=EP, hidden=H, intermediate_hidden=IH)
            hb = dict(small, tokens=256, kernel_id=_prefill_id(1024), arch=ARCH, num_cus=64)
            _append_hang_row(path, case, dict(common, quant_mode="wfp4a8"), hb)
            _validate_or_write_run_meta(path, common, False, False, 0, "large", large)
            _validate_or_write_run_meta(path, common, True, False, 0, "small", small)
            with self.assertRaisesRegex(RuntimeError, "prefill contract"):
                _validate_or_write_run_meta(path, common, True, False, 0, "small", large)
            self.assertEqual(len(_load_resume_state(path, small)[0]), 1)
            self.assertEqual(len(_load_resume_state(path, large)[0]), 0)
            with self.assertRaisesRegex(RuntimeError, "CSV header"):
                _validate_or_write_run_meta(path, dict(common, buffer_layout="decode_phased"), True, True, 0)
            with self.assertRaisesRegex(RuntimeError, "check_rank_imbalance"):
                _validate_or_write_run_meta(path, dict(common, check_rank_imbalance=True), True, False, 0)

    def test_imbalance_heartbeat_and_global_verdict(self):
        torch = Mock()
        finite = torch.isfinite.return_value.all.return_value.int.return_value
        finite.item.return_value = 1
        # An empty rank must still participate and reject a bad peer's result.
        def reduce_finite(value, op):
            self.assertIs(op, torch.distributed.ReduceOp.MIN)
            value.item.return_value = 0

        torch.distributed.all_reduce.side_effect = reduce_finite
        runner = Mock()
        point = dict(case_name="small", kernel_id=_prefill_id(1024), tokens=256,
                     launch_json='{"num_dispatch_ctas":4}', capacity=256, input_bucket=1024)
        with tempfile.TemporaryDirectory() as td, patch.dict(sys.modules, {
            "torch": torch, "torch.distributed": torch.distributed,
        }):
            path = Path(td) / "heartbeat.json"
            path.write_text('{"kernel_id": "previous_candidate"}')

            def check_identity(*args):
                active = json.loads(path.read_text())
                self.assertEqual(active["stage"], "rank_imbalance")
                for k, v in point.items():
                    self.assertEqual(active[k], v)
                self.assertEqual(args[1], [])

            runner.launch.side_effect = check_identity
            passed = _check_rank_imbalance(
                runner, Mock(), [1], Mock(), Mock(), 10., Mock(),
                (SimpleNamespace(shape=(0, H)), [], []), path, point,
            )
            self.assertFalse(passed)
            runner.launch.assert_called_once()
            self.assertFalse(path.exists())

    def test_failed_recheck_excludes_stale_candidate(self):
        from driver import _append_hang_row

        ctx = dict(buffer_layout=WFP4A8_PREFILL, num_cus=64, capacity=1024,
                   input_bucket=1024, return_format="fp8", l1_ngroup=1)
        case = dict(name="test_case", num_experts=E, num_topk=TK, num_ranks=EP, hidden=H, intermediate_hidden=IH)
        kid = _prefill_id(1024)
        launch = '{"num_dispatch_ctas":8}'
        baseline = _make_row(256, "__cpp_heuristic__", 1., **ctx)
        default = _make_row(256, kid, .9, **ctx)
        tuned = _make_row(256, kid, .8, stage=2, launch_json=launch, **ctx)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            path = root / "raw.csv"
            _write_csv(path, [baseline, default, tuned, dict(default, status="INVALID_IMBALANCE")])
            _append_hang_row(path, case, dict(ctx, quant_mode="wfp4a8"), dict(tuned, stage="rank_imbalance"))
            done, s1, s2 = _load_resume_state(path, ctx)
            self.assertEqual(len(done), 3)
            self.assertEqual(s1["test_case", 256], {"__cpp_heuristic__": 1.})
            self.assertFalse(s2.get(("test_case", 256)))
            aggregate_csv(path, root)
            self.assertEqual(_prefill_dispatcher(root).select(256).source, "exact_cpp_fallback")

    def test_regression_gate_fallbacks_and_init_policy_gen(self):
        metas = _mock_metas()
        k0, k1, k2 = sorted(metas.keys())

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            csv_path = td / "raw.csv"
            cfg_root = td / "configs"
            rep_path = td / "report.md"

            rows = [
                # T=1: missing baseline -> explicit cpp_fallback
                _make_row(1, k0, 0.100),
                # T=2: all candidates regressed -> explicit cpp_fallback
                _make_row(2, "__cpp_heuristic__", 0.200),
                _make_row(2, k0, 0.204),
                # T=3: all compiled candidates failed (only __cpp_heuristic__ OK) -> explicit cpp_fallback
                _make_row(3, "__cpp_heuristic__", 0.300),
                # T=4: k0 fastest, k1 regressed (must NOT be fallback), k2 within gate (valid fallback)
                _make_row(4, "__cpp_heuristic__", 0.400),
                _make_row(4, k0, 0.360),
                _make_row(4, k1, 0.408),
                _make_row(4, k2, 0.401),
            ]
            _write_csv(csv_path, rows)
            aggregate_csv(csv_path, cfg_root, report_path=rep_path, git_sha="testsha")

            exact_path = (
                cfg_root / ARCH / "wfp4a8" / "ipc" / "hipc_n32_tile256_bf8" / "decode_phased"
                / f"E{E}_EP{EP}_TK{TK}_H{H}_IH{IH}_CU{NUM_CUS}.json"
            )
            buckets = json.loads(exact_path.read_text(encoding="utf-8"))["buckets"]
            self.assertEqual(buckets["0.125"]["mode"], "cpp_fallback")
            self.assertEqual(buckets["0.25"]["mode"], "cpp_fallback")
            self.assertEqual(buckets["0.375"]["mode"], "cpp_fallback")
            self.assertEqual(buckets["0.5"]["kernel_id"], k0)
            self.assertEqual([fb["kernel_id"] for fb in buckets["0.5"]["fallbacks"]], [k2])

            disp = MegaMoeDispatcher(
                contract=CONTRACT_WFP4A8, arch=ARCH, num_cus=NUM_CUS,
                num_experts=E, num_ranks=EP, num_topk=TK, hidden=H, intermediate_hidden=IH,
                num_max_tokens_per_rank=64, pool_tokens=0, ring_pool_tokens=0,
                kernel_metas=metas, build_launch_config=lambda qm, rt: rt, config_root=cfg_root,
            )
            self.assertEqual(disp.select(1).source, "exact_cpp_fallback")
            self.assertEqual(disp.select(2).source, "exact_cpp_fallback")
            self.assertEqual(disp.select(3).source, "exact_cpp_fallback")
            self.assertEqual(disp.select(4).kernel_id, k0)

        # Constraint-aware fallbacks (n>512 & bm>=64) + cross-contract init_policy generation
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            csv_path = td / "cross.csv"
            cfg_root = td / "configs"
            k_wide = "split_ht.m128k64_n1024x768_w16m16x12_s2_c1_g512"
            k_mid = "split_ht.m128k64_n768x512_w12m12x8_s2_c1_g384"
            k_gen = "split_ht.m64k64_n512x512_w12m8x8_s2_c1_g256"
            k_dec = "wfp4a8_decode.m16k128_n128x256_w4_s2_c3_pf"
            rows = [
                # Contract A (decode_phased) wins at T=32
                _make_row(32, "__cpp_heuristic__", 0.50, quant_mode="w8a8_fp8", weight_layout="fp8_pair32_sep", buffer_layout="decode_phased"),
                _make_row(32, k_dec, 0.40, quant_mode="w8a8_fp8", weight_layout="fp8_pair32_sep", buffer_layout="decode_phased"),
                # Contract B (unified_full) slower at T=32, faster at T=256
                _make_row(32, "__cpp_heuristic__", 0.50, quant_mode="w8a8_fp8", weight_layout="w6_interleave8", buffer_layout="unified_full"),
                _make_row(32, k_gen, 0.48, quant_mode="w8a8_fp8", weight_layout="w6_interleave8", buffer_layout="unified_full"),
                _make_row(256, "__cpp_heuristic__", 2.00, quant_mode="w8a8_fp8", weight_layout="fp8_pair32_sep", buffer_layout="decode_phased"),
                _make_row(256, k_dec, 1.90, quant_mode="w8a8_fp8", weight_layout="fp8_pair32_sep", buffer_layout="decode_phased"),
                _make_row(256, "__cpp_heuristic__", 1.80, quant_mode="w8a8_fp8", weight_layout="w6_interleave8", buffer_layout="unified_full"),
                _make_row(256, k_wide, 1.50, quant_mode="w8a8_fp8", weight_layout="w6_interleave8", buffer_layout="unified_full"),
                _make_row(256, k_mid, 1.60, quant_mode="w8a8_fp8", weight_layout="w6_interleave8", buffer_layout="unified_full"),
                _make_row(256, k_gen, 1.75, quant_mode="w8a8_fp8", weight_layout="w6_interleave8", buffer_layout="unified_full"),
            ]
            _write_csv(csv_path, rows)
            aggregate_csv(csv_path, cfg_root, git_sha="testsha")

            # Verify constraint-aware fallback picked k_gen (generic aligned + smaller bm=64) even though k_mid was faster!
            uni_exact = (
                cfg_root / ARCH / "w8a8_fp8" / "ipc" / "w6_interleave8" / "unified_full"
                / f"E{E}_EP{EP}_TK{TK}_H{H}_IH{IH}_CU{NUM_CUS}.json"
            )
            b256 = json.loads(uni_exact.read_text(encoding="utf-8"))["buckets"]["32.0"]
            self.assertEqual(b256["kernel_id"], k_wide)
            fb_ids = [fb["kernel_id"] for fb in b256["fallbacks"]]
            self.assertIn(k_gen, fb_ids)

            # Verify cross-contract init_policy_CU72.json was generated with T=32 crossover
            pol_path = cfg_root / ARCH / "w8a8_fp8" / "ipc" / f"init_policy_CU{NUM_CUS}.json"
            self.assertTrue(pol_path.is_file())
            pol_data = json.loads(pol_path.read_text(encoding="utf-8"))
            rules = pol_data["shape_policies"][f"TK{TK}_H{H}_IH{IH}"]["rules"]
            self.assertEqual(len(rules), 2)
            self.assertEqual(rules[0]["max_tokens_per_rank"], 32)
            self.assertEqual(rules[0]["buffer_layout"], "decode_phased")
            self.assertIsNone(rules[1]["max_tokens_per_rank"])
            self.assertEqual(rules[1]["buffer_layout"], "unified_full")

    def test_dispatcher_launch_validation_and_corrupted_json(self):
        metas = _mock_metas()
        k0, k1, _ = sorted(metas.keys())
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            out_dir = td / ARCH / "wfp4a8" / "ipc" / "hipc_n32_tile256_bf8"
            out_dir.mkdir(parents=True, exist_ok=True)
            exact_path = out_dir / f"E{E}_EP{EP}_TK{TK}_H{H}_IH{IH}_CU{NUM_CUS}.json"
            shape_path = out_dir / f"TK{TK}_H{H}_IH{IH}_CU{NUM_CUS}.json"

            exact_path.write_text(json.dumps({
                "schema_version": 2,
                "meta": {"weight_layout": "hipc_n32_tile256_bf8", "buffer_layout": "decode_phased"},
                "buckets": {
                    "0.5": {
                        "kernel_id": k0,
                        "launch": {"ctas_per_cu": 99},
                        "fallbacks": [{"kernel_id": k1, "launch": {}}],
                    },
                    "1.0": {
                        "kernel_id": k0,
                        "launch": {"grid_size": NUM_CUS * 3},  # != 72 * 4
                        "fallbacks": [{"kernel_id": k1, "launch": {}}],
                    },
                },
            }), encoding="utf-8")

            disp = MegaMoeDispatcher(
                contract=CONTRACT_WFP4A8, arch=ARCH, num_cus=NUM_CUS,
                num_experts=E, num_ranks=EP, num_topk=TK, hidden=H, intermediate_hidden=IH,
                num_max_tokens_per_rank=64, pool_tokens=0, ring_pool_tokens=0,
                kernel_metas=metas, build_launch_config=lambda qm, rt: rt, config_root=td,
            )
            self.assertEqual(disp.select(4).source, "exact_fb1")
            self.assertEqual(disp.select(8).source, "exact_fb1")

            # Corrupted Exact JSON -> graceful fallback to Shape JSON
            exact_path.write_text("{corrupted", encoding="utf-8")
            shape_path.write_text(json.dumps({
                "schema_version": 2,
                "meta": {"weight_layout": "hipc_n32_tile256_bf8", "buffer_layout": "decode_phased"},
                "buckets": {"0.5": {"kernel_id": k1, "launch": {}}},
            }), encoding="utf-8")
            with warnings.catch_warnings(record=True) as wlist:
                warnings.simplefilter("always")
                disp2 = MegaMoeDispatcher(
                    contract=CONTRACT_WFP4A8, arch=ARCH, num_cus=NUM_CUS,
                    num_experts=E, num_ranks=EP, num_topk=TK, hidden=H, intermediate_hidden=IH,
                    num_max_tokens_per_rank=64, pool_tokens=0, ring_pool_tokens=0,
                    kernel_metas=metas, build_launch_config=lambda qm, rt: rt, config_root=td,
                )
                self.assertTrue(any("corrupted config table" in str(w.message) for w in wlist))
            self.assertEqual(disp2.select(4).source, "shape")

            # Mismatched arch / quant_mode / bucket_key in Exact table -> ignored with warning
            exact_path.write_text(json.dumps({
                "schema_version": 2,
                "meta": {"arch": "gfx936", "quant_mode": "wfp4a8", "weight_layout": "hipc_n32_tile256_bf8", "buffer_layout": "decode_phased"},
                "buckets": {"0.5": {"kernel_id": k0, "launch": {}}},
            }), encoding="utf-8")
            with warnings.catch_warnings(record=True) as wlist2:
                warnings.simplefilter("always")
                disp3 = MegaMoeDispatcher(
                    contract=CONTRACT_WFP4A8, arch=ARCH, num_cus=NUM_CUS,
                    num_experts=E, num_ranks=EP, num_topk=TK, hidden=H, intermediate_hidden=IH,
                    num_max_tokens_per_rank=64, pool_tokens=0, ring_pool_tokens=0,
                    kernel_metas=metas, build_launch_config=lambda qm, rt: rt, config_root=td,
                )
                self.assertTrue(any("arch='gfx936'" in str(w.message) for w in wlist2))
            self.assertEqual(disp3.select(4).source, "shape")

    def test_non_object_preserves_bucket_boundary(self):
        metas = _mock_metas()
        k0, k1, _ = sorted(metas)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            folder = root / ARCH / "wfp4a8" / "ipc" / CONTRACT_WFP4A8.weight_layout
            folder.mkdir(parents=True)
            name = f"TK{TK}_H{H}_IH{IH}_CU{NUM_CUS}.json"
            exact = folder / f"E{E}_EP{EP}_{name}"
            shape = folder / name
            shape.write_text(json.dumps({"buckets": {"1": {"kernel_id": k1}}}))

            def resolve(buckets):
                exact.write_text(json.dumps({"buckets": buckets}))
                return MegaMoeDispatcher(
                    contract=CONTRACT_WFP4A8, arch=ARCH, num_cus=NUM_CUS,
                    num_experts=E, num_ranks=EP, num_topk=TK, hidden=H, intermediate_hidden=IH,
                    num_max_tokens_per_rank=64, pool_tokens=0, ring_pool_tokens=0,
                    kernel_metas=metas, build_launch_config=lambda qm, rt: rt, config_root=root,
                )

            for invalid in (None, 7, []):
                for key in ("1", "2", "4"):
                    buckets = {k: {"kernel_id": k0} for k in ("1", "2", "4")}
                    buckets[key] = invalid
                    disp = resolve(buckets)
                    for k in buckets:
                        self.assertEqual(disp.select(8 * int(k)).kernel_id, k1 if k == key else k0)
            self.assertEqual(resolve({"1": None}).select(8).source, "shape")
            shape.unlink()
            self.assertEqual(resolve({"1": None, "2": {"kernel_id": k0}}).select(8).source,
                             resolve({}).select(8).source)

    def test_canonical_traits(self):
        plain = "decode_phased.m16k128_n128x256_w4_s2_c3"
        for flags, suffix in enumerate(("", "_ps", "_fc", "_pf")):
            self.assertEqual(_cg_mod.parse_kernel_id(plain + suffix)["traits"], flags)

    def test_idle_samples_by_device_id(self):
        lines = "HCU[3] : HCU use (%): 6.5\nGPU[1] : GPU use (%): 0"
        table = "HCU Temp VRAM% HCU% Dec%\n1 39C 98% 0.0% 0%\n3 36C 0% 6.5% 0%"
        for text in (lines, table):
            self.assertEqual(driver._parse_gpu_util(text), {1: 0, 3: 6.5})
        with patch.dict(os.environ, HIP_VISIBLE_DEVICES="3,1"), patch.object(driver.time, "sleep"), \
                patch.object(driver.subprocess, "check_output") as run:
            idle = table.replace("6.5%", "0.0%")
            run.side_effect = [lines, idle]
            with self.assertRaisesRegex(RuntimeError, "not idle"):
                driver._check_gpus_idle(2, False, max_vram_mib=0.0)
            run.side_effect = [lines, idle, idle, idle]
            driver._check_gpus_idle(2, True, max_vram_mib=0.0)
            for failure in (FileNotFoundError(), "HCU[1] : HCU use (%): 0", "unreadable"):
                run.side_effect = [idle, failure, failure]
                with self.assertRaisesRegex(RuntimeError, "skip-idle-check"):
                    driver._check_gpus_idle(2, False, max_vram_mib=0.0)
            with self.assertRaisesRegex(RuntimeError, "distinct"):
                driver._check_gpus_idle(3, False)

    def test_watchdog_lifecycle(self):
        args = Mock(startup_timeout=3, candidate_timeout=2)
        base = dict(case_name="case", start_ts=1)
        active = dict(base, stage="stage1_acc", kernel_id="k", tokens=8)
        with tempfile.TemporaryDirectory() as td, patch.object(driver.os, "killpg") as kill, \
                patch.object(driver.time, "sleep") as sleep, patch.object(driver.time, "monotonic") as clock:
            path = Path(td) / "heartbeat.json"
            proc = Mock(pid=123)
            proc.poll.return_value = None
            for data in (None, "{", "[]", json.dumps(dict(base, stage="prepare")),
                         json.dumps(dict(base, stage="shutdown"))):
                if data is not None:
                    path.write_text(data)
                clock.side_effect = range(5)
                kill.reset_mock()
                with self.assertRaisesRegex(RuntimeError, "no active candidate"):
                    driver._watch_worker(proc, path, "case", args)
                kill.assert_called_once_with(proc.pid, driver.signal.SIGKILL)
            path.write_text(json.dumps(active))
            clock.side_effect = range(4)
            self.assertEqual(driver._watch_worker(proc, path, "case", args), active)
            clock.side_effect = range(4)
            sleep.side_effect = lambda _: path.unlink(missing_ok=True)
            with self.assertRaisesRegex(RuntimeError, "no active candidate"):
                driver._watch_worker(proc, path, "case", args)
            clock.side_effect = range(5)
            kill.reset_mock()
            proc.poll.side_effect = [None, None, None, 0]
            proc.returncode = 0
            path.write_text(json.dumps(active))
            sleep.side_effect = lambda _: path.write_text(json.dumps(dict(active, start_ts=2)))
            self.assertIsNone(driver._watch_worker(proc, path, "case", args))
            kill.assert_not_called()

    def test_worker_l0_spill_l2_anchors_and_resume_validation(self):
        # L0 spill pruning
        metas = _mock_metas()
        k0, k1, k2 = sorted(metas.keys())
        hw = {
            k0: {"spill_bytes": 0},
            k1: {"spill_bytes": 256},
            k2: {"spill_bytes": 64},
        }
        kept, pruned = _prune_by_spill_bytes([k0, k1, k2], metas, hw, max_spill_bytes=128)
        self.assertEqual(kept, [k0, k2])
        self.assertEqual(pruned, [(k1, 256)])

        # L2 adaptive anchor selection
        tokens = [1, 2, 4, 8, 16, 32, 64, 128, 256]
        anchors = _select_log_anchor_indices(tokens, ratio=4.0)
        self.assertEqual([tokens[i] for i in anchors], [1, 4, 16, 64, 256])

        # Resume & non-resume metadata & context filtering
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "raw.csv"
            _write_csv(csv_path, [_make_row(4, k0, 0.35, stage=1)])
            meta = {
                "git_sha": "abc", "extension_sha256": "1111", "cache_mode": "cold",
                "num_cus": NUM_CUS, "min_cos_sim": 0.999, "max_rel_l2": 0.03,
            }
            # Missing .meta.json refuses BOTH resume=True and resume=False on non-empty CSV
            with self.assertRaises(RuntimeError):
                _validate_or_write_run_meta(csv_path, meta, resume=True, force_resume=False, rank=0)
            with self.assertRaises(RuntimeError):
                _validate_or_write_run_meta(csv_path, meta, resume=False, force_resume=False, rank=0)
            # Writing with force_resume or fresh empty CSV succeeds; subsequent matching resume/non-resume succeeds
            _validate_or_write_run_meta(csv_path, meta, resume=False, force_resume=True, rank=0)
            _validate_or_write_run_meta(csv_path, meta, resume=True, force_resume=False, rank=0)
            _validate_or_write_run_meta(csv_path, meta, resume=False, force_resume=False, rank=0)
            # Mismatched cache_mode, min_cos_sim, max_rel_l2, or extension_sha256 refuses resume
            with self.assertRaises(RuntimeError):
                _validate_or_write_run_meta(csv_path, dict(meta, cache_mode="warm"), resume=True, force_resume=False, rank=0)
            with self.assertRaises(RuntimeError):
                _validate_or_write_run_meta(csv_path, dict(meta, min_cos_sim=0.995), resume=False, force_resume=False, rank=0)
            with self.assertRaises(RuntimeError):
                _validate_or_write_run_meta(csv_path, dict(meta, extension_sha256="2222"), resume=True, force_resume=False, rank=0)
            with self.assertRaises(RuntimeError):
                _validate_or_write_run_meta(csv_path, dict(meta, max_rel_l2=0.05), resume=True, force_resume=False, rank=0)

            good_ctx = {
                "arch": ARCH, "num_cus": NUM_CUS, "quant_mode": "wfp4a8", "transport": "ipc",
                "weight_layout": "hipc_n32_tile256_bf8", "buffer_layout": "decode_phased",
                "num_experts": E, "num_ranks": EP, "num_topk": TK, "hidden": H, "intermediate_hidden": IH,
            }
            done_ok, _, _ = _load_resume_state(csv_path, expected_ctx=good_ctx)
            self.assertEqual(len(done_ok), 1)
            done_bad, _, _ = _load_resume_state(csv_path, expected_ctx=dict(good_ctx, num_cus=64))
            self.assertEqual(len(done_bad), 0)

    @unittest.skipUnless(hasattr(_C, "parse_mega_moe_kernel_id"), "MegaMoE tune extension unavailable")
    def test_native_bindings_and_hash_parity(self):
        for act, weight, layout, buffer in (
            ("fp8_e4m3", "fp8_e4m3", "w6_interleave8", "unified_full"),
            ("fp8_e4m3", "fp8_e4m3", "fp8_pair32_sep", "decode_phased"),
            ("int8", "int8", "w6_interleave8", "unified_full"),
            ("int8", "int8", "fp8_pair32_sep", "decode_phased"),
            ("int8", "uint4_packed", "hipc_n32_tile256", "w4a8_local_tile"),
        ):
            self.assertEqual(_C.list_mega_moe_kernels(
                act, weight, layout, buffer, TK, H, IH, E // EP, EP, NUM_CUS,
            ), {})
        if hasattr(_C, "wfp4a8_mega_moe"):
            candidates = _C.list_mega_moe_kernels(
                "fp8_e4m3", "fp4_e2m1_packed", "hipc_n32_tile256_bf8", "decode_phased",
                TK, H, IH, E // EP, EP, NUM_CUS,
            )
            for kid in _cg_mod.BUILTIN_SAFE_FALLBACK_IDS:
                if kid.startswith("wfp4a8_decode."):
                    self.assertIn(kid, candidates)
            for kid, meta in candidates.items():
                self.assertTrue(kid.startswith("wfp4a8_decode."))
                self.assertEqual(meta["scale_mode"], "channelwise_fp32")
                self.assertEqual(meta["spec_hash"], _cg_mod.hash_kernel_id(kid))
            prefill = _C.list_mega_moe_kernels(
                "fp8_e4m3", "fp4_e2m1_packed", "hipc_n32_tile256_bf8", WFP4A8_PREFILL,
                TK, H, IH, E // EP, EP, NUM_CUS,
            )
            formats = ("fp8", "int8", "bf16")
            for bucket, fmt in itertools.product((1024, 8192), formats):
                kid = _prefill_id(bucket, fmt)
                self.assertEqual(prefill[kid]["input_layout"], "k8")
                self.assertEqual(prefill[kid]["return_format"], fmt)
                self.assertEqual(prefill[kid]["spec_hash"], _cg_mod.hash_kernel_id(kid))

            # A kernel ID describes a tile, so verify the complete problem key too.
            handles = set()
            for shape, count in (((6, 5120, 2304, 48, 8), 10), ((6, 5120, 2304, 96, 4), 10),
                                 ((6, 5120, 2304, 48, 4), 10), ((3, 5120, 2304, 48, 8), 6),
                                 ((8, 6144, 2048, 32, 8), 4), ((4, 4096, 2048, 32, 8), 12)):
                metas = _C.list_mega_moe_kernels(
                    "fp8_e4m3", "fp4_e2m1_packed", "hipc_n32_tile256_bf8", WFP4A8_PREFILL,
                    *shape, NUM_CUS,
                )
                self.assertEqual(len(metas), count)
                for kid, m in metas.items():
                    key = tuple(m[k] for k in ("topk", "hidden", "ih", "epr", "nr"))
                    self.assertEqual(key, (0,) * 5 if count == 12 else shape)
                    self.assertEqual(m["spec_hash"], _cg_mod.hash_kernel_id(kid))
                    self.assertEqual(m["weight_cache"], "_cache_" in kid)
                    if m["weight_cache"]:
                        self.assertIn(m["return_format"], ("fp8", "int8") if shape[0] == 6 else ("fp8",))
                        self.assertIn(kid.replace("_cache_", "_"), metas)
                    handles.add(m["handle"])
            self.assertEqual(len(handles), 52)
            _C.build_mega_moe_launch_config("wfp4a8", dict(prepull_experts=0, pull_ctas=0), WFP4A8_PREFILL)
            with self.assertRaises(RuntimeError):
                _C.build_mega_moe_launch_config("wfp4a8", dict(prepull_experts=3), WFP4A8_PREFILL)
        for kid in _mock_metas():
            desc = _C.parse_mega_moe_kernel_id(kid)
            self.assertEqual(desc["canonical_id"], kid)
            self.assertEqual(desc["spec_hash"], _cg_mod.hash_kernel_id(kid))

    @unittest.skipUnless(hasattr(_C, "wfp4a8_mega_moe"), "WFP4A8 extension unavailable")
    def test_prefill_rejects_explicit_tactic(self):
        from deepgemm.mega import fp8_mega_moe, wfp4a8_mega_moe
        from deepgemm.mega.tune import MoeTactic

        import torch
        buf = Mock(mode="wfp4a8", wfp4a8_decode=False, dispatcher=None, _wfp4a8_bucket=0,
                   _wfp4a8_layout="k8", _wfp4a8_rows=0, combine_dtype=None, hidden=H,
                   intermediate_hidden=IH, num_topk=TK, num_experts=E)
        weight = torch.empty((1, 1, IH // 2, 1, 1), dtype=torch.int8)
        args = (torch.empty((0, H)), (weight, 1), (weight, 1), buf)
        for launch, kwargs in ((wfp4a8_mega_moe, {}), (fp8_mega_moe, {"mode": "wfp4a8"})):
            with patch.object(_C, "wfp4a8_mega_moe") as native:
                for tactic in ("explicit", MoeTactic(kernel_id="explicit")):
                    with self.assertRaisesRegex(ValueError, "WFP4A8 Prefill"):
                        launch(*args, tactic=tactic, **kwargs)
                native.assert_not_called()
                launch(*args, **kwargs)
                native.assert_called_once()
                launch(*args, tactic=MoeTactic(kernel_id=""), **kwargs)
                self.assertEqual(native.call_args.args[-3:-1], ("k8", -1))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
    def test_worker_rank_consistency(self):
        import torch
        import torch.distributed as dist

        def gather(by_rank, local):
            by_rank[:] = [local, ["b", "a", "other"]]

        with patch.object(dist, "all_gather_object", gather):
            self.assertEqual(_common_candidates(["local", "a", "b"], 2), ["a", "b"])
            self.assertEqual(_common_candidates([], 2), [])

        with patch.object(dist, "all_reduce") as reduce:
            _check_imbalance_output(torch.empty(0, 4), 1, "empty")
            reduce.assert_called_once()
            for value in (float("nan"), float("inf")):
                with self.assertRaisesRegex(RuntimeError, "kernel=local"):
                    _check_imbalance_output(torch.tensor([value]), 1, "local")
            # Even the empty rank must report a failure on a non-empty peer.
            reduce.side_effect = lambda flag, op: flag.fill_(1)
            with self.assertRaisesRegex(RuntimeError, "kernel=peer"):
                _check_imbalance_output(torch.empty(0, 4), 1, "peer")

    def test_kernel_id_field_widths(self):
        template = "wfp4a8_decode.m16k128_n64x12_w8m7x6_s2x3_c4_pin5_g256"
        for token, limit in (("m16", 65535), ("k128", 65535), ("n64", 65535),
                             ("x12", 65535), ("g256", 65535), ("w8", 255), ("m7", 255),
                             ("x6", 255), ("s2", 255), ("x3", 255), ("c4", 255), ("pin5", 255)):
            prefix = token.rstrip("0123456789")
            valid = template.replace(token, f"{prefix}{limit}")
            invalid = template.replace(token, f"{prefix}{limit + 1}")
            with self.subTest(token=token):
                _cg_mod.parse_kernel_id(valid)
                with self.assertRaises(ValueError):
                    _cg_mod.parse_kernel_id(invalid)
                if hasattr(_C, "parse_mega_moe_kernel_id"):
                    self.assertEqual(_C.parse_mega_moe_kernel_id(valid)["spec_hash"], _cg_mod.hash_kernel_id(valid))
                    with self.assertRaises(ValueError):
                        _C.parse_mega_moe_kernel_id(invalid)

    def test_aot_config_errors(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "configs"
            out = Path(td) / "out.h"
            with self.assertRaises(FileNotFoundError):
                _cg_mod.generate_aot_whitelist(root, out, strict=True)
            root.mkdir()
            with self.assertWarnsRegex(RuntimeWarning, "No MegaMoE tuning tables"):
                self.assertEqual(_cg_mod.generate_aot_whitelist(root, out, strict=True, extra_fallback_ids=()), 0)
            before = out.read_bytes()
            kid = "wfp4a8_decode.m16k128_n128x128_w4_s2_c4"
            (root / "good.json").write_text(json.dumps({"buckets": {"1": {"kernel_id": kid}}}))
            for data in (b"{", b"\xff", b'{"buckets": []}'):
                (root / "bad.json").write_bytes(data)
                with self.assertRaisesRegex(ValueError, "bad.json"):
                    _cg_mod.generate_aot_whitelist(root, out, strict=True)
                self.assertEqual(out.read_bytes(), before)
                with self.assertWarnsRegex(RuntimeWarning, "bad.json"):
                    entries = _cg_mod.collect_whitelist_entries(root, extra_fallback_ids=())
                self.assertEqual([entry[-1] for entry in entries], [kid])

    def test_aot_whitelist_codegen(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cfg_dir = td / "configs" / ARCH / "wfp4a8" / "ipc" / "hipc_n32_tile256_bf8"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            k_sel = "wfp4a8_decode.m16k128_n128x128_w4_s2_c4"
            k_fb = "wfp4a8_decode.m16k128_n128x256_w4_s2_c4"
            (cfg_dir / f"E{E}_EP{EP}_TK{TK}_H{H}_IH{IH}_CU{NUM_CUS}.json").write_text(json.dumps({
                "schema_version": 2,
                "meta": {"num_cus": NUM_CUS, "shape": {"num_topk": TK, "hidden": H, "intermediate_hidden": IH}},
                "buckets": {
                    "0.125": {"kernel_id": "", "launch": {}, "mode": "cpp_fallback"},
                    "0.5": {"kernel_id": k_sel, "launch": {}, "fallbacks": [{"kernel_id": k_fb, "launch": {}}]},
                },
            }), encoding="utf-8")
            out_h = td / "generated_mega_aot_whitelist.h"
            with self.assertWarnsRegex(RuntimeWarning, "empty"):
                self.assertEqual(_cg_mod.generate_aot_whitelist(td / "empty", out_h, extra_fallback_ids=()), 0)
            (td / "empty").mkdir()
            self.assertEqual(_cg_mod.generate_aot_whitelist(td / "empty", out_h), len(_cg_mod.BUILTIN_SAFE_FALLBACK_IDS))
            k_safe = "wfp4a8_decode.m16k128_n256x256_w4_s2_c4"
            n = _cg_mod.generate_aot_whitelist(td / "configs", out_h, extra_fallback_ids=(k_safe,))
            self.assertEqual(n, 5)
            text = out_h.read_text(encoding="utf-8")
            self.assertIn(f"0x{_cg_mod.hash_kernel_id(k_sel):016x}ULL", text)
            self.assertIn(f"0x{_cg_mod.hash_kernel_id(k_fb):016x}ULL", text)
            self.assertIn(f"0x{_cg_mod.hash_kernel_id(k_safe):016x}ULL", text)
            self.assertIn("constexpr bool aot_kernel_enabled(", text)

    def test_all_failed_bucket_provenance_and_comm_launch_validation(self):
        # 1) Push only accepts the compiled grid and CTA count.
        disp = MegaMoeDispatcher(
            contract=InitContract(
                quant_mode="wfp4a8",
                weight_layout="hipc_n32_tile256_bf8",
                buffer_layout="decode_phased",
                transport="ipc",
                scale_mode="channelwise_fp32",
            ),
            arch=ARCH,
            num_cus=NUM_CUS,
            num_experts=E,
            num_ranks=EP,
            num_topk=TK,
            hidden=H,
            intermediate_hidden=IH,
            num_max_tokens_per_rank=256,
            pool_tokens=0,
            ring_pool_tokens=0,
            kernel_metas=_mock_metas(),
            build_launch_config=None,
            config_root=Path("/nonexistent_cfg_root"),
        )
        kid = "wfp4a8_decode.m16k128_n128x128_w4_s2_c4"  # grid = 72 * 4 = 288
        self.assertTrue(disp._launch_is_supported(kid, {"grid_size": 288, "ctas_per_cu": 4}))
        self.assertTrue(disp._launch_is_supported(kid, {"split_k_threshold": -1}))
        self.assertTrue(disp._launch_is_supported(kid, {"split_k_threshold": 0}))
        self.assertTrue(disp._launch_is_supported(kid, {"split_k_threshold": 144}))
        self.assertFalse(disp._launch_is_supported(kid, {"split_k_threshold": -2}))
        self.assertFalse(disp._launch_is_supported(kid, {"split_k_threshold": True}))
        self.assertTrue(disp._launch_is_supported(kid, {"fused_preprocess": -1}))
        self.assertTrue(disp._launch_is_supported(kid, {"fused_preprocess": 0}))
        self.assertTrue(disp._launch_is_supported(kid, {"fused_preprocess": 1}))
        self.assertFalse(disp._launch_is_supported(kid, {"fused_preprocess": -2}))
        self.assertFalse(disp._launch_is_supported(kid, {"fused_preprocess": 2}))
        self.assertFalse(disp._launch_is_supported(kid, {"fused_preprocess": True}))
        self.assertFalse(disp._launch_is_supported(kid, {"overlap_threshold": 256, "pull_blocks": 48}))
        self.assertFalse(disp._launch_is_supported(kid, {"pull_blocks": 288}))
        self.assertFalse(disp._launch_is_supported(kid, {"pull_blocks": -1}))
        self.assertFalse(disp._launch_is_supported(kid, {"overlap_threshold": -10}))

        # 2) All-failed bucket emits explicit cpp_fallback without IndexError & inherits .meta.json provenance
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            csv_p = td / "raw.csv"
            meta_p = td / "raw.meta.json"
            meta_p.write_text(json.dumps({
                "git_sha": "deadbee",
                "extension_sha256": "abc123def456",
            }), encoding="utf-8")
            with csv_p.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                w.writeheader()
                # T=8 OK
                for k, sc in (("__cpp_heuristic__", 0.50), (kid, 0.45)):
                    w.writerow({
                        "case_name": "c0", "arch": ARCH, "num_cus": NUM_CUS,
                        "quant_mode": "wfp4a8", "transport": "ipc",
                        "weight_layout": "hipc_n32_tile256_bf8", "buffer_layout": "decode_phased",
                        "num_experts": E, "num_ranks": EP, "num_topk": TK, "hidden": H,
                        "intermediate_hidden": IH, "tokens": 8, "expected_tokens_per_expert": 1.0,
                        "kernel_id": k, "launch_json": "{}", "stage": 1, "status": "OK",
                        "cos_sim": 0.9999, "rel_l2": 0.005, "max_abs": 0.01,
                        "med_balanced_ms": sc, "med_skew_ms": sc, "score_ms": sc,
                        "num_regs": 100, "spill_bytes": 0, "max_occ_per_cu": 4,
                    })
                # T=16 ALL INVALID_ACC (even heuristic)
                for k in ("__cpp_heuristic__", kid):
                    w.writerow({
                        "case_name": "c0", "arch": ARCH, "num_cus": NUM_CUS,
                        "quant_mode": "wfp4a8", "transport": "ipc",
                        "weight_layout": "hipc_n32_tile256_bf8", "buffer_layout": "decode_phased",
                        "num_experts": E, "num_ranks": EP, "num_topk": TK, "hidden": H,
                        "intermediate_hidden": IH, "tokens": 16, "expected_tokens_per_expert": 2.0,
                        "kernel_id": k, "launch_json": "{}", "stage": 1, "status": "INVALID_ACC",
                        "cos_sim": 0.5, "rel_l2": 0.9, "max_abs": 10.0,
                        "med_balanced_ms": "", "med_skew_ms": "", "score_ms": "",
                        "num_regs": 100, "spill_bytes": 0, "max_occ_per_cu": 4,
                    })
            paths = aggregate_csv(csv_p, td / "out_cfg")
            exact_p = td / "out_cfg" / ARCH / "wfp4a8" / "ipc" / "hipc_n32_tile256_bf8" / "decode_phased" / f"E{E}_EP{EP}_TK{TK}_H{H}_IH{IH}_CU{NUM_CUS}.json"
            self.assertIn(exact_p, paths)
            doc = json.loads(exact_p.read_text(encoding="utf-8"))
            self.assertEqual(doc["meta"]["git_sha"], "deadbee")
            self.assertEqual(doc["meta"]["extension_sha256"], "abc123def456")
            self.assertEqual(doc["buckets"]["2.0"]["mode"], "cpp_fallback")
            self.assertEqual(doc["buckets"]["1.0"]["kernel_id"], kid)


    def test_wfp4a8_unified_expand_and_crossover_policy(self):
        import driver as tune_driver

        cfg = {"quant_mode": "wfp4a8", "buffer_layout": "auto", "transport": "ipc"}
        cases = [{
            "name": "v41_ep8_unified",
            "num_experts": E, "num_ranks": EP, "num_topk": TK, "hidden": H, "intermediate_hidden": IH,
            "prefill_min_tokens": 256,
            "tokens": [1, 16, 128, 256, 512, 1024],
        }]
        expanded = tune_driver.expand_unified_cases(cfg, cases)
        self.assertEqual(expanded[0]["buffer_layout"], "decode_phased")
        self.assertEqual(expanded[0]["tokens"], [1, 16, 128, 256, 512])
        pre_cases = [c for c in expanded if c["buffer_layout"] == "wfp4a8_prefill"]
        self.assertEqual([c["capacity"] for c in pre_cases], [256, 512, 1024])
        self.assertEqual(pre_cases[-1]["tokens"], [256, 512, 1024])

        # Unified CSV with both decode_phased and wfp4a8_prefill emits both tables + crossover init_policy_CU72.json
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            csv_p = td / "unified.csv"
            cfg_root = td / "configs"
            rep_md = td / "report.md"
            k_dec = "wfp4a8_decode.m16k128_n512x256_w8_s2_c2"
            k_pre = _prefill_id(1024)
            with csv_p.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                w.writeheader()
                # Decode wins at T=128 (0.40ms), loses to Prefill at T=256 (0.75ms vs 0.60ms) and T=512 (1.30ms vs 0.78ms)
                for tok, dec_ms in ((128, 0.40), (256, 0.75), (512, 1.30)):
                    epe = round(tok * EP * TK / E, 6)
                    for kid, sc in (("__cpp_heuristic__", dec_ms + 0.05), (k_dec, dec_ms)):
                        w.writerow({
                            "case_name": "u__decode", "arch": ARCH, "num_cus": NUM_CUS,
                            "quant_mode": "wfp4a8", "transport": "ipc",
                            "weight_layout": "hipc_n32_tile256_bf8", "buffer_layout": "decode_phased",
                            "num_experts": E, "num_ranks": EP, "num_topk": TK, "hidden": H,
                            "intermediate_hidden": IH, "tokens": tok, "expected_tokens_per_expert": epe,
                            "kernel_id": kid, "launch_json": "{}", "stage": 1, "status": "OK",
                            "cos_sim": 0.9999, "rel_l2": 0.005, "med_balanced_ms": sc, "med_skew_ms": sc,
                            "score_ms": sc, "num_regs": 160, "spill_bytes": 0, "max_occ_per_cu": 2,
                        })
                for tok, cap, pre_ms in ((256, 256, 0.60), (512, 512, 0.78)):
                    epe = round(tok * EP * TK / E, 6)
                    for kid, sc in (("__cpp_heuristic__", pre_ms + 0.05), (k_pre, pre_ms)):
                        w.writerow({
                            "case_name": f"u__prefill_cap{cap}", "arch": ARCH, "num_cus": NUM_CUS,
                            "quant_mode": "wfp4a8", "transport": "ipc",
                            "weight_layout": "hipc_n32_tile256_bf8", "buffer_layout": "wfp4a8_prefill",
                            "num_experts": E, "num_ranks": EP, "num_topk": TK, "hidden": H,
                            "intermediate_hidden": IH, "tokens": tok, "expected_tokens_per_expert": epe,
                            "kernel_id": kid, "launch_json": "{}", "stage": 1, "status": "OK",
                            "cos_sim": 0.9999, "rel_l2": 0.005, "med_balanced_ms": sc, "med_skew_ms": sc,
                            "score_ms": sc, "num_regs": 170, "spill_bytes": 0, "max_occ_per_cu": 2,
                            "capacity": cap, "input_bucket": 1024, "return_format": "fp8", "l1_ngroup": 1,
                        })
            aggregate_csv(csv_p, cfg_root, require_baseline=True, report_path=rep_md)
            pol_path = cfg_root / ARCH / "wfp4a8" / "ipc" / f"init_policy_CU{NUM_CUS}.json"
            self.assertTrue(pol_path.is_file())
            pol = json.loads(pol_path.read_text(encoding="utf-8"))
            rules = pol["shape_policies"][f"TK{TK}_H{H}_IH{IH}"]["rules"]
            self.assertEqual(len(rules), 2)
            self.assertEqual(rules[0]["buffer_layout"], "decode_phased")
            self.assertEqual(rules[0]["max_tokens_per_rank"], 128)
            self.assertEqual(rules[1]["buffer_layout"], "wfp4a8_prefill")
            self.assertIsNone(rules[1]["max_tokens_per_rank"])
            self.assertEqual(
                resolve_init_contract("wfp4a8", "ipc", ARCH, NUM_CUS, TK, H, IH, 128, config_root=cfg_root).buffer_layout,
                "decode_phased",
            )
            self.assertEqual(
                resolve_init_contract("wfp4a8", "ipc", ARCH, NUM_CUS, TK, H, IH, 256, config_root=cfg_root).buffer_layout,
                "wfp4a8_prefill",
            )
            self.assertIn("WFP4A8 Phase Crossover", rep_md.read_text(encoding="utf-8"))

    def test_wfp4a8_review_fixes(self):
        import driver as tune_driver
        from aggregate_configs import _build_init_policy_rules

        # 1) Trailing rule invariant + 64-alignment in _build_init_policy_rules
        rules = _build_init_policy_rules(
            {
                128: {("hipc_n32_tile256_bf8", "decode_phased"): 0.3},
                300: {("hipc_n32_tile256_bf8", "decode_phased"): 0.5},
            },
            scale_mode="channelwise_fp32",
            enforce_wfp4a8_invariants=True,
        )
        self.assertEqual(len(rules), 2)
        self.assertEqual(rules[0]["buffer_layout"], "decode_phased")
        self.assertEqual(rules[0]["max_tokens_per_rank"], 320)  # 300 aligned up to 64
        self.assertEqual(rules[1]["buffer_layout"], "wfp4a8_prefill")
        self.assertIsNone(rules[1]["max_tokens_per_rank"])

        # 2) Gap token detection in expand_unified_cases
        with self.assertRaisesRegex(ValueError, "uncovered token"):
            tune_driver.expand_unified_cases(
                {"quant_mode": "wfp4a8", "buffer_layout": "auto"},
                [{
                    "name": "gap_case",
                    "num_experts": E, "num_ranks": EP, "num_topk": TK,
                    "hidden": H, "intermediate_hidden": IH,
                    "decode_max_tokens": 128, "prefill_min_tokens": 512,
                    "tokens": [64, 256, 1024],
                }],
            )

        # 3) capacity=0 consistency with vs without policy file
        c_no_pol = resolve_init_contract(
            "wfp4a8", "ipc", ARCH, NUM_CUS, TK, H, IH, 0, config_root=Path("/nonexistent_cfg")
        )
        c_with_pol = resolve_init_contract("wfp4a8", "ipc", ARCH, NUM_CUS, TK, H, IH, 0)
        self.assertEqual(c_no_pol.buffer_layout, c_with_pol.buffer_layout)
        self.assertEqual(c_with_pol.buffer_layout, "decode_phased")

    def test_autotune_framework_hardening(self):
        import subprocess
        import driver as tune_driver
        import worker_bench as wb
        from runners import Wfp4a8DecodeRunner
        from deepgemm.mega.tune import MoeTactic
        from deepgemm.mega.tune.policy import (
            WFP4A8_DECODE_MAX_TOKENS,
            WFP4A8_FUSED_PREPROCESS_MAX_TOKENS,
        )

        # 1) Single-source constants & fused_preprocess fail-fast without inputs
        self.assertEqual(WFP4A8_DECODE_MAX_TOKENS, 512)
        self.assertEqual(WFP4A8_FUSED_PREPROCESS_MAX_TOKENS, 64)
        self.assertEqual(wb.WFP4A8_FUSED_PREPROCESS_MAX_TOKENS, 64)
        runner = Wfp4a8DecodeRunner()
        fused_tactic = MoeTactic(kernel_id="k", launch={"fused_preprocess": 1})
        with self.assertRaisesRegex(ValueError, "requires inputs"):
            runner.launch(Mock(), Mock(), (Mock(), Mock()), Mock(), 10.0, fused_tactic, inputs=None)

        # 2) _sample_cv helper
        self.assertEqual(wb._sample_cv([1.0]), 0.0)
        self.assertAlmostEqual(wb._sample_cv([1.0, 1.0, 1.0]), 0.0)
        self.assertGreater(wb._sample_cv([1.0, 1.5, 2.0]), 0.2)

        # 3) VRAM idle guard rejects low-util GPU with high VRAM used
        smi_vram_busy = (
            "HCU[0] : HCU use (%): 1.4\n"
            "HCU[0] : vram Total Memory (MiB): 98288\n"
            "HCU[0] : vram Total Used Memory (MiB): 8147\n"
        )
        self.assertEqual(tune_driver._parse_gpu_vram_mib(smi_vram_busy), {0: 8147.0})
        with patch.dict(os.environ, HIP_VISIBLE_DEVICES="0"), patch.object(tune_driver.time, "sleep"), \
                patch.object(tune_driver.subprocess, "check_output", return_value=smi_vram_busy):
            with self.assertRaisesRegex(RuntimeError, "vram > 2048 MiB"):
                tune_driver._check_gpus_idle(1, False, max_vram_mib=2048.0)
            tune_driver._check_gpus_idle(1, False, max_vram_mib=0.0)
        # Missing VRAM reading must fail closed when max_vram_mib > 0
        with patch.dict(os.environ, HIP_VISIBLE_DEVICES="0"), patch.object(tune_driver.time, "sleep"), \
                patch.object(tune_driver.subprocess, "check_output", return_value="HCU[0] : HCU use (%): 0.0\n"):
            with self.assertRaisesRegex(RuntimeError, "no VRAM reading"):
                tune_driver._check_gpus_idle(1, False, max_vram_mib=2048.0)
            tune_driver._check_gpus_idle(1, False, max_vram_mib=0.0)

        # 4) Watchdog handles TimeoutExpired on proc.wait after SIGKILL cleanly
        with tempfile.TemporaryDirectory() as td, patch.object(tune_driver.os, "killpg"), \
                patch.object(tune_driver.time, "sleep"), \
                patch.object(tune_driver.time, "monotonic", side_effect=[0.0, 1.0, 4.0]):
            hb_path = Path(td) / "hb.json"
            hb_path.write_text(json.dumps({
                "case_name": "c", "start_ts": 1, "stage": "stage1_acc", "kernel_id": "k", "tokens": 8,
            }))
            proc = Mock(pid=999)
            proc.poll.return_value = None
            proc.wait.side_effect = subprocess.TimeoutExpired(cmd="worker", timeout=10)
            args = Mock(startup_timeout=3, candidate_timeout=2)
            hb = tune_driver._watch_worker(proc, hb_path, "c", args)
            self.assertEqual(hb["kernel_id"], "k")

        # 5) partial_run protects DEFAULT/init_policy, skip_bad_rows tolerates bad row,
        #    NOISY badge emitted for high CV, and mismatched includes_preprocess skipped in crossover
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            csv_path = root / "raw.csv"
            rep_path = root / "report.md"
            rows = [
                _make_row(64, "__cpp_heuristic__", 0.50, bal_cv=0.01, skew_cv=0.01, includes_preprocess=1),
                _make_row(64, "wfp4a8_decode.m64k128_n512x512_w8_s2_c2", 0.45, bal_cv=0.12, skew_cv=0.02, includes_preprocess=1),
                dict(
                    _make_row(64, _prefill_id(1024), 0.40, buffer_layout=WFP4A8_PREFILL,
                              capacity=64, input_bucket=1024, return_format="fp8", l1_ngroup=1),
                    bal_cv=0.01, skew_cv=0.01, includes_preprocess=0,
                ),
                dict(
                    _make_row(256, "__cpp_heuristic__", 0.70, bal_cv=0.01, skew_cv=0.01, includes_preprocess=0),
                ),
                dict(
                    _make_row(256, "wfp4a8_decode.m64k128_n512x512_w8_s2_c2", 0.65, bal_cv=0.01, skew_cv=0.01, includes_preprocess=0),
                ),
                dict(
                    _make_row(256, "__cpp_heuristic__", 0.70, buffer_layout=WFP4A8_PREFILL,
                              capacity=256, input_bucket=1024, return_format="fp8", l1_ngroup=1),
                    bal_cv=0.01, skew_cv=0.01, includes_preprocess=0,
                ),
                dict(
                    _make_row(256, _prefill_id(1024), 0.58, buffer_layout=WFP4A8_PREFILL,
                              capacity=256, input_bucket=1024, return_format="fp8", l1_ngroup=1),
                    bal_cv=0.01, skew_cv=0.01, includes_preprocess=0,
                ),
                # Malformed prefill row (capacity not multiple of 64)
                dict(
                    _make_row(256, _prefill_id(1024), 0.50, buffer_layout=WFP4A8_PREFILL,
                              capacity=100, input_bucket=1024, return_format="fp8", l1_ngroup=1),
                    bal_cv=0.01, skew_cv=0.01, includes_preprocess=0,
                ),
                # Missing required expected_tokens_per_expert field
                dict(
                    _make_row(256, _prefill_id(1024), 0.50, buffer_layout=WFP4A8_PREFILL,
                              capacity=256, input_bucket=1024, return_format="fp8", l1_ngroup=1),
                    expected_tokens_per_expert="",
                ),
            ]
            _write_csv(csv_path, rows)
            with self.assertRaises(ValueError):
                aggregate_csv(csv_path, root, require_baseline=False)

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                paths_partial = aggregate_csv(
                    csv_path, root, require_baseline=False, report_path=rep_path,
                    skip_bad_rows=True, partial_run=True,
                )
            self.assertFalse(any("DEFAULT_CU" in p.name or "init_policy_CU" in p.name for p in paths_partial))
            self.assertTrue(any("mismatched includes_preprocess" in str(w.message) for w in caught))
            self.assertTrue(any("Skipping malformed CSV row" in str(w.message) for w in caught))
            rep_text = rep_path.read_text(encoding="utf-8")
            self.assertIn("NOISY cv=0.12", rep_text)
            self.assertIn("skipped 2 malformed CSV row", rep_text)

        # 6) Python _launch_is_supported <-> C++ build_mega_moe_launch_config parity for WFP4A8 Decode
        if hasattr(_C, "build_mega_moe_launch_config"):
            meta = {"handle": 0, "bm": 32, "ctas_per_cu": 2, "supported_ndisp": []}
            contract = InitContract("wfp4a8", "hipc_n32_tile256_bf8", "decode_phased", "ipc", "channelwise_fp32")
            disp = MegaMoeDispatcher(
                arch=ARCH, num_cus=NUM_CUS, contract=contract,
                num_experts=E, num_ranks=EP, num_topk=TK, hidden=H, intermediate_hidden=IH,
                num_max_tokens_per_rank=128, pool_tokens=0, ring_pool_tokens=0,
                kernel_metas={"wfp4a8_decode.m32k128_n512x256_w8_s2_c2": meta},
                build_launch_config=_C.build_mega_moe_launch_config,
                config_root=Path("/nonexistent_cfg"),
            )
            for launch, expected_ok in (
                ({}, True),
                ({"split_k_threshold": 0, "fused_preprocess": 1}, True),
                ({"split_k_threshold": -1, "fused_preprocess": 0, "enable_ragg": 1}, True),
                ({"enable_ragg": 0}, True),
                ({"enable_ragg": -1}, True),
                ({"enable_ragg": 2}, False),
                ({"fused_preprocess": 2}, False),
                ({"fused_preprocess": -2}, False),
                ({"num_dispatch_ctas": 4}, False),
            ):
                py_ok = disp._launch_is_supported("wfp4a8_decode.m32k128_n512x256_w8_s2_c2", launch)
                self.assertEqual(py_ok, expected_ok, f"launch={launch}")
                if expected_ok:
                    cfg = _C.build_mega_moe_launch_config("wfp4a8", launch)
                    self.assertIsNotNone(cfg)

if __name__ == "__main__":
    unittest.main(verbosity=2)
