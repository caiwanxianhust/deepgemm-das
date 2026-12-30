# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Stateless Tier-1 InitContract policy resolver & layout fingerprint helpers.

Resolves immutable initialization contracts (weight_layout, buffer_layout) consistently
across two-phase lifecycles (e.g. sglang-das packing weights at model-load time before
SymmBuffer is created on first forward).

The resolver currently supports WFP4A8 only. It looks up the CU-specific
init policy, then the shared policy, then the built-in decode contract.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import warnings

from .dispatcher import InitContract

WFP4A8_DECODE_WEIGHT_LAYOUT = "hipc_n32_tile256_bf8"
WFP4A8_DECODE_SCALE_MODE = "channelwise_fp32"
WFP4A8_DECODE_MAX_TOKENS = 512
WFP4A8_FUSED_PREPROCESS_MAX_TOKENS = 64
WFP4A8_PREFILL_BUFFER_LAYOUT = "wfp4a8_prefill"


def _default_contract(
    quant_mode: str,
    transport: str,
    num_max_tokens_per_rank: int = 0,
) -> InitContract:
    if quant_mode == "wfp4a8":
        if num_max_tokens_per_rank > WFP4A8_DECODE_MAX_TOKENS:
            return InitContract(
                quant_mode="wfp4a8",
                weight_layout=WFP4A8_DECODE_WEIGHT_LAYOUT,
                buffer_layout=WFP4A8_PREFILL_BUFFER_LAYOUT,
                transport=transport,
                scale_mode=WFP4A8_DECODE_SCALE_MODE,
            )
        return InitContract(
            quant_mode="wfp4a8",
            weight_layout=WFP4A8_DECODE_WEIGHT_LAYOUT,
            buffer_layout="decode_phased",
            transport=transport,
            scale_mode=WFP4A8_DECODE_SCALE_MODE,
        )
    raise ValueError(f"Unsupported quant_mode for InitContract: {quant_mode!r}")


def _env_override_contract(
    quant_mode: str,
    transport: str,
    num_max_tokens_per_rank: int,
    decode: Optional[bool] = None,
) -> Optional[InitContract]:
    # Explicit phase overrides bypass policy tables:
    #   decode=False -> pin BM64 Prefill even at small capacities
    #   decode=True  -> pin Push Decode (capped by C++ buffer limit WFP4A8_DECODE_MAX_TOKENS)
    #   decode=None  -> auto-select from init_policy_CU<cu>.json / init_policy.json
    if quant_mode == "wfp4a8":
        if decode is False:
            return InitContract(
                quant_mode=quant_mode, transport=transport,
                weight_layout=WFP4A8_DECODE_WEIGHT_LAYOUT,
                buffer_layout=WFP4A8_PREFILL_BUFFER_LAYOUT,
                scale_mode=WFP4A8_DECODE_SCALE_MODE,
            )
        if decode is True:
            if num_max_tokens_per_rank > WFP4A8_DECODE_MAX_TOKENS:
                raise ValueError(
                    f"WFP4A8 decode explicitly requested for capacity={num_max_tokens_per_rank}, "
                    f"exceeding hardware decode limit {WFP4A8_DECODE_MAX_TOKENS}"
                )
            return InitContract(
                quant_mode=quant_mode, transport=transport,
                weight_layout=WFP4A8_DECODE_WEIGHT_LAYOUT,
                buffer_layout="decode_phased",
                scale_mode=WFP4A8_DECODE_SCALE_MODE,
            )
    return None
def _lookup_policy_file(
    config_root: Path,
    arch: str,
    num_cus: int,
    quant_mode: str,
    transport: str,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_max_tokens_per_rank: int,
) -> Optional[Tuple[str, str, Optional[str]]]:
    if not arch:
        return None
    base = config_root / arch / quant_mode / transport
    candidates = []
    if num_cus > 0:
        candidates.append(base / f"init_policy_CU{num_cus}.json")
    candidates.append(base / "init_policy.json")

    shape_key = f"TK{num_topk}_H{hidden}_IH{intermediate_hidden}"
    for path in candidates:
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("top-level JSON must be an object")
            shape_policies = data.get("shape_policies", {})
            if not isinstance(shape_policies, dict):
                raise ValueError("'shape_policies' must be an object")
            pol = shape_policies.get(shape_key) or shape_policies.get("DEFAULT")
            if not isinstance(pol, dict):
                continue
            rules = pol.get("rules", [])
            if not isinstance(rules, list):
                raise ValueError("'rules' must be a list")
            for rule in rules:
                if not isinstance(rule, dict):
                    continue
                max_t = rule.get("max_tokens_per_rank")
                # capacity <= 0 means unspecified/minimum: match the first finite rule
                # (consistent with _default_contract returning decode_phased).
                if (
                    max_t is None
                    or num_max_tokens_per_rank <= 0
                    or num_max_tokens_per_rank <= int(max_t)
                ):
                    wl = str(rule.get("weight_layout", "")).strip()
                    bl = str(rule.get("buffer_layout", "")).strip()
                    if wl and bl:
                        scale_mode = rule.get("scale_mode")
                        return wl, bl, str(scale_mode).strip() if scale_mode else None
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
            warnings.warn(
                f"[MegaMoE Policy] Ignoring unreadable/corrupted init policy {path}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            continue
    return None


def resolve_init_contract(
    quant_mode: str,
    transport: str = "ipc",
    arch: str = "",
    num_cus: int = 0,
    num_topk: int = 0,
    hidden: int = 0,
    intermediate_hidden: int = 0,
    num_max_tokens_per_rank: int = 0,
    config_root: Optional[Path] = None,
    decode: Optional[bool] = None,
) -> InitContract:
    """Resolve explicit phase > CU-specific policy > defaults.

    For WFP4A8:
      - ``decode=False`` pins the BM64 Prefill contract (``wfp4a8_prefill``).
      - ``decode=True`` pins Push Decode (``decode_phased``, capped at
        ``WFP4A8_DECODE_MAX_TOKENS``).
      - ``decode=None`` consults ``init_policy_CU<cu>.json`` / ``init_policy.json``
        to auto-select Decode vs Prefill by tuned capacity crossover.
    CU filenames are formed dynamically from ``num_cus``.
    """
    if quant_mode != "wfp4a8":
        raise ValueError(f"Unsupported quant_mode for InitContract: {quant_mode!r}")
    env_contract = _env_override_contract(quant_mode, transport, num_max_tokens_per_rank, decode)
    if env_contract is not None:
        return env_contract
    cfg_root = (
        Path(config_root)
        if config_root is not None
        else Path(__file__).resolve().parent.parent / "configs"
    )
    pol = _lookup_policy_file(
        cfg_root, arch, num_cus, quant_mode, transport,
        num_topk, hidden, intermediate_hidden, num_max_tokens_per_rank,
    )
    if pol is not None:
        wl, bl, scale_mode = pol
        if scale_mode is None and quant_mode == "wfp4a8" and wl == WFP4A8_DECODE_WEIGHT_LAYOUT:
            scale_mode = WFP4A8_DECODE_SCALE_MODE
        return InitContract(
            quant_mode=quant_mode,
            weight_layout=wl,
            buffer_layout=bl,
            transport=transport,
            scale_mode=scale_mode,
        )

    return _default_contract(quant_mode, transport, num_max_tokens_per_rank)


def stamp_weight_layout(tensor: Any, weight_layout: str) -> Any:
    """Attach a lightweight contract layout fingerprint onto a packed weight tensor."""
    if tensor is not None:
        setattr(tensor, "_mega_weight_layout", weight_layout)
    return tensor


def verify_weight_layout(tensor: Any, expected_layout: str, tensor_name: str = "weight") -> None:
    """Verify a packed weight tensor's layout fingerprint matches SymmBuffer's InitContract."""
    actual = getattr(tensor, "_mega_weight_layout", None)
    if actual is not None and actual != expected_layout:
        raise RuntimeError(
            f"MegaMoE InitContract mismatch on {tensor_name}: packed weight layout is "
            f"{actual!r}, but SymmBuffer expects {expected_layout!r}. Ensure weight packing "
            "and SymmBuffer creation use matching resolve_init_contract(...) settings."
        )
