# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""WFP4A8 Prefill configuration, weight cache and execution."""

import os
from typing import NamedTuple

import torch

from .tune import MoeTactic, stamp_weight_layout, verify_weight_layout
from .tune.policy import WFP4A8_DECODE_WEIGHT_LAYOUT


# Manual D/E/P or grid settings bypass offline tactics. NG1 itself is also
# used by the offline worker and does not disable the dispatcher.
LAUNCH_OVERRIDES = ("W4A8_GRID", "W4A8_NDISP", "W4A8_L1_PREPULL_EXPERTS", "W4A8_L1_PULL_SMS")


class PrefillConfig(NamedTuple):
    """Input layout and execution path are independent of the serialized table key."""

    layout: str = ""
    specialized: bool = False
    bucket: int = 0
    tunable: bool = False


def resolve_config(native, shape, combine_dtype) -> PrefillConfig:
    """Resolve the input order, schema-v2 bucket and access to offline tactics."""
    if not hasattr(native, "wfp4a8_prefill_config") or not hasattr(native, "wfp4a8_mega_moe"):
        raise RuntimeError("WFP4A8 MegaMoE requires a current extension with DG_MEGA_BUILD_WFP4A8=1.")
    if combine_dtype not in (None, "fp8", "int8", "bf16"):
        raise ValueError("WFP4A8 Prefill combine_dtype must be fp8, int8 or bf16")
    if os.environ.get("DG_EXPERIMENT_WFP4A8_PACKED8") == "0":
        raise ValueError("WFP4A8 Prefill requires BF8 Packed8 weights. Unset DG_EXPERIMENT_WFP4A8_PACKED8=0.")

    layout, specialized, bucket = native.wfp4a8_prefill_config(*shape)
    manual = any(os.environ.get(k, "").strip() for k in LAUNCH_OVERRIDES)
    if os.environ.get("DG_MEGA_TACTIC", "").strip():
        if manual:
            raise ValueError("DG_MEGA_TACTIC conflicts with WFP4A8 Prefill manual launch overrides")
        if not specialized:
            raise ValueError("DG_MEGA_TACTIC requires a matching WFP4A8 Prefill specialization")
    return PrefillConfig(layout, specialized, bucket, tunable=specialized and not manual)


def cache_weight(weight: torch.Tensor, *, gate_up: bool) -> torch.Tensor:
    """Plane 0 preserves Packed8. Plane 1 holds the BF8 fragments for waves 4..7."""
    # Each cached tile spans 512 output channels and 64 input channels.
    if weight.shape[1] % 512 or weight.shape[2] % 32:
        raise ValueError("WFP4A8 weight cache requires complete N512 x K64 tiles")
    result = weight.new_empty((2, *weight.shape))
    result[0].copy_(weight)
    raw = weight.view(torch.uint8)
    if gate_up:
        # L1 groups the gate and up tiles separately, L2 pairs consecutive tiles.
        tiles = raw.view(-1, 2, 8, 64, 2, 2, 4).transpose(1, 2)
    else:
        tiles = raw.view(-1, 8, 2, 64, 2, 2, 4)
    expanded = result[1].view(torch.uint8).view(-1, 4, 2, 2, 64, 2, 2, 4)
    # Packed8 uses bits 7,3,2,1 for the first BF8 code. The second code is
    # bit-reversed across the whole dword, including the order of its bytes.
    reverse = torch.tensor([int(format(i, "08b")[::-1], 2) & 0x8E for i in range(256)],
                           dtype=torch.uint8, device=weight.device)
    for start in range(0, tiles.size(0), 256):
        # [tile, wave, gate/up or N half, K32, lane, N fragment, byte]
        part = tiles[start:start + 256, 4:].transpose(3, 5).transpose(4, 5)
        dst = expanded[start:start + 256]
        dst[..., 0, :].copy_(part & 0x8E)
        dst[..., 1, :].copy_(reverse[part.long()].flip(-1))
    return result


def decode_planes(l1, l2):
    """Expose the original Packed8 planes to Decode without changing its ABI."""
    planes = []
    for weight in (l1, l2):
        if weight.dim() != 6 or weight.size(0) != 2 or not weight.is_contiguous():
            raise ValueError("WFP4A8 cache requires matching contiguous two-plane weights")
        planes.append(stamp_weight_layout(weight[0], WFP4A8_DECODE_WEIGHT_LAYOUT))
    return planes


def preprocess(native, sym_buffer, x_bf16, topk_idx, topk_weights, num_tokens):
    native.mega_moe_preprocess_fp8(
        x_bf16, topk_idx, topk_weights, sym_buffer.x, sym_buffer.x_sf,
        sym_buffer.topk_idx, sym_buffer.topk_weights, int(num_tokens), sym_buffer._wfp4a8_layout,
    )
    # Zero rows still participate in the same protocol as nonempty ranks.
    sym_buffer._wfp4a8_rows = int(num_tokens)


def validate_forward(sym_buffer, l1_weights, l2_weights, fast_math, tokens, tactic):
    """Validate the tensor contract and decide whether to query the dispatcher."""
    # Manual input starts in linear order. A BF16 fallback after preprocess
    # still needs the actual layout written to the buffer.
    rows = sym_buffer._wfp4a8_rows
    if rows is not None and rows != tokens:
        raise ValueError(f"WFP4A8 preprocess wrote {rows} rows but output has {tokens}")
    dtype = sym_buffer.combine_dtype
    dispatcher = getattr(sym_buffer, "dispatcher", None)
    for name, weight in (("l1_weights", l1_weights), ("l2_weights", l2_weights)):
        if weight is None or weight.dim() not in (5, 6, 8) or weight.shape[-2:] != (1, 1):
            raise ValueError(
                f"{name} requires BF8 Packed8. Repack both original FP4 tensors with "
                "transform_weights_for_mega_moe(..., mode='wfp4a8', tile256=True)"
            )
        verify_weight_layout(weight, WFP4A8_DECODE_WEIGHT_LAYOUT, name)

    # The tagged 8D view stores K64 tiles. Both compact and cached planes store K/2 bytes.
    if l2_weights.dim() == 8:
        ih = l2_weights.shape[1] * 64
    else:
        ih = l2_weights.shape[-3] * 2
    if ih != sym_buffer.intermediate_hidden:
        raise ValueError("WFP4A8 Prefill intermediate size must match the SymmBuffer")

    can_quantize = rows is not None and fast_math
    if dtype in ("int8", "fp8") and not can_quantize:
        raise ValueError("Quantized WFP4A8 return requires preprocessed inputs and fast_math")

    # An empty tactic is the worker's explicit C++ baseline, even without a table.
    if isinstance(tactic, MoeTactic) and tactic.kernel_handle == -1:
        if tactic.kernel_id or tactic.launch:
            raise ValueError("WFP4A8 Prefill requires a valid handle for a nonempty tactic")
        return False
    pinned = dispatcher is not None and dispatcher.has_env_override
    if dispatcher is None or not can_quantize:
        if tactic is not None or pinned:
            raise ValueError("WFP4A8 Prefill tactics require a tuned specialization, "
                             "preprocessing, fast_math and no manual launch overrides")
        return False

    # Offline tables measure single-plane Packed8. A user-pinned tactic
    # still applies to a two-plane buffer when its kernel is compatible.
    return l1_weights.dim() != 6 or pinned


def launch(native, sym_buffer, args, kernel_handle, launch_config):
    native.wfp4a8_mega_moe(
        *args, sym_buffer._wfp4a8_layout if sym_buffer._wfp4a8_rows is not None else "",
        kernel_handle, launch_config,
        combine_dtype=sym_buffer.combine_dtype, specialized=sym_buffer._wfp4a8_specialized,
    )
