# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Pluggable multi-precision MegaMoE runner adapters for offline tuning.

Each runner encapsulates:
  - SymmBuffer creation
  - Deterministic weight allocation & layout packing
  - Pure PyTorch distributed exact quantization reference (zero deep_ep / rocshmem dependency)
  - Preprocess & fused kernel launch (accepting MoeTactic or None for __cpp_heuristic__)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

if TYPE_CHECKING:
    import torch


class MegaMoeRunner(ABC):
    quant_mode: str
    default_min_cos_sim: float

    @abstractmethod
    def contract_meta(self, transport: str) -> Dict[str, str]:
        """Return dict with quant_mode, transport, weight_layout, buffer_layout."""

    @abstractmethod
    def build_symm_buffer(
        self,
        megamoe: Any,
        group: Any,
        num_experts: int,
        cap: int,
        num_topk: int,
        hidden: int,
        ih: int,
        transport: str,
    ) -> Any:
        pass

    @abstractmethod
    def alloc_and_pack_weights(
        self,
        megamoe: Any,
        epr: int,
        hidden: int,
        ih: int,
        rank: int,
    ) -> Tuple[Any, Any]:
        """Return (raw_weights_for_ref, packed_weights_for_kernel)."""

    @abstractmethod
    def compute_reference(
        self,
        x_bf16: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        raw_weights: Any,
        rank: int,
        world_size: int,
        num_experts: int,
        clamp: float,
    ) -> torch.Tensor:
        pass

    @abstractmethod
    def preprocess(
        self,
        megamoe: Any,
        x_bf16: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        sym_buf: Any,
        num_tokens: int,
    ) -> None:
        pass

    @abstractmethod
    def launch(
        self,
        megamoe: Any,
        y: torch.Tensor,
        packed_weights: Any,
        sym_buf: Any,
        clamp: float,
        tactic: Optional[Any],
    ) -> None:
        pass


class Wfp4a8DecodeRunner(MegaMoeRunner):
    quant_mode = "wfp4a8"
    default_min_cos_sim = 0.999
    default_max_rel_l2 = 0.03

    def contract_meta(self, transport: str) -> Dict[str, str]:
        from deepgemm.mega.tune.policy import WFP4A8_DECODE_WEIGHT_LAYOUT

        return {
            "quant_mode": "wfp4a8",
            "transport": transport,
            "weight_layout": WFP4A8_DECODE_WEIGHT_LAYOUT,
            "buffer_layout": "decode_phased",
        }

    def build_symm_buffer(
        self,
        megamoe: Any,
        group: Any,
        num_experts: int,
        cap: int,
        num_topk: int,
        hidden: int,
        ih: int,
        transport: str,
    ) -> Any:
        return megamoe.get_symm_buffer_for_mega_moe(
            group=group,
            num_experts=num_experts,
            num_max_tokens_per_rank=cap,
            num_topk=num_topk,
            hidden=hidden,
            intermediate_hidden=ih,
            mode="wfp4a8",
            wfp4a8_decode=True,
            peer_memory_mode=transport,
        )

    def alloc_and_pack_weights(
        self,
        megamoe: Any,
        epr: int,
        hidden: int,
        ih: int,
        rank: int,
        *,
        wfp4a8_prefill_cache: bool = False,
    ) -> Tuple[Any, Any]:
        import torch

        gen = torch.Generator(device="cuda").manual_seed(20261208 + rank)
        w1_codes = torch.randint(0, 16, (epr, 2 * ih, hidden), generator=gen, device="cuda", dtype=torch.int8)
        w2_codes = torch.randint(0, 16, (epr, hidden, ih), generator=gen, device="cuda", dtype=torch.int8)
        w1_sf = torch.empty((epr, 2 * ih), device="cuda", dtype=torch.float32).uniform_(0.005, 0.02, generator=gen)
        w2_sf = torch.empty((epr, hidden), device="cuda", dtype=torch.float32).uniform_(0.005, 0.02, generator=gen)
        w1_pair, w2_pair = megamoe.transform_weights_for_mega_moe(
            (w1_codes, w1_sf), (w2_codes, w2_sf), mode="wfp4a8",
            wfp4a8_prefill_cache=wfp4a8_prefill_cache,
        )
        return (w1_codes, w1_sf, w2_codes, w2_sf), (w1_pair, w2_pair)

    def compute_reference(
        self,
        x_bf16: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        raw_weights: Any,
        rank: int,
        world_size: int,
        num_experts: int,
        clamp: float,
    ) -> torch.Tensor:
        from op_test.mega_tune.reference_wfp4a8 import reference_wfp4a8_moe_ep

        return reference_wfp4a8_moe_ep(
            x_bf16, topk_idx, topk_weights, *raw_weights, rank, world_size, num_experts, clamp,
        )

    def preprocess(
        self,
        megamoe: Any,
        x_bf16: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        sym_buf: Any,
        num_tokens: int,
    ) -> None:
        megamoe.mega_moe_preprocess(x_bf16, topk_idx, topk_weights, sym_buf, num_tokens, mode="wfp4a8")

    def launch(
        self,
        megamoe: Any,
        y: torch.Tensor,
        packed_weights: Any,
        sym_buf: Any,
        clamp: float,
        tactic: Optional[Any],
        inputs: Optional[Tuple[Any, ...]] = None,
    ) -> None:
        w1_pair, w2_pair = packed_weights
        want_fused = (
            tactic is not None
            and isinstance(getattr(tactic, "launch", None), dict)
            and tactic.launch.get("fused_preprocess") == 1
        )
        if want_fused:
            if inputs is None:
                raise ValueError(
                    "Wfp4a8DecodeRunner.launch requires inputs=(x_bf16, topk_idx, topk_weights) "
                    "when tactic.launch['fused_preprocess'] == 1"
                )
            x_bf16, topk_idx, topk_weights = inputs
            megamoe.fp8_mega_moe(
                y, w1_pair, w2_pair, sym_buf,
                activation_clamp=clamp, mode="wfp4a8", tactic=tactic,
                x_bf16=x_bf16, topk_idx=topk_idx, topk_weights=topk_weights,
            )
            return
        megamoe.wfp4a8_mega_moe(y, w1_pair, w2_pair, sym_buf, activation_clamp=clamp, tactic=tactic)


WFP4A8_PREFILL = "wfp4a8_prefill"
WFP4A8_PREFILL_FORMATS = ("fp8", "int8", "bf16")


class Wfp4a8PrefillRunner(Wfp4a8DecodeRunner):
    """Reuse Packed8 weights, preprocessing and launch with the BM64 buffer and reference."""

    def contract_meta(self, transport: str) -> Dict[str, str]:
        return dict(super().contract_meta(transport), buffer_layout=WFP4A8_PREFILL)

    def build_symm_buffer(
        self,
        megamoe: Any,
        group: Any,
        num_experts: int,
        cap: int,
        num_topk: int,
        hidden: int,
        ih: int,
        transport: str,
        combine_dtype: str = "fp8",
    ) -> Any:
        return megamoe.get_symm_buffer_for_mega_moe(
            group=group,
            num_experts=num_experts,
            num_max_tokens_per_rank=cap,
            num_topk=num_topk,
            hidden=hidden,
            intermediate_hidden=ih,
            mode="wfp4a8",
            wfp4a8_decode=False,
            combine_dtype=combine_dtype,
            peer_memory_mode=transport,
        )

    def compute_reference(
        self,
        x_bf16: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        raw_weights: Any,
        rank: int,
        world_size: int,
        num_experts: int,
        clamp: float,
    ) -> torch.Tensor:
        # The prefill epilogue clamps before SiLU and requantizes groups of 256.
        from op_test.ci_test.test_mega_moe_wfp4a8 import reference_wfp4a8_ep

        return reference_wfp4a8_ep(
            x_bf16, topk_idx, topk_weights, *raw_weights, rank, world_size,
            num_experts // world_size, clamp, l1_ngroup=1,
        )


RUNNER_TYPES: Dict[str, type[MegaMoeRunner]] = {
    "wfp4a8": Wfp4a8DecodeRunner,
}


def create_runner(quant_mode: str, buffer_layout: str = "decode_phased") -> MegaMoeRunner:
    if quant_mode == "wfp4a8" and buffer_layout != "decode_phased":
        if buffer_layout == WFP4A8_PREFILL:
            return Wfp4a8PrefillRunner()
        raise ValueError(f"Unsupported WFP4A8 buffer layout: {buffer_layout!r}")
    runner_type = RUNNER_TYPES.get(quant_mode)
    if runner_type is None:
        available = ", ".join(sorted(RUNNER_TYPES)) or "none"
        raise ValueError(f"No MegaMoE tune runner for {quant_mode!r} (available: {available})")
    return runner_type()
