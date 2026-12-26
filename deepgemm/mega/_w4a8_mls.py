# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Device-managed 2-slot P2P ring + single-buffered local pool manager for gfx938 W4A8 MLS.

Provides zero-grid-sync hang-safe lifetime management across HIP IPC (single-node)
and DTK HIP Fabric/RPC (multi-node supernode), supporting both Eager and CUDA Graph
capture/replay for Prefill and Decode with a single unified 5D weight layout.
"""

import os
import weakref
from types import SimpleNamespace

import torch
import torch.distributed as dist


COMBINE_DTYPE_CODES = {"int8": 0, "fp8": 1, "bf16": 2}
DEFAULT_COMBINE_DTYPE = "fp8"


def normalize_combine_dtype(combine_dtype: str) -> str:
    if not isinstance(combine_dtype, str) or combine_dtype not in COMBINE_DTYPE_CODES:
        raise ValueError(
            f"combine_dtype must be one of {sorted(COMBINE_DTYPE_CODES)}, got {combine_dtype!r}"
        )
    return combine_dtype


class W4A8Mls:
    """Owns 2-slot P2P IPC/Fabric ring + 1-slot local work buffer for W4A8 MLS."""

    def __init__(
        self, owner, native, peer_memory_mode: str,
        combine_dtype: str = DEFAULT_COMBINE_DTYPE,
    ):
        if not hasattr(native, "w4a8_mls_launch"):
            raise RuntimeError(
                "W4A8 MLS MegaMoE is not in this build. Rebuild for gfx938 without "
                "DG_MEGA_BUILD_W4A8_MLS=0."
            )
        group = owner.group
        ranks = group.size()
        rank = group.rank()
        # Report invalid values collectively so peers cannot enter IPC setup
        # while one rank raises before the first collective.
        modes = [None] * ranks
        dist.all_gather_object(modes, combine_dtype if isinstance(combine_dtype, str) else None, group)
        for mode in modes:
            normalize_combine_dtype(mode)
        if any(mode != combine_dtype for mode in modes):
            raise ValueError(f"W4A8 MLS combine_dtype must match across ranks, got {modes}")
        self.combine_dtype = combine_dtype
        self.combine_dtype_code = COMBINE_DTYPE_CODES[combine_dtype]
        sizes = native.w4a8_mls_layout_sizes(
            ranks,
            owner.num_experts,
            owner.num_max_tokens_per_rank,
            owner.num_topk,
            owner.hidden,
            owner.intermediate_hidden,
            self.combine_dtype_code,
        )
        uncached_bytes = int(sizes["uncached_bytes"])
        combine_bytes = int(sizes["combine_bytes"])
        local_bytes = int(sizes["local_bytes"])
        mailbox_bytes = int(sizes["mailbox_bytes"])
        max_pool_tokens = int(sizes["max_pool_tokens"])

        use_fabric = peer_memory_mode == "fabric"
        allocate_uncached = (
            native.allocate_hip_fabric_buffer
            if use_fabric
            else native.allocate_hip_ipc_buffer
        )
        open_handles = (
            native.open_hip_fabric_handles
            if use_fabric
            else native.open_hip_ipc_handles
        )
        self.close_handles = (
            native.close_hip_fabric_handles
            if use_fabric
            else native.close_hip_ipc_handles
        )
        # Default to uncached P2P memory for Combine so remote P2P writes are
        # always immediately coherent with local Phase 5 reads at all T sizes
        # (including small T where cached hipMalloc lines stay resident in L2).
        cached_combine = (
            not use_fabric
            and os.environ.get("DG_W4A8_MLS_CACHED_COMBINE", "0") == "1"
        )
        allocate_combine = (
            native.w4a8_mls_allocate_cached_ipc_buffer
            if cached_combine
            else allocate_uncached
        )

        self.owner = weakref.ref(owner)
        self.native = native
        self.group = group
        self.rank = rank
        self.ranks = ranks
        self.peer_memory_mode = peer_memory_mode
        self.epoch = 0
        self.pending = False
        self.pending_stream = None

        self.uncached_slots = []
        self.combine_slots = []
        self.mailbox = None
        self.local_buffer = None
        self.local_ptr = 0

        try:
            # 1. Allocate 2-slot Uncached P2P IPC/Fabric ring
            for _ in range(2):
                tensor, ptr, handle = allocate_uncached(uncached_bytes)
                handles = [None] * ranks
                dist.all_gather_object(handles, handle, group)
                peers = open_handles(handles, rank)
                peers[rank] = ptr
                peers_dev = torch.tensor(peers, dtype=torch.int64, device=tensor.device)
                slices = native.w4a8_mls_slice_uncached_slot(
                    tensor,
                    ranks,
                    owner.num_experts,
                    owner.num_max_tokens_per_rank,
                    owner.num_topk,
                    owner.hidden,
                )
                self.uncached_slots.append(
                    dict(
                        tensor=tensor,
                        ptr=ptr,
                        peers=peers,
                        peers_dev=peers_dev,
                        slices=slices,
                    )
                )

            # 2. Allocate 2-slot Combine P2P ring (cached IPC on single-node, Fabric on supernode)
            for _ in range(2):
                tensor, ptr, handle = allocate_combine(combine_bytes)
                handles = [None] * ranks
                dist.all_gather_object(handles, handle, group)
                peers = open_handles(handles, rank)
                peers[rank] = ptr
                peers_dev = torch.tensor(peers, dtype=torch.int64, device=tensor.device)
                self.combine_slots.append(
                    dict(tensor=tensor, ptr=ptr, peers=peers, peers_dev=peers_dev)
                )

            # 3. Allocate 1 uncached P2P HangFixMailbox per rank
            mb_tensor, mb_ptr, mb_handle = allocate_uncached(mailbox_bytes)
            mb_handles = [None] * ranks
            dist.all_gather_object(mb_handles, mb_handle, group)
            mb_peers = open_handles(mb_handles, rank)
            mb_peers[rank] = mb_ptr
            mb_peers_dev = torch.tensor(mb_peers, dtype=torch.int64, device=mb_tensor.device)
            self.mailbox = dict(
                tensor=mb_tensor, ptr=mb_ptr, peers=mb_peers, peers_dev=mb_peers_dev
            )

            # 4. Allocate single-buffered local work buffer (L2-cached hipMalloc)
            #    and initialize device-side 2-slot ring table for CUDA Graph safety.
            self.local_buffer, self.local_ptr = native.allocate_hip_local_buffer(local_bytes)
            local_views = native.w4a8_mls_init_local_work(
                self.local_buffer,
                int(self.uncached_slots[0]["ptr"]),
                int(self.uncached_slots[1]["ptr"]),
                self.uncached_slots[0]["peers_dev"],
                self.uncached_slots[1]["peers_dev"],
                self.combine_slots[0]["peers_dev"],
                self.combine_slots[1]["peers_dev"],
                int(self.combine_slots[0]["ptr"]),
                int(self.combine_slots[1]["ptr"]),
                self.mailbox["peers_dev"],
                int(self.mailbox["ptr"]),
                ranks,
                owner.num_experts,
                owner.num_max_tokens_per_rank,
                owner.num_topk,
                owner.hidden,
                owner.intermediate_hidden,
            )

            torch.cuda.synchronize()
            dist.barrier(group=group)

            # Populate compatible SymmBuffer attributes without allocating the
            # redundant legacy 5.5 GB local buffer.
            align = lambda x, a: (x + a - 1) // a * a
            epr = owner.num_experts // ranks
            hdr = align(align(align(ranks * 8, 16) + ranks * 8, 16) + 4, 16)
            pool_blocks_8 = max_pool_tokens // 8
            compat_bytes = (
                hdr + 24 + (2 * owner.num_experts + epr) * 8
                + align(pool_blocks_8, 2) * 4 + pool_blocks_8 * 8
            )
            owner.buffer = torch.zeros(
                compat_bytes, dtype=torch.int8, device=self.local_buffer.device
            )
            owner.local_buffer = self.local_buffer
            owner.handle = SimpleNamespace(
                buffer_ptrs=self.uncached_slots[0]["peers"],
                buffer_ptr=self.uncached_slots[0]["ptr"],
                local_buffer_ptr=self.local_ptr,
                signal_ptrs=self.mailbox["peers"],
                signal_buffer_ptr=self.mailbox["ptr"],
                peer_memory_mode=peer_memory_mode,
            )
            owner.x, owner.x_sf, owner.topk_idx, owner.topk_weights = (
                self.uncached_slots[0]["slices"]
            )
            owner.l1_acts = local_views["l1_acts"]
            owner.l2_acts = local_views["l2_acts"]
            owner.l1_acts_sf = None
            owner.l2_acts_sf = None
            owner.l1_topk_weights = None
            owner.l1_output = None
            owner.l2_output = None

            total_ipc_mb = (2 * (uncached_bytes + combine_bytes) + mailbox_bytes) / (1024 * 1024)
            print(
                f"[rank {rank}] SymmBuffer W4A8-MLS ({peer_memory_mode}, "
                f"cached_combine={int(cached_combine)}): "
                f"P2P={total_ipc_mb:.2f} MB (2-slot ring), "
                f"Local={local_bytes / (1024 * 1024):.2f} MB (1-slot), "
                f"ranks={ranks} experts={owner.num_experts} "
                f"T_max={owner.num_max_tokens_per_rank} topk={owner.num_topk} "
                f"H={owner.hidden} IH={owner.intermediate_hidden} "
                f"combine={combine_dtype}",
                flush=True,
            )
        except Exception:
            self.destroy()
            raise

    def preprocess(
        self,
        x_bf16: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        num_tokens: int,
    ) -> None:
        if self.pending:
            raise RuntimeError("W4A8 MLS requires one fp8_mega_moe launch after each preprocess")
        stream = torch.cuda.current_stream().cuda_stream
        owner = self.owner()

        self.native.w4a8_mls_prepare_and_preprocess(
            x_bf16,
            topk_idx,
            topk_weights,
            self.local_buffer,
            self.ranks,
            owner.num_experts,
            owner.num_max_tokens_per_rank,
            owner.hidden,
            owner.num_topk,
            int(num_tokens),
        )
        if not torch.cuda.is_current_stream_capturing():
            self.epoch += 1
            slot = (self.epoch - 1) & 1
            owner.x, owner.x_sf, owner.topk_idx, owner.topk_weights = (
                self.uncached_slots[slot]["slices"]
            )
        self.pending = True
        self.pending_stream = stream

    def launch(
        self,
        y: torch.Tensor,
        w13_ob: torch.Tensor,
        w2_ob: torch.Tensor,
        w13s_tmaj: torch.Tensor,
        w2s_ob: torch.Tensor,
        activation_clamp: float,
        fast_math: bool,
    ) -> None:
        # Validate clamp before checking pending state so invalid-parameter checks
        # fail immediately without requiring a prior preprocess call.
        if not (activation_clamp >= 0.0):
            raise RuntimeError("activation_clamp must be >= 0")
        if not self.pending:
            raise RuntimeError("Call mega_moe_preprocess(mode='w4a8') before fp8_mega_moe(mode='w4a8')")
        if torch.cuda.current_stream().cuda_stream != self.pending_stream:
            raise RuntimeError("W4A8 MLS preprocess and launch must use the same CUDA stream")

        owner = self.owner()
        self.native.w4a8_mls_launch(
            y,
            w13_ob,
            w2_ob,
            w13s_tmaj,
            w2s_ob,
            self.local_buffer,
            self.rank,
            self.ranks,
            owner.num_experts,
            owner.num_max_tokens_per_rank,
            owner.num_topk,
            float(activation_clamp),
            bool(fast_math),
            self.combine_dtype_code,
        )
        self.pending = False
        self.pending_stream = None

    def destroy(self) -> None:
        if self.group is None:
            return
        try:
            torch.cuda.synchronize()
            if dist.is_initialized():
                dist.barrier(group=self.group)
        except Exception:
            pass

        def _release_ipc_entry(entry):
            if entry is None:
                return
            peers = entry.get("peers")
            if peers is not None:
                self.close_handles(
                    [ptr if i != self.rank else 0 for i, ptr in enumerate(peers)]
                )
            ptr = entry.get("ptr", 0)
            if ptr:
                self.native.free_hip_ipc_buffer(ptr)

        for slot in self.uncached_slots:
            _release_ipc_entry(slot)
        self.uncached_slots.clear()

        for slot in self.combine_slots:
            _release_ipc_entry(slot)
        self.combine_slots.clear()

        _release_ipc_entry(self.mailbox)
        self.mailbox = None

        if self.local_ptr:
            self.native.free_hip_local_buffer(self.local_ptr)
            self.local_ptr = 0
        self.local_buffer = None
        self.group = None
