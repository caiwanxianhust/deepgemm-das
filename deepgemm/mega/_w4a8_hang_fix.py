# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Eager-only lifetime management for the opt-in W4A8_HANG_FIX=1 entry.

Set the variable on every rank before constructing SymmBuffer. The specialized
BM64 path supports H5120/IH2304/topk6 with EP4 (48), EP8 (48, 52, or 56), or
EP16 (24 experts/rank), and H6144/IH2048/topk8 with EP16 (16 or 17 experts/rank).
The first shape retains
NG3 and E/P=8/16; the second uses the original NG1/2/4 and pre-pull policy.
For these specialized launches EP16 defaults to min(3 * CU, 240) CTAs, and
EP4/EP8 default to 240. W4A8_GRID overrides either within [49, 240].
Other W4A8 shapes with H and IH multiples of 512 use the generic BM64 path.
Its rank limit is 16, the capacity of the shared retirement mailbox.
IPC and fabric use the same transport as the owner.
Two complete workspaces protect late CTAs and peer reads;
their memory cost is intentional and confined to this experimental entry.
Calls must pair mega_moe_preprocess with fp8_mega_moe on one CUDA stream.
Python epoch/slot selection cannot be replayed by a captured graph.
"""
import weakref

import torch
import torch.distributed as dist


class W4A8HangFix:
    def __init__(self, owner, native):
        if not hasattr(native, "w4a8_mega_moe_hang_fix"):
            raise RuntimeError("W4A8_HANG_FIX needs a rebuilt MegaMoE extension")
        ranks = owner.group.size()
        shape = (owner.hidden, owner.intermediate_hidden, owner.num_topk)
        v41 = shape == (5120, 2304, 6) and (
            (ranks == 4 and owner.num_experts == ranks * 48) or
            (ranks == 8 and owner.num_experts in (ranks * 48, ranks * 52, ranks * 56)) or
            (ranks == 16 and owner.num_experts == 384))
        v42_shape = shape == (6144, 2048, 8)
        v42 = (v42_shape and ranks == 16 and
               owner.num_experts in (ranks * 16, ranks * 17))
        self.generic = not (v41 or v42)
        if self.generic:
            if v42_shape or not 1 <= ranks <= 16 or any(dim <= 0 or dim % 512 for dim in shape[:2]):
                raise ValueError(
                    "W4A8_HANG_FIX supports H5120/IH2304/topk6 with EP4 48, "
                    "EP8 48, 52, or 56, or EP16 24 experts/rank, and "
                    "H6144/IH2048/topk8 with EP16 16 or 17 experts/rank. "
                    "Generic shapes require 1 to 16 ranks and positive H and IH multiples of 512")
            if not hasattr(native, "w4a8_mega_moe_hang_fix_generic"):
                raise RuntimeError("Generic W4A8_HANG_FIX needs a rebuilt MegaMoE extension")
            self.launch_native = native.w4a8_mega_moe_hang_fix_generic
        else:
            self.launch_native = native.w4a8_mega_moe_hang_fix
        use_fabric = owner.handle.peer_memory_mode == "fabric"
        allocate_buffer = (native.allocate_hip_fabric_buffer if use_fabric
                           else native.allocate_hip_ipc_buffer)
        open_handles = (native.open_hip_fabric_handles if use_fabric
                        else native.open_hip_ipc_handles)
        self.close_handles = (native.close_hip_fabric_handles if use_fabric
                              else native.close_hip_ipc_handles)
        self.owner = weakref.ref(owner)
        self.native = native
        self.epoch = 0
        self.pending = None
        self.stream = None
        self.controls = []
        self.alternate = None
        self.alternate = type(owner)(
            owner.group, owner.num_experts, owner.num_max_tokens_per_rank,
            owner.num_topk, owner.hidden, owner.intermediate_hidden,
            peer_memory_mode=owner.handle.peer_memory_mode, mode="w4a8",
            _w4a8_hang_fix_slot=True,
        )
        for _ in range(2):
            tensor, pointer, handle = allocate_buffer(
                native.w4a8_hang_fix_context_size())
            control = dict(tensor=tensor, pointer=pointer, peers=None)
            self.controls.append(control)
            handles = [None] * owner.group.size()
            dist.all_gather_object(handles, handle, owner.group)
            peers = open_handles(handles, owner.group.rank())
            peers[owner.group.rank()] = pointer
            control["peers"] = peers
            control["words"] = torch.zeros(
                native.w4a8_hang_fix_control_words(), device=owner.buffer.device,
                dtype=torch.int32)
            native.w4a8_hang_fix_init(tensor, control["words"], peers)
        torch.cuda.synchronize()
        dist.barrier(group=owner.group)

    def begin(self):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("W4A8_HANG_FIX supports eager execution only; disable it for graphs")
        if self.pending is not None:
            raise RuntimeError("W4A8_HANG_FIX requires one launch after each preprocess")
        stream = torch.cuda.current_stream().cuda_stream
        if self.stream is not None and stream != self.stream:
            raise RuntimeError("Reuse each W4A8_HANG_FIX buffer on a single CUDA stream")
        self.stream = stream
        owner = self.owner()
        self.epoch += 1
        slot = (self.epoch - 1) % 2
        target = owner if slot == 0 else self.alternate
        control = self.controls[slot]
        prepare_args = (
            target.buffer, target.local_buffer, control["tensor"], self.epoch,
            owner.group.size(), owner.num_max_tokens_per_rank,
            owner.num_experts // owner.group.size(), owner.num_topk,
            owner.hidden, owner.intermediate_hidden)
        if self.generic:
            self.native.w4a8_hang_fix_prepare(*prepare_args, True)
        else:
            self.native.w4a8_hang_fix_prepare(*prepare_args)
        self.pending = slot
        return target

    def launch(self, y, w1, w2, sf1_div16, sf2_div16, clamp, fast_math):
        if not clamp >= 0:
            raise RuntimeError("activation_clamp must be >= 0")
        if self.pending is None:
            raise RuntimeError("Call mega_moe_preprocess before the W4A8_HANG_FIX launch")
        if torch.cuda.current_stream().cuda_stream != self.stream:
            raise RuntimeError("W4A8_HANG_FIX preprocess and launch must use the same stream")
        owner = self.owner()
        epr = owner.num_experts // owner.group.size()
        if w1.size(0) != epr or w2.size(0) != epr:
            raise ValueError(
                "W4A8_HANG_FIX weight expert count must match the buffer configuration")
        slot = self.pending
        target = owner if slot == 0 else self.alternate
        control = self.controls[slot]
        self.launch_native(
            y, w1, w2, sf1_div16, sf2_div16, target.buffer, target.local_buffer,
            control["tensor"], control["words"], self.epoch, owner.group.rank(),
            owner.group.size(), owner.num_max_tokens_per_rank, owner.num_topk,
            clamp, fast_math)
        self.pending = None

    def destroy(self):
        owner = self.owner()
        torch.cuda.synchronize()
        # Peer kernels must retire before any mailbox or workspace is freed.
        dist.barrier(group=owner.group)
        for control in self.controls:
            if control["peers"] is not None:
                self.close_handles([
                    ptr if i != owner.group.rank() else 0
                    for i, ptr in enumerate(control["peers"])])
            self.native.free_hip_ipc_buffer(control["pointer"])
        self.controls.clear()
        if self.alternate is not None:
            self.alternate.destroy()
            self.alternate = None
