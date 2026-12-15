# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""End-to-end correctness and performance test for HCU gfx938 MegaMoE WFP4A8.

Verifies the full pipeline (preprocess FP8 -> dispatch -> pull -> L1 FP4xFP8 +
SwiGLU + groupwise FP8 quant -> L2 FP4xFP8 continuous-K groupwise -> scatter ->
combine) against a PyTorch reference using signed full-range BF16 inputs and
all 16 FP4 E2M1 codes (0..15, signed).

Usage:
  HIP_VISIBLE_DEVICES=0,1,2,3 python3 op_test/test_mega_moe_wfp4a8.py 4 512
  HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 op_test/test_mega_moe_wfp4a8.py 8 512 --ngroup 1
  HIP_VISIBLE_DEVICES=0,1,2,3 python3 op_test/test_mega_moe_wfp4a8.py 4 512 --ngroup 3
  HIP_VISIBLE_DEVICES=0,1,2,3 python3 op_test/test_mega_moe_wfp4a8.py 4 512 --mode w4a8
"""

import argparse
import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import deepgemm.mega as megamoe

E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def dequant_fp4_codes(codes: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(E2M1_LUT, device=codes.device, dtype=torch.float32)
    return lut[(codes.to(torch.int64) & 0xF)]


def quant_dequant_fp8_rows(x: torch.Tensor, min_amax: float = 1e-4) -> torch.Tensor:
    amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=min_amax)
    scale = amax / 448.0
    q = (x / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.float() * scale


def swiglu_ref(g: torch.Tensor, u: torch.Tensor, clamp: float) -> torch.Tensor:
    g = g.clamp(max=clamp)
    u = u.clamp(min=-clamp, max=clamp)
    return (g * torch.sigmoid(g)) * u


@torch.no_grad()
def reference_wfp4a8_ep(
    x_local: torch.Tensor,          # [T_local, H] bf16
    topk_idx: torch.Tensor,         # [T_local, topk] int64
    topk_weights: torch.Tensor,     # [T_local, topk] fp32
    w13_codes: torch.Tensor,        # [E_local, 2*IH, H] uint8/int8 (0..15)
    w13_scale: torch.Tensor,        # [E_local, 2*IH] fp32
    w2_codes: torch.Tensor,         # [E_local, H, IH] uint8/int8 (0..15)
    w2_scale: torch.Tensor,         # [E_local, H] fp32
    rank_idx: int,
    num_ranks: int,
    num_local_experts: int,
    activation_clamp: float,
    l1_ngroup: int,
) -> torch.Tensor:
    """Exact rank-distributed PyTorch reference for WFP4A8 MegaMoE."""
    device = x_local.device
    t_local, hidden = x_local.shape
    ih = w2_codes.shape[2]
    num_topk = topk_idx.shape[1]
    group_cols = 256 * l1_ngroup

    # 1. Input preprocess (bf16 -> fp8 per-token -> dequant to fp32)
    x_dq_local = quant_dequant_fp8_rows(x_local.float(), min_amax=1e-4)

    # All-gather x_dq, topk_idx, topk_weights across ranks
    x_list = [torch.empty_like(x_dq_local) for _ in range(num_ranks)]
    idx_list = [torch.empty_like(topk_idx) for _ in range(num_ranks)]
    w_list = [torch.empty_like(topk_weights) for _ in range(num_ranks)]
    dist.all_gather(x_list, x_dq_local)
    dist.all_gather(idx_list, topk_idx)
    dist.all_gather(w_list, topk_weights)

    x_all = torch.cat(x_list, dim=0)        # [R*T, H]
    idx_all = torch.cat(idx_list, dim=0)    # [R*T, topk]
    w_all = torch.cat(w_list, dim=0)        # [R*T, topk]
    total_tokens = x_all.shape[0]

    # Local expert computation -> accumulate weighted contributions into [R*T, H]
    y_partial = torch.zeros((total_tokens, hidden), device=device, dtype=torch.float32)
    e_start = rank_idx * num_local_experts

    for le in range(num_local_experts):
        ge = e_start + le
        mask = (idx_all == ge)
        if not mask.any():
            continue
        tok_pos, k_pos = torch.nonzero(mask, as_tuple=True)
        a_in = x_all[tok_pos]  # [M, H]

        # Dequantize L1 gate/up weights: [2*IH, H]
        w1_dq = dequant_fp4_codes(w13_codes[le]) * w13_scale[le].unsqueeze(-1)
        g_out = a_in @ w1_dq[:ih].T
        u_out = a_in @ w1_dq[ih:].T
        s = swiglu_ref(g_out, u_out, activation_clamp)  # [M, IH]

        # Groupwise FP8 E4M3 quantization matching L1 epilogue
        m_cnt = s.shape[0]
        s_grp = s.view(m_cnt, ih // group_cols, group_cols)
        s_dq = quant_dequant_fp8_rows(s_grp, min_amax=1e-10).view(m_cnt, ih)

        # Dequantize L2 weight: [H, IH]
        w2_dq = dequant_fp4_codes(w2_codes[le]) * w2_scale[le].unsqueeze(-1)
        l2_out = (s_dq @ w2_dq.T).to(torch.bfloat16).float()

        rw = w_all[tok_pos, k_pos].unsqueeze(-1)
        y_partial.index_add_(0, tok_pos, l2_out * rw)

    dist.all_reduce(y_partial, op=dist.ReduceOp.SUM)
    y_rank = y_partial[rank_idx * t_local : (rank_idx + 1) * t_local]
    return y_rank.to(torch.bfloat16)


def bench_gpu(fn, warmup=2, iters=8, barrier_fn=None):
    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        if barrier_fn is not None:
            barrier_fn()
        starts[i].record()
        out = fn()
        ends[i].record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return {
        "median": times[iters // 2],
        "min": times[0],
        "mean": sum(times) / iters,
    }, out


def worker(rank_idx, args):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(args.port)
    if args.ngroup > 0:
        os.environ["W4A8_L1_NGROUP"] = str(args.ngroup)
    dist.init_process_group("nccl", rank=rank_idx, world_size=args.num_ranks)
    torch.cuda.set_device(rank_idx)
    group = dist.group.WORLD
    device = torch.cuda.current_device()

    num_experts = args.num_ranks * args.local_experts
    t_local = args.tokens
    hidden = args.hidden
    ih = args.intermediate_hidden
    topk = args.topk
    mode = args.mode
    l1_ngroup = args.ngroup if args.ngroup > 0 else (4 if (2 * ih // 512) % 4 == 0 and t_local >= 2048 else 1)

    torch.manual_seed(1000 + rank_idx)
    torch.cuda.manual_seed(1000 + rank_idx)

    # Signed Gaussian inputs (tests negative values, clamps, and sign bits)
    x_local = (torch.randn(t_local, hidden, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    score = torch.softmax(
        torch.randn(t_local, num_experts, device=device, dtype=torch.float32), dim=-1
    )
    topk_weights, topk_ids = torch.topk(score, topk)
    topk_ids = topk_ids.to(torch.int64).contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    del score

    # All 16 FP4 E2M1 codes (0..15) for wfp4a8, or u4 (0..14) for w4a8
    hi_code = 16 if mode == "wfp4a8" else 15
    w13_codes = torch.randint(
        0, hi_code, (args.local_experts, 2 * ih, hidden), device=device, dtype=torch.int8
    )
    w2_codes = torch.randint(
        0, hi_code, (args.local_experts, hidden, ih), device=device, dtype=torch.int8
    )
    w13_scale = (torch.rand(args.local_experts, 2 * ih, device=device, dtype=torch.float32) * 0.02 + 0.002)
    w2_scale = (torch.rand(args.local_experts, hidden, device=device, dtype=torch.float32) * 0.02 + 0.002)

    y_ref = None
    if mode == "wfp4a8" and not args.bench_only:
        y_ref = reference_wfp4a8_ep(
            x_local, topk_ids, topk_weights,
            w13_codes, w13_scale, w2_codes, w2_scale,
            rank_idx, args.num_ranks, args.local_experts,
            args.clamp, l1_ngroup,
        )

    l1_weights, l2_weights = megamoe.transform_weights_for_mega_moe(
        (w13_codes, w13_scale), (w2_codes, w2_scale), mode=mode, num_topk=topk,
        num_ranks=args.num_ranks, num_max_tokens_per_rank=t_local,
    )
    del w13_codes, w2_codes, w13_scale, w2_scale
    torch.cuda.empty_cache()

    sym_buffer = megamoe.get_symm_buffer_for_mega_moe(
        group, num_experts, t_local, topk, hidden, ih, mode=mode
    )
    y = torch.zeros(t_local, hidden, device=device, dtype=torch.bfloat16)

    def run_once():
        megamoe.mega_moe_preprocess(
            x_local, topk_ids, topk_weights, sym_buffer, t_local, mode=mode
        )
        megamoe.fp8_mega_moe(
            y, l1_weights, l2_weights, sym_buffer,
            activation_clamp=args.clamp, fast_math=args.fast_math, mode=mode,
        )
        return y

    stats, out = bench_gpu(
        run_once, warmup=args.warmup, iters=args.iters, barrier_fn=dist.barrier
    )
    torch.cuda.synchronize()

    finite = bool(torch.isfinite(out.float()).all().item())
    # Per-rank effective GEMM FLOPs: tokens * topk * (2*H*2*IH + 2*IH*H) = 6 * T * topk * H * IH
    flops = 6.0 * t_local * topk * hidden * ih
    tflops = flops / (stats["median"] * 1e-3) / 1e12

    if y_ref is not None:
        a = out.float()
        b = y_ref.float()
        cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
        rel_l2 = (a - b).norm().item() / max(b.norm().item(), 1e-12)
        max_abs = (a - b).abs().max().item()
        mean_abs = (a - b).abs().mean().item()
        ok = finite and cos >= 0.999 and rel_l2 <= 0.03
        if rank_idx == 0 or not ok:
            print(
                f"[rank {rank_idx}] {mode.upper()} NG={l1_ngroup} T={t_local} "
                f"med={stats['median']:.3f}ms min={stats['min']:.3f}ms ({tflops:.1f} TF/s) | "
                f"cos={cos:.6f} rel_l2={rel_l2:.5f} max_abs={max_abs:.5f} mean_abs={mean_abs:.5f} "
                f"finite={finite} -> {'PASS' if ok else 'FAIL'}",
                flush=True,
            )
        assert ok, f"Rank {rank_idx} accuracy check failed: cos={cos}, rel_l2={rel_l2}, finite={finite}"
    else:
        if rank_idx == 0:
            print(
                f"[rank {rank_idx}] {mode.upper()} NG={l1_ngroup} T={t_local} "
                f"med={stats['median']:.3f}ms min={stats['min']:.3f}ms ({tflops:.1f} TF/s) | "
                f"finite={finite} y_absmean={out.float().abs().mean().item():.6f}",
                flush=True,
            )
        assert finite, f"Rank {rank_idx} produced non-finite output!"

    sym_buffer.destroy()
    dist.barrier()
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("num_ranks", type=int, default=4, nargs="?")
    p.add_argument("tokens", type=int, default=512, nargs="?")
    p.add_argument("--local-experts", type=int, default=48)
    p.add_argument("--hidden", type=int, default=5120)
    p.add_argument("--intermediate-hidden", type=int, default=2304)
    p.add_argument("--topk", type=int, default=6)
    p.add_argument("--ngroup", type=int, default=1)
    p.add_argument("--clamp", type=float, default=10.0)
    p.add_argument("--fast-math", action="store_true", default=True)
    p.add_argument("--no-fast-math", dest="fast_math", action="store_false")
    p.add_argument("--mode", choices=("wfp4a8", "w4a8"), default="wfp4a8")
    p.add_argument("--bench-only", action="store_true")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--iters", type=int, default=8)
    p.add_argument("--port", type=int, default=29561)
    args = p.parse_args()

    mp.spawn(worker, args=(args,), nprocs=args.num_ranks, join=True)


if __name__ == "__main__":
    main()
