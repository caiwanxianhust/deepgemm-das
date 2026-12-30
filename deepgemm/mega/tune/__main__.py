# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Offline inspection CLI for MegaMoE compiled kernels & resolved tactic tables.

Usage:
    python3 -m deepgemm.mega.tune inspect \
        --mode wfp4a8 --shape 6,5120,2304 --experts 384 --ep 8 \
        --tokens 1,4,16,32,64,128,256

    python3 -m deepgemm.mega.tune inspect \
        --mode wfp4a8 --shape 6,5120,2304 --experts 384 --ep 8 \
        --buffer-layout wfp4a8_prefill --capacity 8192 --tokens 256,1024,8192
"""

from __future__ import annotations

import argparse
from typing import Dict, Tuple

from .dispatcher import InitContract, MegaMoeDispatcher, detect_device_arch_and_cus
from .policy import WFP4A8_DECODE_WEIGHT_LAYOUT, WFP4A8_PREFILL_BUFFER_LAYOUT, resolve_init_contract

_DEFAULT_CONTRACTS: Dict[str, Tuple[str, str, str, str]] = {
    # quant_mode -> (act_dtype, weight_dtype, weight_layout, buffer_layout)
    "wfp4a8": ("fp8_e4m3", "fp4_e2m1_packed", WFP4A8_DECODE_WEIGHT_LAYOUT, "decode_phased"),
}


def _cmd_inspect(args: argparse.Namespace) -> None:
    import deepgemm.mega._C as _C

    topk, hidden, ih = (int(x.strip()) for x in args.shape.split(","))
    tokens_preview = [int(x.strip()) for x in args.tokens.split(",") if x.strip()]
    cap_preview = args.capacity if args.capacity is not None else (max(64, max(tokens_preview)) if tokens_preview else 256)
    prefill = args.mode == "wfp4a8" and args.buffer_layout == WFP4A8_PREFILL_BUFFER_LAYOUT
    if args.mode == "wfp4a8" and not args.buffer_layout:
        probe_arch = args.arch or detect_device_arch_and_cus()[0]
        probe_cus = args.num_cus if args.num_cus > 0 else detect_device_arch_and_cus()[1]
        auto_pol = resolve_init_contract(
            quant_mode=args.mode, transport=args.transport, arch=probe_arch, num_cus=probe_cus,
            num_topk=topk, hidden=hidden, intermediate_hidden=ih, num_max_tokens_per_rank=cap_preview,
        )
        prefill = auto_pol.buffer_layout == WFP4A8_PREFILL_BUFFER_LAYOUT
    if args.combine_dtype and not prefill:
        raise ValueError("--combine-dtype requires WFP4A8 Prefill")
    if prefill and (args.ep <= 0 or args.experts <= 0 or args.experts % args.ep):
        raise ValueError("Prefill inspect requires positive --experts divisible by positive --ep")
    epr = args.experts // args.ep if (args.experts % args.ep == 0) else 0

    if args.arch and args.num_cus > 0:
        arch, num_cus = args.arch, args.num_cus
    else:
        arch, num_cus = detect_device_arch_and_cus()
        if args.arch:
            arch = args.arch
        if args.num_cus > 0:
            num_cus = args.num_cus

    tokens_list = [int(x.strip()) for x in args.tokens.split(",") if x.strip()]
    cap = max(64, max(tokens_list)) if tokens_list else 256
    if prefill:
        cap = args.capacity if args.capacity is not None else cap
        cap = ((cap + 63) // 64) * 64
        if cap <= 0 or any(t < 0 or t > cap for t in tokens_list):
            raise ValueError("Prefill inspect requires positive capacity and token counts in [0, aligned capacity]")
    act_dt, wt_dt, def_wl, def_bl = _DEFAULT_CONTRACTS[args.mode]
    scale_mode = None
    if args.mode == "wfp4a8":
        policy = resolve_init_contract(
            quant_mode=args.mode, transport=args.transport, arch=arch, num_cus=num_cus,
            num_topk=topk, hidden=hidden, intermediate_hidden=ih, num_max_tokens_per_rank=cap,
            decode=False if prefill else None,
        )
        def_wl, def_bl, scale_mode = policy.weight_layout, policy.buffer_layout, policy.scale_mode
    wl = args.weight_layout or def_wl
    bl = args.buffer_layout or def_bl

    contract = InitContract(args.mode, wl, bl, args.transport, scale_mode)
    input_layout, input_bucket = "", 0
    return_format = args.combine_dtype or "fp8"
    if prefill:
        from .. import _wfp4a8_prefill

        # The native layout resolver uses the current device and compile flags.
        if (arch, num_cus) != detect_device_arch_and_cus():
            raise ValueError("Prefill inspect requires --arch and --num-cus to match the current device")
        shape = (args.ep, args.experts, cap, topk, hidden, ih)
        config = _wfp4a8_prefill.resolve_config(_C, shape, args.combine_dtype)
        input_layout, input_bucket = config.layout, config.bucket
        if not config.tunable:
            reason = "manual launch overrides" if config.specialized else "generic kernel"
            fmt = args.combine_dtype or ("fp8" if config.specialized else "bf16")
            print(f"WFP4A8 Prefill capacity={cap} input_layout={input_layout} return_format={fmt}: "
                  f"no offline tactics ({reason}, C++ default)")
            return
    kernel_metas = _C.list_mega_moe_kernels(
        act_dt, wt_dt, wl, bl, topk, hidden, ih, epr, args.ep, num_cus
    )
    dispatcher = MegaMoeDispatcher(
        arch=arch,
        num_cus=num_cus,
        contract=contract,
        num_experts=args.experts,
        num_ranks=args.ep,
        num_topk=topk,
        hidden=hidden,
        intermediate_hidden=ih,
        num_max_tokens_per_rank=cap,
        pool_tokens=0,
        ring_pool_tokens=0,
        kernel_metas=kernel_metas,
        input_bucket=input_bucket, input_layout=input_layout, return_format=return_format,
        build_launch_config=_C.build_mega_moe_launch_config,
    )

    if prefill:
        kernel_metas = dispatcher.valid_metas
    print(
        f"=== MegaMoE Inspect ===\n"
        f"  device   : arch={arch} num_cus={num_cus}\n"
        f"  contract : {contract}\n"
        f"  problem  : E={args.experts} EP={args.ep} (epr={epr}) TK={topk} H={hidden} IH={ih}\n"
        f"  compiled : {len(kernel_metas)} candidate kernel(s)\n"
    )

    if prefill:
        print(f"  prefill  : capacity={cap} input_bucket={input_bucket} input_layout={input_layout} "
              f"return_format={return_format} (preprocessed Packed8, fast_math)")
    if kernel_metas:
        print(f"{'Handle':>6}  {'Kernel ID':<46}  {'SpecHash':<18}  {'Regs':>4}  {'Spill':>5}  {'Occ/CU':>6}  {'Grid':>4}")
        print("-" * 102)
        for kid in sorted(kernel_metas.keys()):
            m = kernel_metas[kid]
            h = int(m["handle"])
            hw = {}
            if not args.no_hw_query:
                try:
                    if prefill:
                        hw = _C.query_mega_moe_kernel_hw_attrs(
                            h, num_cus, tokens_list[0] if tokens_list else cap, epr, capacity=cap,
                        )
                    else:
                        hw = _C.query_mega_moe_kernel_hw_attrs(h, num_cus, 16, epr)
                except Exception as exc:
                    hw = {"err": str(exc)}
            regs = hw.get("num_regs", "-")
            spill = hw.get("spill_bytes", "-")
            occ = hw.get("max_occ_per_cu", "-")
            grid = hw.get("resolved_grid", "-")
            print(
                f"{h:>6}  {kid:<46}  0x{int(m['spec_hash']):016x}  "
                f"{str(regs):>4}  {str(spill):>5}  {str(occ):>6}  {str(grid):>4}"
            )
    else:
        print("  (no compiled kernels registered for this contract/shape)")

    print(f"\nLoaded config tables: {dispatcher.loaded_table_paths or ['<none -> cpp_fallback>']}")
    if dispatcher.has_env_override:
        t = dispatcher.select(1)
        print(f"Pinned env override : {t.kernel_id or '<cpp_fallback>'} launch={t.launch} source={t.source}")

    if tokens_list:
        print(f"\n{'Tokens':>6}  {'ExpTok/E':>9}  {'Selected kernel_id':<46}  {'Launch':<20}  {'Source'}")
        print("-" * 102)
        for tok in tokens_list:
            epe = dispatcher.compute_expected(tok)
            t = dispatcher.select(tok)
            launch = t.launch
            kernel_id = t.kernel_id
            if prefill and kernel_metas and not args.no_hw_query:
                # Native defaults can switch between compatible K8 kernels
                # as T changes while the same buffer remains allocated.
                handle = t.kernel_handle
                if handle < 0:
                    handle = _C.wfp4a8_prefill_default_handle(*shape, tok, return_format)
                    kernel_id = next((kid for kid, m in kernel_metas.items() if m["handle"] == handle), "")
                if handle >= 0:
                    attrs = _C.query_mega_moe_kernel_hw_attrs(
                        handle, num_cus, tok, epr, t.launch_config or _C.MegaMoeLaunchConfig(), capacity=cap,
                    )
                    launch = {
                        "D": attrs["resolved_ndisp"],
                        "E": attrs["resolved_prepull_experts"],
                        "P": attrs["resolved_pull_ctas"],
                    }
            print(
                f"{tok:>6}  {epe:>9.3f}  {(kernel_id or '<cpp_fallback>'):<46}  "
                f"{str(launch):<20}  {t.source}"
            )


def main() -> None:
    p = argparse.ArgumentParser(prog="python3 -m deepgemm.mega.tune")
    sub = p.add_subparsers(dest="cmd", required=True)

    insp = sub.add_parser("inspect", help="Inspect compiled MegaMoE kernels and resolved bucket table")
    insp.add_argument("--mode", default="wfp4a8", choices=sorted(_DEFAULT_CONTRACTS.keys()))
    insp.add_argument("--shape", default="6,5120,2304", help="topk,hidden,ih")
    insp.add_argument("--experts", type=int, default=384)
    insp.add_argument("--ep", type=int, default=8)
    insp.add_argument("--transport", default="ipc", choices=["ipc", "fabric"])
    insp.add_argument("--weight-layout", default="")
    insp.add_argument("--buffer-layout", default="")
    insp.add_argument("--arch", default="")
    insp.add_argument("--num-cus", type=int, default=0)
    insp.add_argument("--capacity", type=int, help="Buffer capacity per rank, rounded up to 64")
    insp.add_argument("--tokens", default="1,2,4,8,16,32,64,128,256")
    insp.add_argument("--combine-dtype", choices=("fp8", "int8", "bf16"), help="WFP4A8 Prefill peer writeback")
    insp.add_argument("--no-hw-query", action="store_true")
    insp.set_defaults(func=_cmd_inspect)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
