"""Run with torchrun --standalone --nproc-per-node=8 op_test/test_mega_moe_swiglustep.py."""

import os

import torch
import torch.distributed as dist


H, I, E, K = 4096, 1536, 44, 8


def probe_weights(mega):
    # One-hot input and down projection isolate the first activation channel.
    # The second channel fixes amax so the two clamp orders round differently.
    w1 = torch.zeros((E, 2 * I, H), dtype=torch.uint8, device="cuda")
    w2 = torch.zeros((E, H, I), dtype=torch.uint8, device="cuda")
    one = torch.ones(1, device="cuda").to(torch.float8_e4m3fn).view(torch.uint8)
    w1[0, :2, 0].copy_(one)
    w1[0, I:I + 2, 0].copy_(one)
    w2[0, :1, 0].copy_(one)
    s1 = torch.ones((E, 2 * I), device="cuda")
    s2 = torch.ones((E, H), device="cuda")
    s1[0, :2] = s1.new_tensor([8., 4.])
    s1[0, I:I + 2] = s1.new_tensor([0.640625, 3.03125])
    return mega.transform_weights_for_mega_moe(
        (w1.view(torch.float8_e4m3fn), s1), (w2.view(torch.float8_e4m3fn), s2)
    )


def check(mega, buf, packed, rows, fast_math, post_silu):
    kwargs = {} if post_silu is None else {"clamp_after_silu": post_silu}
    x = torch.zeros((rows, H), device="cuda", dtype=torch.bfloat16)
    x[:, 0] = 1.
    ids = torch.arange(K, device="cuda").repeat(rows, 1) + E * dist.get_rank()
    weights = torch.zeros((rows, K), device="cuda")
    weights[:, 0] = 1.
    output = torch.empty_like(x)
    expected = torch.zeros_like(x)
    expected[:, 0] = 4.6875 if post_silu else 4.25

    def run():
        mega.mega_moe_preprocess(x, ids, weights, buf, rows)
        mega.fp8_mega_moe(output, *packed, buf, activation_clamp=7., fast_math=fast_math, **kwargs)

    run()
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    # Replay with different inputs and poison the output to detect stale data.
    for value in (0., 1.):
        x[:, 0] = value
        output.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(output, expected * value, atol=0, rtol=0)


def main():
    os.environ["MEGAMOE_W8A8_DECODE_OPT_ENABLE"] = "1"
    os.environ["DG_MEGA_DISABLE_RING"] = "1"
    os.environ["MEGAMOE_W8A8_DECODE_COMPACT_CARRIER"] = "0"
    os.environ.pop("DG_MEGA_DECODE_BM", None)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")
    from deepgemm import mega

    assert dist.get_world_size() == int(os.environ["LOCAL_WORLD_SIZE"]) == 8
    buf = mega.get_symm_buffer_for_mega_moe(
        dist.group.WORLD, E * 8, 128, K, H, I, peer_memory_mode="ipc"
    )
    try:
        assert buf.decode
        (w1, s1), (w2, s2) = probe_weights(mega)
        c1, c2 = mega.compact_fp8_decode_weights(w1, w2)
        assert w1.shape[-1] == w2.shape[-1] == 16
        assert c1.shape[-1] == c2.shape[-1] == 12
        for a, b in ((w1, w2), (c1, c2)):
            for rows in (32, 33, 64, 128):  # tail32, regular BM16, BM32, BM48
                for fast_math in (True, False):
                    for post_silu in (None, True, False):
                        check(mega, buf, ((a, s1), (b, s2)), rows, fast_math, post_silu)
        dist.barrier()
    finally:
        buf.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
