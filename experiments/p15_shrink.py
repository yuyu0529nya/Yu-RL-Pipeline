"""Opt-in vLLM 0.10.1.1 V0 kernel launch for deterministic LoRA A projections.
No installed package files are modified. One K-reduction per output, no atomics.
"""

import json


def single_split(x, weights, y, mapping, indices, counts, starts, ids, no_lora, scale):
    from vllm.lora.ops.triton_ops.lora_shrink_op import _lora_shrink_kernel
    from vllm.lora.ops.triton_ops.utils import _get_lora_a_ptr

    if no_lora.item():
        return
    m, k = x.shape
    n = weights[0].shape[-2]
    assert x.is_contiguous() and y.is_contiguous() and x.dtype == weights[0].dtype
    assert weights[0].size(-1) == k and mapping.numel() == m and n <= 16
    assert y.shape == (len(weights), m, n)
    ptr, d0, d1, d2 = _get_lora_a_ptr(weights, x.device)
    block_m = 16 if m < 64 else 32
    block_k = 128
    grid = ((m + block_m - 1) // block_m, len(weights), ids.numel())
    _lora_shrink_kernel[grid](
        x,
        ptr,
        y,
        m,
        n,
        k,
        indices,
        counts,
        starts,
        ids,
        scale,
        *x.stride(),
        d0,
        d1,
        d2,
        *y.stride(),
        block_m,
        16,
        block_k,
        k % block_k == 0,
        1,
        len(weights),
        num_warps=4,
        num_ctas=1,
        num_stages=2,
    )


def install(gemv=False):
    import vllm
    from vllm.lora.punica_wrapper import punica_gpu

    if not vllm.__version__.startswith("0.10.1.1"):
        raise RuntimeError("Unsupported Punica version")
    if gemv:
        from experiments.p15_gemv import project

        punica_gpu.lora_shrink = project
        print("P15 GEMV enabled", flush=True)
    else:
        punica_gpu.lora_shrink = single_split
    print("P15 deterministic shrink enabled", flush=True)


def bench():
    import torch
    from vllm.lora.punica_wrapper.punica_gpu import lora_shrink

    from experiments.p15_gemv import project
    from experiments.p15_stats import OUT

    torch.manual_seed(271000)
    torch.backends.cuda.matmul.allow_tf32 = False
    results = []
    # Same shapes as Qwen QKV-LoRA. Include a no-op slice and unmapped rows.
    for m in (4, 16, 32, 768):
        x = torch.randn((m, 3584), device="cuda", dtype=torch.bfloat16)
        w = [
            torch.randn((1, 8, 3584), device="cuda", dtype=torch.bfloat16)
            for _ in range(3)
        ]
        w[1].zero_()
        active = m - 2

        def ints(vals):
            return torch.tensor(vals, device="cuda", dtype=torch.int32)

        mapping = ints([0] * active + [-1] * 2)
        meta = [
            mapping,
            ints(list(range(m))),
            ints([active, 2]),
            ints([0, active, m]),
            ints([0, -1]),
            torch.tensor([False], device="cpu"),
            1.0,
        ]
        ref = torch.stack([x.float() @ a[0].float().T for a in w])
        ref[:, active:] = 0
        for name, op in (
            ("default", lora_shrink),
            ("single", single_split),
            ("gemv", project),
        ):
            y = torch.zeros_like(ref)

            def run(target=y, fn=op, inputs=x, weights=w, args=meta):
                target.zero_()
                fn(inputs, weights, target, *args)

            run()
            first = y.clone()
            diffs = []
            for _ in range(50):
                run()
                diffs.append((first != y).sum())
            rel = ((first - ref).norm() / ref.norm()).item()
            n = sum(v > 0 for v in torch.stack(diffs).tolist())
            assert rel < 1e-5 and first[:, active:].count_nonzero() == 0
            if name != "default":
                assert n == 0
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            graph = torch.cuda.CUDAGraph()
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                for _ in range(10):
                    run()
            graph.replay()
            start.record()
            for _ in range(50):
                graph.replay()
            end.record()
            end.synchronize()
            results.append(
                {
                    "tokens": m,
                    "launch": name,
                    "repeat_diff": n,
                    "rel": rel,
                    "graph_us": start.elapsed_time(end) * 2,
                }
            )
    (OUT / "projection.json").write_text(json.dumps(results, indent=2))
    print(results)


if __name__ == "__main__":
    bench()
