"""Operator A/B with native LoRA-B and the Q/V specialization in a CUDA graph."""

import csv
import json
import os
import statistics
from pathlib import Path


def main():
    # Use just one of the six idle devices for the graph microbenchmark.
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[
        0
    ]
    import torch
    from vllm.lora.punica_wrapper.punica_gpu import lora_expand

    from experiments.p23_expand import expand

    torch.manual_seed(271000)
    data = []
    results = []

    def ints(x):
        return torch.tensor(x, device="cuda", dtype=torch.int32)

    weights = [
        torch.randn(1, 1, d, 8, device="cuda", dtype=torch.bfloat16)
        for d in (3584, 512, 512)
    ]
    weights[1].zero_()
    for m in (1, 2, 4, 8, 16, 32):
        buf = torch.randn(3, m, 8, device="cuda")
        orig = torch.randn(m, 4608, device="cuda", dtype=torch.bfloat16)
        y = orig.clone()
        for pad in sorted({0, m // 2}):
            live = m - pad
            mapping = ints([0] * live + [-1] * pad)
            meta = [
                mapping,
                ints(list(range(m))),
                ints([live, pad]),
                ints([0, live, m]),
                ints([0, -1]),
                torch.tensor([False]),
            ]

            def call(variant, buf=buf, y=y, mapping=mapping, meta=meta):
                if variant:
                    expand(buf, weights, y, mapping, variant)
                else:
                    lora_expand(buf, weights, y, *meta, offset_start=0, add_inputs=True)

            y.copy_(orig)
            call(0)
            ref = y.clone()
            assert torch.equal(ref[:, 3584:4096], orig[:, 3584:4096])
            assert torch.equal(ref[live:], orig[live:])
            graphs = {}
            for bn in [0, 32, 64, 128]:
                y.copy_(orig)
                call(bn)
                diff = int((ref != y).sum().item())
                print("MATCH", m, pad, bn, diff, flush=True)
                results.append([m, pad, bn, diff])
                assert not diff
                if not pad:
                    graph = torch.cuda.CUDAGraph()
                    torch.cuda.synchronize()
                    with torch.cuda.graph(graph):
                        for _ in range(100):
                            call(bn)
                    graphs[bn] = graph
                    graph.replay()
            if pad:
                continue
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            variants = list(graphs)
            samples = {k: [] for k in variants}
            for i in range(20):
                for k in variants[i % 4 :] + variants[: i % 4]:
                    graph = graphs[k]
                    y.copy_(orig)
                    a.record()
                    for _ in range(10):
                        graph.replay()
                    b.record()
                    b.synchronize()
                    samples[k].append(a.elapsed_time(b))
            for variant in variants:
                for i, us in enumerate(samples[variant], 1):
                    data.append({"m": m, "bn": variant, "trial": i, "us": us})
                print(
                    "BENCH", m, variant, statistics.median(samples[variant]), flush=True
                )
    folder = Path("results/p23/report")
    with (folder / "operator.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)
    (folder / "operator_check.json").write_text(
        json.dumps({"columns": ["m", "pad", "bn", "diff"], "checks": results}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
