"""Cold weight-stream timing. Alternate CUDA graphs on the same card and tensors."""

import json
import os
import statistics as st
import sys
from pathlib import Path

from experiments.p24_plan import ROOT

SHAPES = {
    "qkv": (4608, 3584),
    "out": (3584, 3584),
    "gate": (37888, 3584),
    "down": (3584, 18944),
    "head": (152064, 3584),
}


def load(kind, layer):
    import torch
    from safetensors import safe_open

    path = Path(os.environ["MODEL"])
    index = json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    names = {
        "qkv": ["self_attn." + p + "_proj" for p in "qkv"],
        "out": ["self_attn.o_proj"],
        "gate": ["mlp.gate_proj", "mlp.up_proj"],
        "down": ["mlp.down_proj"],
        "head": ["lm_head"],
    }[kind]

    def read(key):
        with safe_open(path / index[key], framework="pt", device="cpu") as file:
            return file.get_tensor(key).cuda()

    prefix = f"model.layers.{layer}." if kind != "head" else ""

    def joined(suffix):
        arrays = [read(prefix + s + "." + suffix) for s in names]
        return torch.cat(arrays) if len(arrays) > 1 else arrays[0]

    w = joined("weight")
    assert tuple(w.shape) == SHAPES[kind] and w.dtype == torch.bfloat16
    return w, joined("bias") if kind == "qkv" else None


def time_graphs(ops, loops, rounds):
    import torch

    graphs = {}
    for name, op in ops.items():
        op()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(loops):
                op()
        graphs[name] = graph
        graph.replay()
    times = {k: [] for k in graphs}
    a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for r in range(3 + rounds):
        order = list(graphs)
        for k in order[r % len(order) :] + order[: r % len(order)]:
            a.record()
            graphs[k].replay()
            b.record()
            b.synchronize()
            if r >= 3:
                times[k].append(a.elapsed_time(b) * 1000 / loops)
    return times


def bench(kind, device, folder, variants):
    import torch

    from experiments.p24_native import gemv, pack

    torch.manual_seed(271000)
    torch.set_num_threads(1)
    n, k = SHAPES[kind]
    # Stream at least 256 MB, even for attention projections below L2 size.
    layers = list(range(3, 27, 2))[: max(1, (256000000 + 2 * n * k - 1) // (2 * n * k))]
    if kind in ("gate", "down"):
        layers = [0, 7, 14, 23, 27]
    ws = [load(kind, l) for l in layers]
    cases = []
    for m in (1, 2, 4, 8, 16):
        xs = [torch.randn((m, k), dtype=torch.bfloat16, device="cuda") for _ in ws]

        def native(xs=xs):
            for x, (w, b) in zip(xs, ws, strict=True):
                torch.nn.functional.linear(x, w, b)

        use = variants if m == 1 and kind in ("gate", "down") else []
        packed = [pack(w) for w, b in ws] if use else []
        ops = {"native": native}
        checks = {}
        for v in use:

            def candidate(v=v, packed=packed, xs=xs):
                for x, (w, b), (p, _) in zip(xs, ws, packed, strict=True):
                    gemv(x, w, p, v)

            ops[v] = candidate
            errors = 0
            total = 0
            for (w, b), (p, _) in zip(ws, packed, strict=True):
                for _ in range(16):
                    x = torch.randn((1, k), dtype=w.dtype, device="cuda")
                    ref = torch.nn.functional.linear(x, w, b)
                    got = gemv(x, w, p, v)
                    errors += int(
                        (ref.view(torch.int16) != got.view(torch.int16)).sum().item()
                    )
                    total += n
            checks[v] = (errors, total)
        loops = max(1, round(3000000000 / (2 * n * k * len(ws))))
        times = time_graphs(ops, loops, 20)
        for v, values in times.items():
            us = [t / len(ws) for t in values]
            err, count = checks.get(v, (0, 0))
            fallback = (
                sum(z for p, z in packed) / (n * k * len(ws) // 8) if v in use else 0
            )
            cases.append(
                {
                    "device": device,
                    "kind": kind,
                    "n": n,
                    "k": k,
                    "m": m,
                    "variant": v,
                    "layers": layers,
                    "escapes": fallback,
                    "diff": err,
                    "checked": count,
                    "us": us,
                    "median": st.median(us),
                }
            )
            print(
                device,
                kind,
                m,
                v,
                round(st.median(us), 3),
                "us",
                err,
                "/",
                count,
                flush=True,
            )
    (folder / f"{kind}.json").write_text(json.dumps(cases, indent=2))


def launch(folder, variants, kinds):
    import subprocess

    ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(kinds) <= len(ids) == 6
    folder.mkdir(parents=True, exist_ok=False)
    jobs = []
    for kind, id_ in zip(kinds, ids):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=id_, OMP_NUM_THREADS="1")
        jobs.append(
            subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "experiments.p24_micro",
                    "worker",
                    kind,
                    str(folder),
                    *variants,
                ],
                env=env,
            )
        )
    codes = [p.wait() for p in jobs]
    if any(codes):
        raise RuntimeError(codes)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        bench(
            sys.argv[2],
            os.environ["CUDA_VISIBLE_DEVICES"],
            Path(sys.argv[3]),
            sys.argv[4:],
        )
    else:
        launch(
            ROOT / sys.argv[1],
            sys.argv[2:],
            list(SHAPES) if sys.argv[1] == "micro" else ["gate", "down"],
        )
