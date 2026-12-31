"""Paired tests with real step-one outputs, an unmodified vLLM and the Yu decoder."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from experiments.p27_eval import checkpoint
from experiments.p27_task import CAP, GPUS, SEEDS, WIDTH, fields, read
from experiments.p27_task import LOG as PRIOR
from experiments.r2_stats import save

LOG = Path("long/p28")
OUT = Path("results/p28/report")
L = 32


def worker(mode, rank):
    import torch
    from vllm import SamplingParams
    from vllm.model_executor.layers import sampler

    from experiments.long_slime import RolloutEngine

    assert mode in ("stock", "fast", "align", "repeat", "trim")
    fast = mode in ("fast", "align", "trim")
    extra = mode in ("align", "repeat", "trim")
    if fast:
        from experiments import p15_shrink, p23_ops, p24_ops, p25_install, p28_sample

        tiles = p25_install.activate()
        cache = p24_ops.enable("wide_3")
        p23_ops.install("trim" if mode == "trim" else "fast")
        if mode == "fast":
            p15_shrink.install(True)
        p28_sample.install()
    run = RolloutEngine(
        SimpleNamespace(
            hf_checkpoint=os.environ["MODEL"],
            response_limit=WIDTH + CAP - 768,
            graphs=True,
            gpu_fraction=0.42,
            engine_seed=0,
        )
    )
    if fast:
        print("ops", tiles.summary(), cache.summary(), flush=True)
    original = sampler.Sampler.forward
    record = []
    forced = None

    def hook(self, logits, sampling_metadata):
        if forced is not None:
            replacement = logits.clone()
            for g in sampling_metadata.seq_groups:
                if not g.do_sample:
                    continue
                i = g.sampling_params.seed - 39000
                j = len(record[i])
                # V0 can schedule an extra step before async host-side stopping.
                if j >= L:
                    continue
                assert len(g.sample_indices) == 1, (i, j, g.sample_indices)
                row = g.sample_indices[0]
                record[i].append(logits[row].detach().clone())
                replacement[row].fill_(-torch.inf)
                replacement[row].scatter_(0, forced[i, j : j + 1], 0.0)
            logits = replacement
        return original(self, logits, sampling_metadata)

    sampler.Sampler.forward = hook
    bank = read(PRIOR / "bank.json")
    for w, step in enumerate([0, 180]):
        path = checkpoint("verl_271000", step)
        run.publish(w, str(path.resolve()))
        for s in SEEDS:
            if (not step and mode in ("repeat", "trim")) or (step and s != SEEDS[0]):
                continue
            picks = read(PRIOR / f"{s}.order")[24 * step : 24 * step + 24][
                rank * 4 : rank * 4 + 4
            ]
            rows = [bank[i] for i in picks for _ in range(4)]
            name = f"{rank}-{step}-{s}"

            def sample(seed_type, limit, xs, s=s, step=step, picks=picks):
                run.llm.reset_prefix_cache()
                if extra:
                    assert not run.llm.llm_engine.has_unfinished_requests()
                    # V0 groups by lexicographic request id. Match the native start
                    # or a constant-width 3 digit id for the late replay.
                    run.llm.request_counter.counter = 128 if step else 0
                torch.cuda.manual_seed(
                    s - 271000
                    if seed_type == "engine" or (seed_type == "align" and not step)
                    else 1000 + rank
                )
                params = [
                    SamplingParams(
                        n=1,
                        logprobs=0,
                        temperature=1.0,
                        top_k=-1,
                        top_p=1.0,
                        seed=39000 + j
                        if limit == L
                        else (
                            s + step * 10000 + picks[j // 4] * 4 + j % 4
                            if seed_type == "request"
                            else None
                        ),
                        detokenize=False,
                        max_tokens=limit,
                        ignore_eos=limit == L,
                    )
                    for j in range(len(xs))
                ]
                results = run.llm.generate(
                    [{"prompt_token_ids": x} for x in xs],
                    params,
                    lora_request=run.adapter,
                    use_tqdm=False,
                )
                return [list(r.outputs[0].token_ids) for r in results]

            labels = [mode] if extra or not fast else ["fast", "request", "engine"]
            for label in labels:
                existing = LOG / f"{label}-{name}.json"
                ys = (
                    read(existing)[0]
                    if existing.exists()
                    else sample(label, CAP, [r["x"] for r in rows])
                )
                assert min(map(len, ys)) >= L
                scores = [
                    fields(
                        run.tok.decode(y, skip_special_tokens=True), r["gold"], run.tok
                    )
                    for y, r in zip(ys, rows)
                ]
                (LOG / f"{label}-{name}.json").write_text(json.dumps([ys, scores]))
                print("DRAW", label, name, sum(map(len, ys)), flush=True)
            stock = read(LOG / f"stock-{name}.json")[0]
            for loc in ["history", "call"]:
                offset = [0 if loc == "history" else len(y) - L - 1 for y in stock]
                xs = [r["x"] + y[:start] for r, y, start in zip(rows, stock, offset)]
                want = [y[start : start + L] for y, start in zip(stock, offset)]
                forced = torch.tensor(want, device="cuda")
                record[:] = [[] for _ in want]
                observed = sample(mode, L, xs)
                forced = None
                assert want == observed and all(len(r) == L for r in record), [
                    len(r) for r in record
                ]
                f = LOG / f"ref-{name}-{loc}.pt"
                z = torch.stack([torch.stack(r) for r in record], dim=1)
                record.clear()
                if mode == "stock":
                    torch.save(z.cpu(), f)
                    continue
                ref = torch.load(f, map_location="cuda", weights_only=True)
                assert z.shape == ref.shape
                result = []
                for n, (a, b) in enumerate(zip(ref, z)):
                    loga, logb = a.float().log_softmax(-1), b.float().log_softmax(-1)
                    p, q = loga.exp(), logb.exp()
                    tv = (p - q).abs().sum(1) / 2
                    kl = torch.where(p > 0, p * (loga - logb), 0.0).sum(1)
                    delta = p.argmax(1) != q.argmax(1)
                    assert torch.isfinite(tv).all() and torch.isfinite(kl).all()
                    result.extend(
                        [
                            {
                                "step": step,
                                "seed": s,
                                "rank": rank,
                                "loc": loc,
                                "token": n,
                                "row": j,
                                "tv": v,
                                "kl": k,
                                "top1": int(d),
                                "vocab": a.size(1),
                            }
                            for j, (v, k, d) in enumerate(
                                zip(tv.tolist(), kl.tolist(), delta.tolist())
                            )
                        ]
                    )
                prefix = "distrib" if mode == "fast" else mode
                save(LOG / f"{prefix}-{name}-{loc}.csv", result)
                print(
                    "DIST",
                    name,
                    loc,
                    sum(r["tv"] for r in result) / len(result),
                    sum(r["top1"] for r in result),
                    flush=True,
                )
                del ref, z
    if fast:
        op = run.llm.llm_engine.model_executor.driver_worker.model_runner.sampler
        print("P28_CALLS", op.p28_calls, flush=True)
        assert op.p28_calls > 0


def run():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == GPUS
    for mode in os.getenv("P28_MODES", "stock,fast,align,repeat").split(","):
        processes = []
        for i, g in enumerate(GPUS.split(",")):
            with (LOG / f"{mode}-{i}.log").open("w") as f:
                processes.append(
                    subprocess.Popen(
                        [sys.executable, "-um", "experiments.p28_probe", mode, str(i)],
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=g),
                        stdout=f,
                        stderr=subprocess.STDOUT,
                    )
                )
        rc = [p.wait() for p in processes]
        print(mode, rc, flush=True)
        assert rc == [0] * 6


if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker(sys.argv[1], int(sys.argv[2]))
    else:
        run()
