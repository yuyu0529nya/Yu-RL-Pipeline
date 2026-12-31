"""Restartable P3-4 stable-projection control. Run via p5_run.sh."""

import argparse
import hashlib
import json
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import ray
import torch

from experiments import dispatch, p32_route, p34_yu
from experiments.p5_checkpoint import (
    ADAPTER,
    commit,
    digest,
    prepare,
    read,
    require,
    restore_adam,
    save_adam,
    sha,
    write,
)
from experiments.p27_task import CAP, SEEDS, WIDTH
from experiments.p28_plan import MIN, PEAK
from experiments.p32_plan import GPUS
from experiments.p34_plan import DECODE, TRAIN
from experiments.p211_route import rate

VARIANT = {"comm": "dense", "decode": DECODE, "train": TRAIN}
DATA = Path("long/p211")
INIT = Path("long/adapter")


def tensor_hash(t):
    return hashlib.sha256(t.detach().float().cpu().numpy().tobytes()).hexdigest()


@ray.remote(num_gpus=0.5, num_cpus=0.5)
class Learner(p34_yu.Learner.__ray_actor_class__):
    def inspect_state(self, step, restoring=False):
        require(
            self.version == step and not getattr(self, "parts", {}),
            "learner not drained",
        )
        weights = tensor_hash(torch.cat([p.detach().flatten() for p in self.params]))
        gradient = None if restoring else tensor_hash(self.flat_gradient())
        return weights, self.fingerprint(), gradient

    def save_state(self, path, step):
        require(self.rank == 0 and self.version == step, "stale save")
        save_adam(self.model, self.optim, path, step)

    def restore_state(self, path, step):
        require(self.version == 0, "restore on fresh learners only")
        restore_adam(self.model, self.optim, path, step, rate(step - 1, self.steps))
        self.version = step
        return self.inspect_state(step, True)[:2]


@ray.remote(num_gpus=0.5, num_cpus=0.5)
class Producer(p34_yu.Producer.__ray_actor_class__):
    def stream(self, step):
        require(
            self.version == step and not self.llm.llm_engine.has_unfinished_requests(),
            "rollout not drained",
        )
        return self.draws.tolist()

    def restore_stream(self, path, step, draws):
        from vllm.lora.request import LoRARequest

        engine = self.llm.llm_engine
        require(
            self.version == 0 and not engine.has_unfinished_requests(), "busy rollout"
        )
        self.llm.reset_prefix_cache()
        engine.remove_lora(1)
        self.adapter = LoRARequest(str(step + 1), step + 1, str(path))
        engine.add_lora(self.adapter)
        self.version = step
        self.draws = torch.tensor(draws, dtype=torch.uint8)
        torch.cuda.set_rng_state(self.draws)
        return digest(torch.cuda.get_rng_state().tolist())


def configuration(seed, steps):
    require(
        __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == GPUS, "expected six P3 GPUs"
    )
    require(seed in SEEDS and 1 <= steps <= 200, "invalid seed or step count")
    model = Path(os.environ["MODEL"])
    order = DATA / f"{seed}.order"
    require(
        read(INIT / "adapter_config.json")["lora_dropout"] == 0,
        "stochastic LoRA unsupported",
    )
    require(
        read(model / "config.json").get("attention_dropout", 0) == 0,
        "attention dropout",
    )
    artifacts = [
        DATA / "mix.json",
        order,
        INIT / ADAPTER,
        INIT / "adapter_config.json",
        Path("long/p24/libbf16.so"),
        Path("long/p25/libmma.so"),
        Path("long/p34/libgate.so"),
        Path("long/p34/libvocab.so"),
    ]
    code = [
        Path("experiments") / name
        for name in (
            "p5_online.py",
            "p5_checkpoint.py",
            "p5_run.sh",
            "p34_yu.py",
            "p34_train.py",
            "p34_span.py",
            "p34_decode.py",
            "p32_route.py",
            "p211_route.py",
            "p211_sampler.py",
            "p27_task.py",
            "p27_loss.py",
            "dispatch.py",
            "long_live.py",
            "long_slime.py",
            "p15_order.py",
        )
    ]
    return {
        "format": 1,
        "seed": seed,
        "steps": steps,
        "world": 6,
        "gpus": GPUS,
        "variant": VARIANT,
        "projection": "stable",
        "sampler": "stratified",
        "width": WIDTH,
        "cap": CAP,
        "batch": [24, 4],
        "lr": PEAK,
        "minimum": MIN,
        "model": {
            p.name: sha(p)
            for p in sorted(model.iterdir())
            if p.suffix in (".json", ".safetensors", ".txt")
        },
        "files": {str(p): sha(p) for p in artifacts + code},
        "packages": {
            k: version(k)
            for k in ("torch", "ray", "vllm", "peft", "transformers", "triton")
        },
    }


def inputs(folder, seed, steps):
    bank = read(DATA / "mix.json")
    order = read(DATA / f"{seed}.order")[: steps * 24]
    require(
        len(order) == steps * 24 and all(0 <= i < len(bank) for i in order), "bad order"
    )
    for row in bank:
        x = row["x"]
        require(0 < len(x) <= WIDTH and 151643 not in x, "bad input tokens")
        row["x"] = [151643] * (WIDTH - len(x)) + x
    args = SimpleNamespace(
        world=6,
        arm="yu",
        out=str(folder),
        adapter=str(INIT.resolve()),
        hf_checkpoint=os.environ["MODEL"],
        steps=steps,
        seed=seed,
        engine_seed=seed - 271000,
        order=order,
        mode="pool",
        graphs=True,
        logs=True,
        native_dense=True,
        share_mlp=True,
        single_split=True,
        gemv=True,
        engine_rng=True,
        gpu_fraction=0.42,
        ordered=True,
        drain_first=True,
        response_limit=CAP,
        rank_only=True,
        cancel_uniform=False,
        scheduler="pool",
        kernel="mlp",
        projection="stable",
    )
    return args, bank


def resume_from(path, step, producers, learners):
    expected = read(path / "record.json")
    streams = read(path / "streams.json")
    states = ray.get([a.restore_state.remote(path, step) for a in learners])
    require(
        states == [(expected["weights"], expected["state"])] * 6,
        "restored state mismatch",
    )
    # Logical rank follows the placement group bundle, independent of physical assignment.
    draws = ray.get(
        [
            p.restore_stream.remote(path, step, rng)
            for p, rng in zip(producers, streams, strict=True)
        ]
    )
    require(draws == expected["streams"], "rollout RNG mismatch")
    return {"weights": states[0][0], "state": states[0][1], "streams": draws}


class SimulatedFailure(Exception):
    pass


def run(options):
    root = options.root.resolve()
    cfg = configuration(options.seed, options.steps)
    step = prepare(root, cfg, options.resume)
    if step == options.steps:
        print("Already committed", step, flush=True)
        return
    require(
        options.fail_before_commit is None
        or step < options.fail_before_commit <= options.steps,
        "injection outside pending steps",
    )
    attempt = len(list(root.glob("attempt-*"))) + 1
    folder = root / f"attempt-{attempt:03d}"
    folder.mkdir()
    write(folder / "variant.json", VARIANT)

    def event(kind, **values):
        item = dict(event=kind, attempt=attempt, time=time.time(), **values)
        write(folder / f"{kind}-{item['step']:06d}.json", item)
        write(root / "status.json", item)
        print("P5", json.dumps(item), flush=True)

    event("start", step=step)
    args, bank = inputs(folder, options.seed, options.steps)
    dispatch.Producer = Producer
    dispatch.Learner = Learner
    try:
        producers, learners = dispatch.initialize(args)
        if step:
            start = time.monotonic()
            loaded = resume_from(root / f"step-{step:06d}", step, producers, learners)
            event("restored", step=step, restore_s=time.monotonic() - start, **loaded)
        else:
            event("ready", step=0)
        for index in range(step, options.steps):
            rec = p32_route.run_step(index, args, bank, producers, learners)
            begin = time.monotonic()
            n = index + 1
            require(rec["step"] == n and not rec["canceled"], "incomplete update")
            adapter = folder / f"v{n}"
            weights = ray.get([a.inspect_state.remote(n) for a in learners])
            require(
                len(set(weights)) == 1 and weights[0][0] == rec["weights"],
                "inconsistent learner replicas",
            )
            streams = ray.get([p.stream.remote(n) for p in producers])
            answers = [
                [idx, score, len(ids), digest(ids)]
                for idx, rewards, ys, _ in rec["samples"]
                for score, ids in zip(rewards, ys, strict=True)
            ]
            require(len(answers) == 96, "incomplete answers")
            record = {
                key: rec[key]
                for key in (
                    "step",
                    "seconds",
                    "gen",
                    "tail",
                    "reduce",
                    "publish",
                    "grad",
                    "weights",
                )
            }
            record.update(
                attempt=attempt,
                answers=answers,
                state=weights[0][1],
                clipped_gradient=weights[0][2],
                adapter=sha(adapter / ADAPTER),
                streams=[digest(r) for r in streams],
                lr=rate(index, options.steps),
                effective=len(rec["routes"]),
            )

            def save(path):
                ray.get(learners[0].save_state.remote(path, n))

            def stop(stage):
                event("interrupted", step=n, last_committed=index, pending=stage.name)
                raise SimulatedFailure()

            commit(
                root,
                cfg,
                record,
                streams,
                adapter,
                save,
                stop if n == options.fail_before_commit else None,
            )
            checkpoint_s = time.monotonic() - begin
            tokens = sum(a[2] for a in answers)
            event(
                "committed",
                step=n,
                seconds=rec["seconds"],
                tokens=tokens,
                tok_s=tokens / rec["seconds"],
                effective=record["effective"],
                gen=rec["gen"],
                tail=rec["tail"],
                checkpoint_s=checkpoint_s,
            )
        info = ray.get([a.close_shared.remote() for a in learners])
        write(folder / "shared_end.json", info)
        event("complete", step=options.steps)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=271000)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fail-before-commit", type=int)
    try:
        run(parser.parse_args())
    except SimulatedFailure:
        sys.exit(86)
