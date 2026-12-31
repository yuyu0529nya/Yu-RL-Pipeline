"""Training-only tuning, then a fixed, paired 3 x 200 training/evaluation matrix."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from experiments.r2_jobs import LOG, ROOT, native, run, yu
from experiments.r2_stats import metrics, save

P4 = ROOT / "p4"
SEEDS = (271000, 271041, 271097)
# (FSDP size, update microbatch, old-policy microbatch, recomputation)
PROFILES = {
    "base": (3, 4, 4, True),
    "mesh": (2, 4, 4, True),
    "batch": (3, 8, 8, True),
    "act": (3, 4, 4, False),
    "combine": (2, 8, 8, True),
}
STEPS = 200


def opts(profile):
    if profile == "base":
        return []
    fsdp, micro, lp, ckpt = PROFILES[profile]
    return [
        f"actor_rollout_ref.actor.fsdp_config.fsdp_size={fsdp}",
        f"actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu={micro}",
        f"actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu={lp}",
        f"actor_rollout_ref.model.enable_gradient_checkpointing={str(ckpt).lower()}",
    ]


def decision(s):
    return json.loads((ROOT / s / "decision.json").read_text())


def frozen(filename, data):
    raw = json.dumps(data, indent=2)
    dest = P4 / filename
    if dest.exists():
        assert dest.read_text() == raw
    else:
        dest.write_text(raw)


def tune():
    close = decision("p1")["close"]
    mode = decision("p2")["mode"]
    corrected = decision("p3")["corrected"]
    frozen(
        "protocol.json",
        {
            "profiles": PROFILES,
            "tuning_steps": 4,
            "seeds": SEEDS,
            "steps": STEPS,
            "target": 178,
            "two_consecutive": True,
            "interval": 8,
            "threshold_pp": -2,
            "early_stop": close,
            "mode": mode,
            "corrected": corrected,
        },
    )
    results = []
    failed = []
    for profile in PROFILES:
        name = "tune_" + profile
        status = LOG / (name + ".exit")
        if not status.exists():
            try:
                native(name, 4, 271041, close, save=4, extra=opts(profile))
            except subprocess.CalledProcessError:
                if profile == "base":
                    raise
        if status.read_text().strip() != "0":
            content = (LOG / (name + ".log")).read_text(errors="replace")
            if "free VRAM below" in content or "out of memory" in content.lower():
                failed.append(profile)
                print("memory constraint", name, flush=True)
                continue
            raise RuntimeError(name + " failed")
        assert (
            ROOT / name / "global_step_4/actor/lora_adapter/adapter_model.safetensors"
        ).is_file()
        cfg = (ROOT / name / "overrides.yaml").read_text()
        assert "rollout.seed=41" in cfg
        row, steps, _ = metrics(name, 4, 271041, close)
        results.append(row)
        save(P4 / "tuning.csv", results)
        save(P4 / (name + ".csv"), steps)
    assert len(results) >= 2
    best = min(results, key=lambda x: x["seconds"])["arm"].removeprefix("tune_")
    names = ["base"]
    if best != "base":
        names.append("tuned")
    names.append("yu")
    if corrected or mode != "pool":
        names.append("new")
    jobs = []
    for i, seed in enumerate(SEEDS):
        for a in names[i:] + names[:i]:
            jobs.append({"name": f"{a}_{seed}", "seed": seed, "arm": a})
    frozen(
        "matrix.json",
        {
            "best": best,
            "oom": failed,
            "jobs": jobs,
            "close": close,
            "mode": mode,
            "corrected": corrected,
        },
    )
    print("fixed matrix", best, names, flush=True)


def matrix():
    return json.loads((P4 / "matrix.json").read_text())


def checkpoint(job, step):
    root = ROOT / job["name"]
    if job["arm"] in ("base", "tuned"):
        return root / f"global_step_{step}/actor/lora_adapter"
    return root / f"v{step}"


def train():
    m = matrix()
    results = []
    hashes = []
    steps = []
    for job in m["jobs"]:
        a, seed, name = job["arm"], job["seed"], job["name"]
        if a in ("base", "tuned"):
            profile = "base" if a == "base" else m["best"]
            native(name, STEPS, seed, m["close"], save=8, extra=opts(profile))
        else:
            mode = m["mode"] if a == "new" else "pool"
            extra = ["--corrected"] if a == "new" and m["corrected"] else []
            yu(name, STEPS, seed, m["close"], mode, *extra)
        for k in range(8, STEPS + 1, 8):
            path = checkpoint(job, k) / "adapter_model.safetensors"
            hashes.append(
                {
                    "name": name,
                    "step": k,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
        summary, ss, selection = metrics(name, STEPS, seed, m["close"])
        results.append(summary)
        steps.extend(ss)
        if selection and a == "new":
            save(P4 / (name + "_selection.csv"), selection)
        save(P4 / "training.csv", results)
        save(P4 / "steps.csv", steps)
        save(P4 / "hashes.csv", hashes)
        print(name, summary["seconds"], summary["tokens_s"], flush=True)


def eval_policies(mode):
    yield "initial", 0, Path("long/adapter")
    for job in matrix()["jobs"]:
        for k in range(8, STEPS + 1, 8) if mode == "greedy" else [STEPS]:
            yield job["name"], k, checkpoint(job, k)


def worker(mode, rank, policies=eval_policies, output=P4):
    from experiments.p0_eval import greedy, nll

    bank = Path("long/p0/eval_bank.json")
    assert (
        hashlib.sha256(bank.read_bytes()).hexdigest()
        == json.loads(Path("results/p0/bank.json").read_text())["sha256"]
    )
    rows = json.loads(bank.read_text())[rank::6]
    out = output / mode / f"rank{rank}.jsonl"
    previous = out.read_text().splitlines() if out.exists() else []
    infer = (greedy if mode == "greedy" else nll)(rows)
    with out.open("a") as f:
        version = 0
        for ix, (arm, k, p) in enumerate(policies(mode)):
            if ix < len(previous):
                old, step, matches = json.loads(previous[ix])
                assert (old, step) == (arm, k) and len(matches) == len(rows)
                continue
            version += 1
            values = infer(version, p)
            assert len(values) == len(rows)
            print(json.dumps([arm, k, values]), file=f, flush=True)
            if rank == 0:
                print("SCORE", mode, arm, k, flush=True)


def score(mode, module="experiments.r2_long", output=P4):
    (output / mode).mkdir(exist_ok=True)
    gpus = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(set(gpus)) == len(gpus) == 6
    procs = [
        subprocess.Popen(
            [sys.executable, "-u", "-m", module, mode, str(i)],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=g),
        )
        for i, g in enumerate(gpus)
    ]
    codes = [p.wait() for p in procs]
    assert not any(codes), codes


def evaluate():
    for mode in ("greedy", "nll"):
        run(
            "eval_" + mode,
            "python3",
            "experiments/guard.py",
            "python3",
            "-u",
            "-m",
            "experiments.r2_long",
            mode,
        )
    subprocess.run([sys.executable, "-m", "experiments.r2_quality"], check=True)


if __name__ == "__main__":
    P4.mkdir(exist_ok=True, parents=True)
    if len(sys.argv) > 2:
        worker(sys.argv[1], int(sys.argv[2]))
    elif sys.argv[1] in ("greedy", "nll"):
        score(sys.argv[1])
    else:
        {"tune": tune, "train": train, "evaluate": evaluate}[sys.argv[1]]()
