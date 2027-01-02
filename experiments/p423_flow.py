"""Proceed from the verified slime comparison to a synchronous AReaL baseline."""

import json
import sys
from pathlib import Path

from experiments.p27_metrics import signal
from experiments.p27_task import fields, tokenizer
from experiments.p42_external_eval import finish
from experiments.p211_queue import run
from experiments.p421_plan import DEVICES, SEEDS, read, seal, sha
from experiments.p421_queue import exclusive
from experiments.p421_stats import save, telemetry
from experiments.p422_flow import metrics, ordered, publications, validate_adapter
from experiments.p423_launcher import check_exit
from experiments.p423_plan import SOURCE

OUT = Path("results/p423")
LOG = Path("long/p423")
REPORT = OUT / "report"


def audit(name, seed, n):
    root = OUT / name
    check_exit(root, n)
    counters = telemetry(name, OUT, LOG)
    # AReaL substitutes a zero reward after a timeout, which might also be the
    # true answer score. Do not admit such a run even if rescoring matches.
    with (LOG / f"{name}.log").open(errors="replace") as f:
        assert not any("Computing reward timeout" in line for line in f)
    changed = validate_adapter(root, n)
    items = ordered(
        [json.loads(s) for s in (root / "scores.jsonl").read_text().splitlines()], n
    )
    spans = publications(
        [json.loads(s) for s in (root / "publish.jsonl").read_text().splitlines()], n
    )
    assert sum(spans) < counters["wall"]
    rows = read(f"long/p211/{seed}.json")["train"]
    t = tokenizer()
    steps = []
    for step in range(n):
        batch = items[96 * step : 96 * (step + 1)]
        for _, slot, s, ids in batch:
            assert (
                fields(t.decode(ids, skip_special_tokens=True), rows[slot]["gold"], t)
                == s
            )
        steps.append(
            dict(
                step=step + 1,
                export_interval_s=spans[step],
                tokens=sum(len(r[-1]) for r in batch),
                capped=sum(len(r[-1]) == 1280 for r in batch),
                **signal([r[2] for r in batch]),
            )
        )
    h = {
        "config": sha(root / "config.yaml"),
        "torchrun": sha(root / "torchrun.rc"),
        **{f"rank{r}": sha(root / f"rank{r}.done") for r in range(3)},
        "log": sha(LOG / f"{name}.log"),
        "checkpoint_" + str(n): sha(root / f"v{n}" / "adapter_model.safetensors"),
    }
    result = dict(
        name=name, seed=seed, steps=steps, changed=changed, hashes=h, **counters
    )
    seal(REPORT / f"{name}_audit.json", result)
    return result


def train(smoke):
    prior = Path("results/p422/report/complete.json")
    assert read(prior)["repeat_count"] == 2310 and read(prior)["framework"] == "slime"
    assert smoke.startswith("smoke") and smoke.isidentifier()
    source = [
        *Path("experiments").glob("p423_*"),
        Path("experiments/p42_external_eval.py"),
        SOURCE / "areal/engine/fsdp_engine.py",
        SOURCE / "areal/engine/ppo/actor.py",
        SOURCE / "areal/engine/sglang_remote.py",
        SOURCE / "areal/launcher/local.py",
        SOURCE / "examples/lora/gsm8k_grpo_lora.py",
    ]
    protocol = dict(
        previous=sha(prior),
        hardware=DEVICES,
        seeds=list(SEEDS),
        steps=24,
        label="AReaL 0.5.1 FSDP + SGLang synchronous task API, 3 + 3 GPUs",
        versions="each generated token checked against current optimizer step",
        overrides="Q/V initializer, cosine LR floor, fixed prompt order and reward",
        sources={str(p): sha(p) for p in source},
    )
    with exclusive():

        def arm(name, seed, n):
            seal(REPORT / f"{name}_plan.json", dict(seed=seed, n=n, protocol=protocol))
            run(
                LOG,
                name,
                ["bash", "experiments/p423_job.sh", name, str(seed), str(n)],
                DEVICES,
            )
            return audit(name, seed, n)

        test = arm(smoke, SEEDS[0], 2)
        print("AREAL SMOKE VERIFIED", metrics(smoke, [test]), flush=True)
        seal(REPORT / "protocol.json", protocol)
        jobs = []
        for seed, key in zip(SEEDS, "abc", strict=True):
            block = arm("areal_" + key, seed, 24)
            jobs.append(block)
            save(
                "performance",
                [metrics(b["name"], [b]) for b in jobs] + [metrics("areal", jobs)],
                REPORT,
            )
        seal(REPORT / "trained.json", metrics("areal", jobs))
    finish("areal")


if __name__ == "__main__":
    train(sys.argv[1])
