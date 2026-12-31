"""Re-score each live answer, validate matched training configs, then export anonymous tables."""

import csv
import hashlib
import json
import math
import os
import re
import statistics as st
from datetime import datetime
from pathlib import Path

from experiments.p23_plan import sha
from experiments.p25_plan import check_codes
from experiments.p26_eval import checkpoint, policies
from experiments.p26_plan import JOBS, version
from experiments.p26_stats import (
    compare,
    coverage,
    eval_totals,
    group,
    paired_eval,
    totals,
)
from experiments.p26_task import (
    GPUS,
    LOG,
    OUT,
    ROOT,
    SOURCE,
    parsed,
    read,
    score,
    tokenizer,
)
from experiments.r2_stats import save


def monitor(path):
    with (path / "gpu.csv").open() as f:
        rows = [row for row in csv.reader(f) if len(row) == 5]
    assert {int(r[1]) for r in rows} == set(map(int, GPUS.split(",")))
    first, last = (
        datetime.strptime(r[0], "%Y/%m/%d %H:%M:%S.%f") for r in [rows[0], rows[-1]]
    )
    return {
        "first": first.isoformat(),
        "last": last.isoformat(),
        "monitor_s": (last - first).total_seconds(),
        "peak_gib": max(int(r[3]) for r in rows) / 1024,
        "job_busy": st.mean(int(r[2]) for r in rows),
    }


def inspect_native(path, seed, n):
    overrides = {}
    for line in (path / "overrides.yaml").read_text().splitlines():
        key, _, value = line.removeprefix("- ").lstrip("+").partition("=")
        overrides[key] = value
    checks = {
        "trainer.total_training_steps": n,
        "trainer.n_gpus_per_node": 6,
        "trainer.save_freq": 50,
        "trainer.resume_mode": "disable",
        "data.max_prompt_length": 768,
        "data.max_response_length": 2048,
        "data.shuffle": "false",
        "data.train_batch_size": 24,
        "algorithm.adv_estimator": "grpo",
        "trainer.balance_batch": "false",
        "data.train_files": str((LOG / f"{seed}.json").resolve()),
        "custom_reward_function.path": str(Path("experiments/p26_reward.py").resolve()),
    }
    for key, v in {
        "model.path": os.environ["MODEL"],
        "model.lora_adapter_path": str(Path("long/adapter").resolve()),
        "model.lora_rank": 8,
        "model.lora_alpha": 16,
        "actor.optim.lr": "1e-5",
        "actor.fsdp_config.fsdp_size": 3,
        "actor.ppo_micro_batch_size_per_gpu": 4,
        "actor.ppo_mini_batch_size": 24,
        "actor.loss_agg_mode": "seq-mean-token-mean",
        "rollout.n": 4,
        "rollout.name": "vllm",
        "rollout.ignore_eos": "false",
        "rollout.temperature": 1.0,
        "rollout.enforce_eager": "false",
        "rollout.gpu_memory_utilization": 0.42,
        "rollout.max_num_seqs": 32,
        "rollout.tensor_model_parallel_size": 1,
    }.items():
        checks["actor_rollout_ref." + key] = v
    for k, v in checks.items():
        assert overrides[k] == str(v), (k, overrides[k], v)
    assert int(overrides.get("actor_rollout_ref.rollout.seed", "0")) == seed - 271000
    assert "actor_rollout_ref.model.external_lib" not in overrides


def text_fields(texts, tok, bank, indices):
    # veRL exposes decoded strings, not per-response IDs. Never use
    # these lengths as the denominator or numerator of an online rate.
    assert len(texts) == len(indices) == 96
    sizes = [
        len(enc.ids)
        for enc in tok.backend_tokenizer.encode_batch(texts, add_special_tokens=False)
    ]
    names = sum(
        (parsed(text) or {}).get("name") == bank[i]["gold"]["name"]
        for text, i in zip(texts, indices, strict=True)
    )
    return {"text_sizes": " ".join(map(str, sizes)), "tool": names}


def native(path, seed, n, bank, order, tok):
    inspect_native(path, seed, n)
    lines = (path / "steps.txt").read_text().splitlines()
    assert len(lines) == n
    with (path / "scores.jsonl").open() as stream:
        for j, line in enumerate(lines):

            def val(key, line=line):
                return float(
                    re.search(
                        re.escape(key) + r":(?:np.float64\()?([0-9.eE+-]+)", line
                    )[1]
                )

            assert (
                val("training/global_step") == j + 1
                and val("prompt_length/mean") == 768
            )
            assert math.isclose(val("actor/lr"), 0.00001)
            hits = []
            texts = []
            formats = 0
            for i in range(96):
                slot, h, t = json.loads(next(stream))
                assert slot == j * 24 + i // 4
                assert h == score(t, bank[order[slot]]["gold"])
                hits.append(h)
                texts.append(t)
                formats += int(parsed(t) is not None)
            assert round(val("critic/score/mean") * 96) == sum(hits)
            yield {
                "step": j + 1,
                **text_fields(
                    texts, tok, bank, [order[j * 24 + i // 4] for i in range(96)]
                ),
                "seconds": val("timing_s/step"),
                "gen": val("timing_s/gen"),
                "worker_gen": val("timing_s/generate_sequences"),
                "tokens": round(val("response_length/mean") * 96),
                "capped": round(val("response_length/clip_ratio") * 96),
                "longest": int(val("response_length/max")),
                "grad": val("actor/grad_norm"),
                "splits": 0,
                "old": val("timing_s/old_log_prob"),
                "update": val("timing_s/update_actor"),
                "tail": "",
                "hits": sum(hits),
                "parsed": formats,
                "outcomes": "".join(map(str, hits)),
            }
        assert next(stream, None) is None


def yu(path, seed, n, bank, order, tok):
    c = read(path / "config.json")
    assert (
        c["order"] == order
        and c["steps"] == n
        and c["seed"] == seed
        and c["engine_seed"] == seed - 271000
    )
    assert (
        c["world"] == 6
        and c["response_limit"] == 2048
        and c["gpu_fraction"] == 0.42
        and not c["cancel_uniform"]
    )
    assert c["inputs"] == sha(LOG / "bank.json") and c["initial"] == sha(
        Path("long/adapter/adapter_model.safetensors")
    )
    assert c["hf_checkpoint"] == os.environ["MODEL"]
    for stage in ["start", "end"]:
        shared = read(path / f"shared_{stage}.json")
        assert len(shared) == 6 and all(
            v["views"] == 84 and v["extra_views"] == 114 for v in shared
        )
    for gpu in GPUS.split(","):
        assert read(path / f"tile_{gpu}.json")["layers"] == 27
        if n >= 24:
            w = read(path / f"worker_{gpu}.json")
            assert w["mode"] == "fast" and w["fast_calls"] > 0
    with (path / "steps.jsonl").open() as f:
        for j, line in enumerate(f):
            r = json.loads(line)
            assert r["step"] == j + 1 and not r["canceled"] and len(r["samples"]) == 24
            hits = []
            texts = []
            formats = 0
            lens = []
            mixed = []
            for i, (idx, hs, ys, stamp) in enumerate(r["samples"]):
                assert idx == order[j * 24 + i] and len(hs) == len(ys) == 4
                if 0 < sum(hs) < 4:
                    mixed.append(i)
                for h, seq in zip(hs, ys, strict=True):
                    assert 0 < len(seq) <= 2048 and (
                        len(seq) == 2048 or seq[-1] in (151645, 151643)
                    )
                    assert stamp <= r["gen"]
                    t = tok.decode(seq, skip_special_tokens=True)
                    assert score(t, bank[idx]["gold"]) == h
                    hits.append(h)
                    texts.append(t)
                    formats += int(parsed(t) is not None)
                    lens.append(len(seq))
            assert sorted(i for i, _ in r["routes"]) == mixed and sum(
                t[2] for t in r["backwards"]
            ) == len(mixed)
            assert math.isclose(
                r["seconds"], sum(r[k] for k in ("gen", "tail", "reduce", "publish"))
            )
            yield {
                "step": j + 1,
                **text_fields(
                    texts, tok, bank, [order[j * 24 + i // 4] for i in range(96)]
                ),
                "seconds": r["seconds"],
                "gen": r["gen"],
                "worker_gen": "",
                "tokens": sum(lens),
                "capped": lens.count(2048),
                "longest": max(lens),
                "grad": r["grad"],
                "splits": len(r["splits"]),
                "old": "",
                "update": "",
                "tail": r["tail"],
                "hits": sum(hits),
                "parsed": formats,
                "outcomes": "".join(map(str, hits)),
            }


def process(arm, seed, bank, tok, pilot=False):
    n = 2 if pilot else 200
    name = ("pilot_v" if arm == "verl" else "pilot_y") if pilot else f"{arm}_{seed}"
    path = ROOT / name
    if not pilot:
        assert (LOG / f"{name}.exit").read_text().strip() == "0"
    order = read(LOG / f"{seed}.order")[: n * 24]
    data = (
        native(path, seed, n, bank, order, tok)
        if arm == "verl"
        else yu(path, seed, n, bank, order, tok)
    )
    key = {"arm": arm, "seed": seed}
    ss = []
    for r in data:
        assert (
            r["seconds"] >= r["gen"] > 0 and math.isfinite(r["grad"]) and r["grad"] >= 0
        )
        txt = r["outcomes"]
        r["mixed"] = sum(len(set(txt[i : i + 4])) == 2 for i in range(0, 96, 4))
        ss.append({**key, **r})
    assert len(ss) == n
    job = {**key, **totals(ss), **monitor(path)}
    job["job_tokens_s"] = job["tokens"] / job["monitor_s"]
    job["job_answers_s"] = job["answers"] / job["monitor_s"]
    print(
        name,
        *[
            round(job[k], 4)
            for k in ("avg_len", "tokens_s", "p95", "answers_s", "reward", "mixed_rate")
        ],
        flush=True,
    )
    return job, ss


def failure_kind(call, gold):
    if call is None:
        return "invalid"
    if call["name"] != gold["name"]:
        return "wrong_tool"
    if (
        call.keys() != gold.keys()
        or call["arguments"].keys() != gold["arguments"].keys()
    ):
        return "wrong_keys"
    return "exact" if call == gold else "wrong_values"


def visibility(row, tok, original=False):
    """Post-hoc literal check on common calls, never an eligibility filter."""
    obj = row["gold"]
    if obj["name"] not in {
        "get_reservation_details",
        "get_flight_status",
        "search_direct_flight",
    }:
        return "other"
    values = list(obj["arguments"].values())
    # Empty reference calls have no literals to check. Keep them in the
    # primary score, without counting them as evidence of visible arguments.
    if not values or not all(isinstance(v, str) and v for v in values):
        return "other"
    text = tok.decode(row["x"], skip_special_tokens=False)
    case = text if original else text.split("END CASE")[0].split("CASE\n")[-1]
    return (
        "present" if all(v.casefold() in case.casefold() for v in values) else "absent"
    )


def evaluate(bank, tok):
    folder = ROOT / "heldout"
    table = []
    hashes = []
    assert sha(SOURCE) == read(OUT / "protocol.json")["source"]
    source = read(SOURCE)
    flags = {i: visibility(r, tok) for i, r in enumerate(bank)}
    context = []
    for i, (raw, row) in enumerate(zip(source, bank, strict=True)):
        assert raw["gold"] == row["gold"] and raw["task"] == row["task"]
        context.append(
            {
                "case": i,
                "target": row["gold"]["name"],
                "original": visibility(raw, tok, original=True),
                "visibility": flags[i],
            }
        )
    save(OUT / "context.csv", context)
    for rank in range(6):
        with (folder / f"{rank}.jsonl").open() as stream:
            for (expected, k), line in zip(policies(), stream, strict=True):
                name, step, digest, rows = json.loads(line)
                assert (name, step) == (expected, k)
                if rank == 0:
                    hashes.append(
                        {
                            "name": name,
                            "step": step,
                            "adapter": sha(
                                checkpoint(name, step) / "adapter_model.safetensors"
                            ),
                        }
                    )
                assert digest == next(
                    h["adapter"]
                    for h in hashes
                    if h["name"] == name and h["step"] == step
                )
                arm, _, seed = name.partition("_")
                assert [row[0] for row in rows] == list(range(192, 616))[rank::6]
                for i, h, ids in rows:
                    t = tok.decode(ids, skip_special_tokens=True)
                    assert 0 < len(ids) <= 2048 and (
                        len(ids) == 2048 or ids[-1] in (151645, 151643)
                    )
                    gold = bank[i]["gold"]
                    call = parsed(t)
                    assert h == score(t, gold)
                    table.append(
                        {
                            "arm": arm,
                            "seed": int(seed or 0),
                            "step": step,
                            "case": i,
                            "task": bank[i]["task"],
                            "tokens": len(ids),
                            "target": gold["name"],
                            "visibility": flags[i],
                            "result": failure_kind(call, gold),
                            "hit": h,
                            "tool": int(
                                call is not None and call["name"] == gold["name"]
                            ),
                            "parsed": int(call is not None),
                            "sha": hashlib.sha256(
                                json.dumps(ids, separators=(",", ":")).encode()
                            ).hexdigest(),
                        }
                    )
    # Independent of the vLLM run, confirm that the adapter snapshots
    # actually changed, with finite tensors and identical parameter layouts.
    from safetensors.torch import load_file

    initial = load_file("long/adapter/adapter_model.safetensors")
    for r in hashes:
        state = load_file(
            checkpoint(r["name"], r["step"]) / "adapter_model.safetensors"
        )
        assert state.keys() == initial.keys()
        assert all(v.shape == initial[k].shape for k, v in state.items())
        r["delta_l2"] = math.sqrt(
            sum(
                float((v.double() - initial[k].double()).square().sum())
                for k, v in state.items()
            )
        )
        assert math.isfinite(r["delta_l2"]) and (r["delta_l2"] == 0) == (r["step"] == 0)
    save(OUT / "checkpoints.csv", hashes)
    save(OUT / "eval.csv", table)
    curve = [
        {"arm": a, "seed": b, "step": c, **eval_totals(rows)}
        for (a, b, c), rows in group(table, "arm", "seed", "step").items()
    ]
    save(OUT / "curve.csv", curve)
    pairs, by_task = paired_eval(table)
    save(OUT / "paired_tasks.csv", by_task)
    save(
        OUT / "vs_initial.csv",
        [{"arm": a, **paired_eval(table, initial_vs=a)[0]} for a in ("verl", "yu")],
    )
    (OUT / "interval.json").write_text(json.dumps(pairs, indent=2) + "\n")
    errors = []
    for (arm, k), part in group(table, "arm", "step").items():
        for label, block in [
            ("all", part),
            *[(key[0], v) for key, v in group(part, "visibility").items()],
        ]:
            errors.append(
                {
                    "arm": arm,
                    "step": k,
                    "visibility": label,
                    "n": len(block),
                    **{
                        c: sum(t["result"] == c for t in block)
                        for c in (
                            "invalid",
                            "wrong_tool",
                            "wrong_keys",
                            "wrong_values",
                            "exact",
                        )
                    },
                }
            )
    save(OUT / "diagnostics.csv", errors)
    return table


def training():
    cfg = read(OUT / "protocol.json")
    check_codes(cfg["scripts"])
    assert cfg["verl"] == version() and all(
        sha(LOG / k) == v for k, v in cfg["inputs"].items()
    )
    os.environ.setdefault("RAYON_NUM_THREADS", "6")
    tok = tokenizer()
    bank = read(LOG / "bank.json")
    save(
        OUT / "preflight.csv",
        [process(a, 271041, bank, tok, True)[0] for a in ["verl", "yu"]],
    )
    jobs = []
    steps = []
    windows = []
    evidence = []
    for arm, seed in JOBS:
        name = f"{arm}_{seed}"
        order = cfg["order"][str(seed)]
        if arm == "verl":
            assert read(LOG / f"{seed}.json")["train"] == [bank[i] for i in order]
        assert order == read(LOG / f"{seed}.order")
        job, ss = process(arm, seed, bank, tok)
        jobs.append(job)
        steps.extend(ss)
        for i in range(0, 200, 25):
            windows.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "start": i + 1,
                    "end": i + 25,
                    **totals(ss[i : i + 25]),
                }
            )
        files = (
            ["overrides.yaml", "scores.jsonl", "steps.txt"]
            if arm == "verl"
            else ["steps.jsonl", "config.json", "shared_end.json"]
        )
        for f in [*files, "console.log", "gpu.csv"]:
            evidence.append({"name": name, "file": f, "sha": sha(ROOT / name / f)})
    save(OUT / "training.csv", jobs)
    save(
        OUT / "pooled.csv",
        [
            {"arm": a, **totals([r for r in steps if r["arm"] == a])}
            for a in ("verl", "yu")
        ],
    )
    save(OUT / "steps.csv", steps)
    save(OUT / "coverage.csv", coverage(steps, cfg["order"]))
    save(OUT / "windows.csv", windows)
    save(OUT / "hashes.csv", evidence)
    return steps, bank, tok


def main():
    steps, bank, tok = training()
    table = evaluate(bank, tok)
    save(OUT / "paired.csv", compare(steps, table))


if __name__ == "__main__":
    main()
