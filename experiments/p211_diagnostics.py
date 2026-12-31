"""Direct count-token comparisons and generation timelines from online traces.

The logged pre-replacement draw is only a one-token counterfactual at the current
Yu weights. It does not contain a different continuation, reward, or gradient.
"""

import json
import statistics
import sys
from collections import Counter, defaultdict

from experiments.p23_plan import sha
from experiments.p27_task import SEEDS, tokenizer
from experiments.p29_train_signal import band
from experiments.p31_devices import mapping
from experiments.p211_data import rows
from experiments.p211_plan import JOBS, ROOT
from experiments.p211_queue import SCALE, SCALING
from experiments.r2_stats import save


def token_comparison(old, new, answer):
    assert len(old) == len(new) == 4 and 1 <= answer <= 9
    result = {"groups": 1}
    for key, seq in [("original", old), ("stratified", new)]:
        hits = seq.count(answer + 15)
        result.update(
            {
                key + "_hits": hits,
                key + "_none": int(not hits),
                key + "_mixed": int(0 < hits < 4),
                key + "_nondigit": sum(not 15 <= v <= 24 for v in seq),
            }
        )
    return result


def breakdown(p, w, seconds):
    assert len(p["generations"]) == w
    start, end = zip(*p["generations"])
    assert all(0 <= a <= b <= p["gen"] for a, b in p["generations"])
    assert abs(seconds - sum(p[k] for k in ("gen", "tail", "reduce", "publish"))) < 1e-6
    # Sum consumer time across GPUs. Intersect it with the generation window
    # rather than adding the durations of concurrent workers to wall time.
    durations = [b - a for a, b, _, _ in p["backwards"]]
    overlap = sum(max(0, min(b, p["gen"]) - a) for a, b, _, _ in p["backwards"])
    assert 0 <= overlap <= sum(durations) + 1e-6 and min(start, default=0) >= 0
    return {
        **{k: p[k] for k in ("seconds", "gen", "tail", "reduce", "publish")},
        "finish_spread": max(end) - min(end),
        "backward_gpu_s": sum(durations),
        "overlap_gpu_s": overlap,
    }


def extract(scale):
    root = SCALE if scale else ROOT
    output = root / "report"
    plan = (
        [("yu", 271000, w) for a, w in SCALING if a == "yu"]
        if scale
        else [(a, s, 8) for a, s in JOBS if a != "verl"]
    )
    hashes = {
        (r["arm"], int(r["seed"]), int(r["world"]), r["file"]): r["sha"]
        for r in rows("hashes", output)
    }
    mix = rows("mix")
    tok = tokenizer()
    assert all(tok.decode([15 + i]) == str(i) for i in range(10))
    by_slot = []
    by_step = []
    for a, s, w in plan:
        if scale and (a, s, w, "steps.jsonl") not in hashes:
            continue
        path = root / f"{a}_{w if scale else s}"

        def checked(name, a=a, s=s, w=w, path=path):
            assert hashes[a, s, w, name] == sha(path / name)
            return path / name

        seen = set()
        n = 24 if scale else 200
        with checked("steps.jsonl").open() as f:
            for step, l in enumerate(f, 1):
                p = json.loads(l)
                assert p["step"] == step
                by_step.append(
                    {
                        "arm": a,
                        "seed": s,
                        "world": w,
                        "step": step,
                        **breakdown(p, w, p["seconds"]),
                    }
                )
        assert step == n
        if a == "iid":
            continue
        for rank in mapping(w) if scale else range(w):
            with checked(f"strata_{rank}.jsonl").open() as f:
                for step, l in enumerate(f, 1):
                    b = json.loads(l)
                    assert b["step"] == step
                    events = defaultdict(list)
                    for j, k, old, new, *_ in b["events"]:
                        events[j].append((k, old, new))
                    for j, i in enumerate(b["indices"]):
                        assert i not in seen
                        seen.add(i)
                        ev = events[j]
                        if len(ev) != 4:
                            continue
                        k, x, y = zip(*sorted(ev))
                        assert k == (0, 1, 2, 3)
                        by_slot.append(
                            {
                                "seed": s,
                                "world": w,
                                "step": step,
                                "idx": i,
                                "old": " ".join(map(str, x)),
                                "new": " ".join(map(str, y)),
                            }
                        )
        assert len(seen) == 24 * n and len(mix) == 4800
    save(output / "token_pairs.csv", by_slot)
    save(output / "timelines.csv", by_step)


def summaries(folder):
    mix = rows("mix")
    strata = {(z["seed"], z["world"], z["step"]): z for z in rows("strata", folder)}
    covered = Counter()
    direct = defaultdict(Counter)
    seen = set()
    for r in rows("token_pairs", folder):
        s, w, k, i = r["seed"], r["world"], r["step"], int(r["idx"])
        assert int(s) in SEEDS and (s, w, i) not in seen
        seen.add((s, w, i))
        covered[s, w, k] += 1
        z = mix[i]
        c = token_comparison(
            *[list(map(int, r[f].split())) for f in ("old", "new")], int(z["turns"])
        )
        for seed in [s, "all"]:
            for b in (band(z["turns"]), "all"):
                direct[seed, int(w), b].update(c)
    assert covered == Counter({k: int(v["full_groups"]) for k, v in strata.items()})
    steps = {
        (r["arm"], r["seed"], r["world"], r["step"]): r
        for r in rows("steps", folder)
        if r["arm"] != "verl"
    }
    times = defaultdict(list)
    for r in rows("timelines", folder):
        a, s, w = r["arm"], r["seed"], r["world"]
        actual = steps.pop((a, s, w, r["step"]))
        assert all(r[key] == actual[key] for key in ("seconds", "gen", "tail"))
        for seed in (s, "all"):
            times[a, int(w), seed].append(r)
    assert not steps
    timeline = []
    for (a, w, s), part in sorted(times.items()):
        means = {
            k: statistics.mean(float(r[k]) for r in part)
            for k in (
                "seconds",
                "gen",
                "tail",
                "reduce",
                "publish",
                "finish_spread",
                "backward_gpu_s",
                "overlap_gpu_s",
            )
        }
        timeline.append(
            {
                "arm": a,
                "world": w,
                "seed": s,
                "steps": len(part),
                **means,
                "overlap_fraction": means["overlap_gpu_s"] / means["backward_gpu_s"],
            }
        )
    return {
        "direct": [
            {"seed": s, "world": w, "turns": b, **c}
            for (s, w, b), c in sorted(direct.items())
        ],
        "profile": timeline,
    }


if __name__ == "__main__":
    assert __debug__ and sys.argv[1] in ("scale", "train")
    extract(sys.argv[1] == "scale")
