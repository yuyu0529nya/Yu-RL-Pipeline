"""Compare actual forked steps. Only the last branch is carried to the next step."""

import json
import math
import statistics
from pathlib import Path

from experiments.dispatch_report import save, verify_samples
from experiments.long_report import overlap
from tau2_rl_pipeline.online_plan import choose, observe

MODES = ("sync", "async", "pool")


def summary(rows):
    return {
        key: round(statistics.mean(r[key] for r in rows), 6)
        for key in (
            "seconds",
            "gen",
            "tail",
            "reduce",
            "publish",
            "overlap",
            "mixed",
            "max_jobs",
            "rerouted",
            "tokens",
        )
    }


def compare(control, treatment):
    def paired(mask):
        keep = [(a, b) for a, b in zip(control, treatment) if mask(b)]
        if not keep:
            return {"steps": 0}
        return {
            "steps": len(keep),
            "faster": sum(a["seconds"] > b["seconds"] for a, b in keep),
            "time_saved_pct": 100
            * (
                1
                - sum(b["seconds"] for a, b in keep)
                / sum(a["seconds"] for a, b in keep)
            ),
            "median_saved_ms": 1000
            * statistics.median(a["seconds"] - b["seconds"] for a, b in keep),
            "mean_saved_ms": 1000
            * statistics.mean(a["seconds"] - b["seconds"] for a, b in keep),
        }

    return {
        "all": paired(lambda b: True),
        "same_rewards": paired(lambda b: b["match_rewards"] == 96),
        "same_answers": paired(lambda b: b["match_sequences"] == 96),
        "identical_weights": sum(b["match_weights"] for b in treatment),
        "identical_sequences": sum(b["match_sequences"] for b in treatment),
        "identical_rewards": sum(b["match_rewards"] for b in treatment),
    }


def main(folder):
    cfg = json.loads((folder / "config.json").read_text())
    assert cfg["world"] == 6 and cfg["adaptive"] and cfg["graphs"] and cfg["paired"]
    steps = list(map(json.loads, (folder / "steps.jsonl").read_text().splitlines()))
    trials = list(map(json.loads, (folder / "trials.jsonl").read_text().splitlines()))
    assert (
        len(steps) == 24
        and len(trials) == 16
        and len({g["start_state"] for g in trials}) == 16
    )
    control = json.loads((folder.parent / "priority" / "config.json").read_text())
    control.setdefault(
        "world", 6
    )  # Six-rank-only baseline, checked in dispatch_report.
    for key in (
        "seed",
        "steps",
        "initial",
        "inputs",
        "gpu_fraction",
        "logs",
        "world",
        "graphs",
        "adaptive",
    ):
        assert cfg[key] == control[key]
    verify_samples(folder / "verified.json", steps, 2304)
    shadow = (t["records"][m] for t in trials for m in t["order"][:-1])
    verify_samples(folder / "shadow_verified.json", shadow, 3072)
    rows = []
    history = {}
    for k, committed in enumerate(steps):
        expected = choose(k, cfg["seed"], history, True)
        assert committed["step"] == k + 1
        assert [s[0] for s in committed["samples"]] == expected
        observe(history, [(i, h) for i, h, y, t in committed["samples"]])
        if k < 8:
            continue
        trial = trials[k - 8]
        assert trial["step"] == k + 1 and set(trial["order"]) == set(MODES)
        records = trial["records"]
        assert records[trial["order"][-1]] == committed
        base = records["sync"]
        for mode in MODES:
            r = records[mode]
            assert r["step"] == k + 1
            assert [s[0] for s in r["samples"]] == expected
            assert math.isclose(
                sum(r[x] for x in ("gen", "tail", "reduce", "publish")),
                r["seconds"],
                abs_tol=1e-6,
            )
            mixed = [i for i, s in enumerate(r["samples"]) if 0 < sum(s[1]) < 4]
            route = r["routes"] if mode == "pool" else [[i, i // 4] for i in mixed]
            assert sorted(i for i, dest in route) == mixed
            assert all(0 <= dest < 6 for i, dest in route)
            assert math.isfinite(r["grad"]) and (r["grad"] > 0 or not mixed)
            bw = r["backwards"]
            assert {rank for a, b, n, rank in bw} == set(range(6))
            assert len(r["generations"]) == 6
            assert all(0 <= a < b <= r["gen"] for a, b in r["generations"])
            assert all(
                0 <= a <= b <= r["gen"] + r["tail"] + 1e-6 for a, b, n, rank in bw
            )
            loads = [
                sum(n for a, b, n, dest in bw if dest == rank) for rank in range(6)
            ]
            assert loads == [
                sum(dest == rank for i, dest in route) for rank in range(6)
            ]
            hidden = overlap(r["generations"], [x[:3] for x in bw])
            assert mode != "sync" or hidden == 0
            rows.append(
                {
                    "step": k + 1,
                    "mode": mode,
                    "order": 1 + trial["order"].index(mode),
                    "seconds": r["seconds"],
                    "gen": r["gen"],
                    "tail": r["tail"],
                    "reduce": r["reduce"],
                    "publish": r["publish"],
                    "overlap": hidden,
                    "mixed": len(mixed),
                    "tokens": sum(len(ids) for s in r["samples"] for ids in s[2]),
                    "max_jobs": max(loads),
                    "rerouted": sum(i // 4 != dest for i, dest in route),
                    "match_weights": int(r["weights"] == base["weights"]),
                    "match_sequences": sum(
                        x == y
                        for s, t in zip(base["samples"], r["samples"])
                        for x, y in zip(s[2], t[2])
                    ),
                    "match_rewards": sum(
                        x == y
                        for s, t in zip(base["samples"], r["samples"])
                        for x, y in zip(s[1], t[1])
                    ),
                }
            )
    by_mode = {m: [r for r in rows if r["mode"] == m] for m in MODES}
    report = {
        "mean": {m: summary(v) for m, v in by_mode.items()},
        "vs_sync": {m: compare(by_mode["sync"], by_mode[m]) for m in ("async", "pool")},
    }
    save("trials.csv", rows)
    (folder.parent / "trials.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main(Path("results/dispatch/paired"))
