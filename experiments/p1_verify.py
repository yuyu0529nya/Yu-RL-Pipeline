"""Verify the portable P1 evidence and print the headline comparisons on CPU."""

import csv
import json
import statistics as st
from collections import Counter
from hashlib import sha256
from math import isclose
from pathlib import Path

REPORT = Path("results/p1/report")
P4 = Path("results/r2/p4")
SEEDS = (271000, 271041, 271097)


def rows(name, directory=REPORT):
    with (directory / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def verify():
    for line in (REPORT / "checks.sha256").read_text().splitlines():
        expected, name = line.split()
        assert sha256((REPORT / name).read_bytes()).hexdigest() == expected, name
    metrics = {r["arm"]: r for r in rows("training") + rows("training", P4)}
    steps = rows("steps")
    for run in rows("training"):
        ss = [r for r in steps if r["arm"] == run["arm"]]
        assert [int(r["step"]) for r in ss] == list(range(1, 1 + int(run["steps"])))
        tokens = sum(int(r["tokens"]) for r in ss)
        seconds = sum(float(r["seconds"]) for r in ss)
        assert tokens == int(run["tokens"]) and isclose(
            tokens / seconds, float(run["tokens_s"])
        )
    probes = rows("gradient")
    assert len(probes) == 24 and st.mean(float(r["cos"]) for r in probes) >= 0.9999
    assert st.mean(float(r["rel"]) for r in probes) <= 0.01
    names = [f"ipc{s - 271000}" for s in SEEDS]
    peak = max(float(metrics[n]["peak_GiB"]) for n in names)
    assert peak <= 34
    cost = {}
    curves = rows("curves")
    for r in rows("quality"):
        name = r["arm"]
        ss = [z for z in curves if z["arm"] == name]
        assert len(ss) == 26 and ss[-1]["hits"] == r["hits"]
        second = next(
            ss[i]
            for i in range(1, len(ss))
            if min(int(ss[i - 1]["hits"]), int(ss[i]["hits"])) >= 178
        )
        assert second["step"] == r["confirmed_step"]
        cost[name] = float(second["gpu_hours"])
        assert isclose(cost[name], float(r["gpu_hours_to_target"]))
    print("peak GiB", peak)
    for arm in ("base", "tuned", "yu"):
        speed = [
            float(metrics[n]["tokens_s"]) / float(metrics[f"{arm}_{s}"]["tokens_s"])
            for s, n in zip(SEEDS, names)
        ]
        assert min(speed) >= 0.95
        print(
            arm,
            "median speed",
            round(st.median(speed), 4),
            "median time ratio",
            round(st.median(cost[f"{arm}_{s}"] / cost[f"ipc_{s}"] for s in SEEDS), 4),
        )
    episodes = rows("air_episodes")
    diag = rows("air_diagnostics")
    runs = rows("air_runs")
    assert (
        len(episodes)
        == len(diag)
        == json.loads((REPORT / "air_replay.json").read_text())["matched"]
        == 3840
    )
    assert len({(r["arm"], r["id"]) for r in episodes}) == 3840
    keyed = {(r["arm"], r["id"]): r for r in diag}
    for ep in episodes:
        audit = keyed[ep["arm"], ep["id"]]
        assert audit["reason"] == ep["reason"]
        if int(ep["success"]):
            assert int(ep["objective"]) == int(ep["lookup"]) == 1
            assert int(ep["wrote"]) == int(ep["kind"] in {"cancel", "bag", "rename"})
            assert not int(ep["wrote"]) or audit["confirmed"] == "1"
    assert len({r["arm"] for r in runs}) == 16
    by_arm = {}
    for run in runs:
        arm = run["arm"]
        tasks = [r for r in episodes if r["arm"] == arm]
        assert sorted(Counter(r["kind"] for r in tasks).values()) == [48] * 5
        by_arm[arm] = {r["id"]: int(r["success"]) for r in tasks}
        assert sum(by_arm[arm].values()) == int(run["success"])
    for pair in rows("air_paired"):
        delta = []
        for seed in SEEDS:
            a, b = [
                by_arm[name if name == "initial" else f"{name}_{seed}"]
                for name in (pair["baseline"], pair["arm"])
            ]
            delta.extend(b[k] - v for k, v in a.items())
        assert (delta.count(1), delta.count(-1)) == (
            int(pair["won"]),
            int(pair["lost"]),
        )
        assert isclose(100 * sum(delta) / 720, float(pair["delta_pp"]))
    print(len(steps), "steps,", len(episodes), "episodes checked")


if __name__ == "__main__":
    verify()
