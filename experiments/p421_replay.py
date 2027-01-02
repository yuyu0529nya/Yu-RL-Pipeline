"""Offline CPU validation of aggregate throughput and held-out quality."""

import csv
import json
import math
import statistics
import sys
from pathlib import Path

from experiments.p34_report import uncertainty
from experiments.p211_route import rate
from experiments.p421_plan import FORMAL, REPORT, SEEDS, read, sha
from experiments.p421_stats import compare, save, summary_formal


def group_quality(rows, blocks):
    data = {}
    for row in rows:
        key = (row["mode"], row["job"])
        i = int(row["case"])
        assert row["job"] in blocks and row["mode"] in ("quality", "reverse")
        assert int(row["step"]) == 24
        assert row["adapter"] == blocks[row["job"]]["hashes"]["checkpoint_24"]
        assert 0 < int(row["tokens"]) <= 1280
        assert 0 <= int(row["joint"]) <= int(row["call"]) <= 1
        assert i not in data.setdefault(key, {})
        data[key][i] = row
    pairs = {}
    checks = []
    for name in FORMAL:
        left, right = [data[m, name] for m in ("quality", "reverse")]
        assert set(left) == set(right) == set(range(192, 962))
        assert len({r["task"] for r in left.values()}) == 19
        pairs[name] = [left[i] for i in sorted(left)]
        checks.extend(left[i]["sha"] == right[i]["sha"] for i in left)
    detail = []
    for name in (*FORMAL, "verl", "fast"):
        items = (
            pairs[name]
            if name in FORMAL
            else [r for k in "abc" for r in pairs[name + "_" + k]]
        )
        detail.append(
            dict(
                job=name,
                n=len(items),
                call=statistics.mean(int(r["call"]) for r in items),
                joint=statistics.mean(int(r["joint"]) for r in items),
            )
        )
    detail_by_name = {r["job"]: r for r in detail}
    intervals = []
    for key in ("call", "joint"):
        low, high = uncertainty(
            *[[pairs[a + "_" + k] for k in "abc"] for a in ["verl", "fast"]], key
        )
        intervals.append(
            dict(
                metric=key,
                delta_pp=100
                * (detail_by_name["fast"][key] - detail_by_name["verl"][key]),
                lo95=low,
                hi95=high,
            )
        )
    return detail, intervals, sum(checks), len(checks)


def load_csv(dest, name):
    with (dest / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def verify(dest=REPORT, write=False, check_winner=True):
    if check_winner:
        locked = read(dest / "winner.json")
        assert all(sha(dest / k) == v for k, v in locked["signatures"].items())
        ranking = load_csv(dest, "confirm")
        assert (
            max(ranking, key=lambda r: float(r["loop_tps"]))["job"] == locked["winner"]
        )
        assert len(ranking) >= 2
        assert locked["config"] == read(dest / (locked["winner"] + ".json"))["config"]
        assert locked["training_only"] and any(r["job"] == "c_s00" for r in ranking)
        finalists = read(dest / "finalists.json")
        score_order = sorted(
            load_csv(dest, "tuning"),
            key=lambda r: (-float(r["loop_tps"]), float(r["step_s"]), r["job"]),
        )
        assert [r["job"] for r in score_order] == finalists["ranking"]
        top = finalists["ranking"][:3]
        assert finalists["jobs"] == top + ([] if "s00" in top else ["s00"])
        for row in ranking:
            key = row["job"]
            assert key.removeprefix("c_") in finalists["jobs"]
            pilot = read(dest / (key + ".json"))
            prev = read(dest / (key[2:] + ".json"))
            assert (
                pilot["config"] == prev["config"]
                and pilot["steps"] == 5
                and pilot["seed"] == 283
            )
            assert prev["steps"] == 3 and prev["seed"] == 173
    records = {name: read(dest / (name + "_audit.json")) for name in FORMAL}
    for name, r in records.items():
        assert r["name"] == name and r["seed"] == SEEDS["abc".index(name[-1])]
        assert len(r["steps"]) == 24 and r["outer"] - 30 < r["wall"] < r["outer"] + 1.2
        if check_winner:
            spec = read(dest / (name + ".json"))
            assert spec["config"] == (
                locked["config"] if name.startswith("verl_") else None
            )
            assert spec["seed"] == r["seed"] and spec["steps"] == 24
        for j, s in enumerate(r["steps"], 1):
            assert s["step"] == j and len(s["rewards"]) == 96
            assert math.isclose(s["lr"], rate(j - 1, 24), rel_tol=1e-6)
            assert 96 <= s["tokens"] <= 1280 * 96
            assert math.isfinite(s["grad"]) and s["seconds"] >= s["gen"] > 0
            assert s["mixed"] == sum(
                len(set(s["rewards"][i : i + 4])) > 1 for i in range(0, 96, 4)
            )
    performance = load_csv(dest, "performance")
    assert len(performance) == 8
    metrics = {}
    for row in performance:
        arm, tail = row["job"].split("_")
        val = summary_formal(
            [records[arm + "_" + k] for k in ("abc" if tail == "all" else tail)]
        )
        for k, v in val.items():
            if v == "":
                assert row[k] == ""
            else:
                assert math.isclose(float(row[k]), v, rel_tol=1e-10, abs_tol=1e-10), k
        metrics[row["job"]] = val
    compare_rows = load_csv(dest, "pairs")
    assert [r["pair"] for r in compare_rows] == ["a", "b", "c", "all"]
    for row in compare_rows:
        ratios = compare(*[metrics[a + "_" + row["pair"]] for a in ("verl", "fast")])
        for k, v in ratios.items():
            assert math.isclose(float(row[k]), v, abs_tol=1e-10, rel_tol=1e-10)
    detail, ci, same, n = group_quality(load_csv(dest, "eval"), records)
    for key, rows in [("quality", detail), ("intervals", ci)]:
        if write:
            save(key, rows, dest)
        else:
            assert load_csv(dest, key) == [
                {k: str(v) for k, v in row.items()} for row in rows
            ]
    return dict(
        steps=144,
        answers=13824,
        heldout=n,
        repeat_identical=same,
        **ratios,
        call_pp=ci[0]["delta_pp"],
        joint_pp=ci[1]["delta_pp"],
        scope="fixed steps only",
    )


def verify_totals(observed, expected):
    """Allow only rounding drift in float summaries across Python 3.10 and 3.12."""
    assert observed.keys() == expected.keys()
    for k, value in expected.items():
        assert type(observed[k]) is type(value), k
        if isinstance(value, float):
            assert math.isfinite(value) and math.isclose(
                observed[k], value, rel_tol=0, abs_tol=1e-12
            ), k
        else:
            assert observed[k] == value, k


if __name__ == "__main__":
    folder = (
        Path(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != "--verify" else REPORT
    )
    result = verify(folder)
    verify_totals(result, read(folder / "complete.json"))
    print(json.dumps(result))
