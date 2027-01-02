"""Recompute the 200-step comparison from the anonymized audit records on CPU."""

import argparse
import json
import math
import re

from experiments.p27_metrics import different
from experiments.p27_task import N
from experiments.p42_replay import check_csv
from experiments.p43_errors import diagnostics
from experiments.p43_eval import summarize
from experiments.p43_plot import render
from experiments.p43_train import CHECKS, MARGIN_PP, PREV, REPORT, STEPS, TARGET, argv
from experiments.p211_route import rate
from experiments.p421_plan import DEVICES, FORMAL, SEEDS, Config, read, sha
from experiments.p421_replay import load_csv, verify_totals
from experiments.p421_stats import compare, summary_formal


def protocol():
    spec = read(REPORT / "protocol.json")
    assert spec["winner"] == sha(PREV / "winner.json")
    assert spec["source"] == sha(PREV / "protocol.json")
    assert spec["config"] == read(PREV / "winner.json")["config"]
    assert spec["seeds"] == list(SEEDS) and spec["jobs"] == list(FORMAL)
    assert spec["checks"] == list(CHECKS) and spec["steps"] == STEPS == 200
    assert spec["devices"] == DEVICES and spec["historical_cases"] == 770
    assert spec["prompts"] == 24 and spec["replies"] == 4 and spec["cap"] == 1280
    assert spec["target"] == TARGET and spec["consecutive"] == 2
    assert spec["margin_pp"] == MARGIN_PP
    config = Config(**spec["config"])
    assert spec["commands"] == {job: argv(job, config) for job in FORMAL}


def check_job(job, data):
    assert data["name"] == job and data["seed"] == SEEDS["abc".index(job[-1])]
    assert len(data["steps"]) == STEPS and 0 < data["wall"] <= data["outer"] + 1.2
    for k in CHECKS:
        assert re.fullmatch("[0-9a-f]{64}", data["hashes"][f"checkpoint_{k}"])
    for j, row in enumerate(data["steps"]):
        assert row["step"] == j + 1 and row["seconds"] >= row["gen"] > 0
        assert math.isclose(row["lr"], rate(j, STEPS), rel_tol=1e-6)
        assert math.isfinite(row["grad"]) and row["grad"] >= 0
        assert 96 <= row["tokens"] <= 96 * 1280 and 0 <= row["capped"] <= 96
        for scores, total, groups, values in (
            ("rewards", "points", "mixed", "012345678"),
            ("calls", "correct", "mixed_call", "01"),
            ("strict", "joint", "mixed_joint", "01"),
        ):
            seq = row[scores]
            assert len(seq) == 96 and set(seq) <= set(values)
            assert sum(map(int, seq)) == row[total] and different(seq) == row[groups]
        assert all(a <= b for a, b in zip(row["strict"], row["calls"], strict=True))
    return summary_formal([data])


def windows(records):
    """Pool matched steps across the three seeds before computing rates."""
    for start, stop in zip((0, *CHECKS[:-1]), CHECKS, strict=True):
        for arm in ("verl", "fast"):
            rows = [
                row
                for key in "abc"
                for row in records[f"{arm}_{key}"]["steps"][start:stop]
            ]
            assert len(rows) == 60
            groups = len(rows) * 24
            elapsed = sum(r["seconds"] for r in rows)
            mixed = sum(r["mixed"] for r in rows)
            yield dict(
                arm=arm,
                first_step=start + 1,
                last_step=stop,
                groups=groups,
                mixed=mixed,
                effective=mixed / groups,
                effective_s=mixed / elapsed,
                mean_len=sum(r["tokens"] for r in rows) / (4 * groups),
                step_s=elapsed / len(rows),
            )


def transitions(observed):
    """Count wins and losses on the same seed and held-out prefix, once per pair."""
    endpoint = {}
    for row in observed:
        if int(row["step"]) == STEPS:
            key = row["mode"], row["job"], int(row["case"])
            assert key not in endpoint
            endpoint[key] = row
    for name in FORMAL:
        for i in range(N, N + 770):
            first = endpoint["curve", name, i]
            second = endpoint["reverse", name, i]
            if first["sha"] == second["sha"]:
                for key in ("tokens", "call", "joint"):
                    assert first[key] == second[key]
    for metric in TARGET:
        for letters in ("a", "b", "c", "abc"):
            pairs = [
                tuple(
                    int(endpoint["curve", f"{arm}_{letter}", i][metric])
                    for arm in ("verl", "fast")
                )
                for letter in letters
                for i in range(N, N + 770)
            ]
            yield dict(
                seed=SEEDS["abc".index(letters)] if len(letters) == 1 else "all",
                metric=metric,
                count=len(pairs),
                verl=sum(v for v, _ in pairs),
                fast=sum(f for _, f in pairs),
                improved=pairs.count((0, 1)),
                regressed=pairs.count((1, 0)),
            )


def verify(partial=False):
    protocol()
    records = {}
    for job in FORMAL:
        path = REPORT / f"{job}_audit.json"
        if partial and not path.exists():
            break
        records[job] = read(path)
        check_job(job, records[job])
    progress = dict(verified_jobs=list(records), steps=STEPS * len(records))
    if partial and len(records) < len(FORMAL):
        return progress

    performance, pairs = [], []
    for tail in ("a", "b", "c", "all"):
        for arm in ("verl", "fast"):
            block = [records[f"{arm}_{k}"] for k in ("abc" if tail == "all" else tail)]
            performance.append(dict(job=f"{arm}_{tail}", **summary_formal(block)))
        pairs.append(dict(pair=tail, **compare(*performance[-2:])))
    check_csv(load_csv(REPORT, "performance"), performance)
    check_csv(load_csv(REPORT, "pairs"), pairs)
    verify_totals(pairs[-1], read(REPORT / "trained.json"))
    if partial:
        return dict(**progress, comparison=pairs[-1], windows=list(windows(records)))

    observed = load_csv(REPORT, "eval")
    cases = {r["case"]: r["task"] for r in load_csv(PREV, "eval")}
    assert len(cases) == 770 and len(set(cases.values())) == 19
    assert len(observed) == 66 * len(cases)
    for r in observed:
        assert r["mode"] in ("curve", "reverse")
        assert cases[r["case"]] == r["task"] and re.fullmatch("[0-9a-f]{64}", r["sha"])
    curves, costs, ci, final = summarize(records, observed)
    for key, rows in (("curve", curves), ("targets", costs), ("intervals", ci)):
        check_csv(load_csv(REPORT, key), rows)
    verify_totals(final, read(REPORT / "complete.json"))
    assert math.isclose(final["fixed_step_savings"], pairs[-1]["fixed_steps_saved"])
    assert render() == (REPORT / "convergence.svg").read_text()
    return dict(
        **final, transitions=list(transitions(observed)), **diagnostics(observed)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true")
    group.add_argument("--partial", action="store_true")
    print(json.dumps(verify(p.parse_args().partial)))
