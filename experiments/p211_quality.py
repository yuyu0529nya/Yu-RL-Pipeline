"""CPU-only P2-11 quality tables. Frozen terminal results alone enter the primary test.

The two diagnostic contrasts are candidate minus reference. Re-evaluated P2-10
weights supply a separate, paired historical comparison on the new eight shards.
Cold repeats and edited prompts never contribute to endpoint sample size.
"""

import re
from collections import Counter, defaultdict

from experiments import p29_metrics as old
from experiments import p210_metrics as two
from experiments.p27_task import CAP, STEPS
from experiments.p28_plan import CHECKS
from experiments.p29_export import stress_pairs
from experiments.p29_train_signal import band
from experiments.p211_plan import ARMS, schedule

CONTROL = "iid"
SECONDARY = (("verl", CONTROL), (CONTROL, "yu"))


def _validate(batch, modes, metadata):
    """Check case membership, labels, scores and adapter identity for each pass."""
    plan = set()
    for mode in modes:
        for name, step in schedule(mode):
            arm, seed = name.removeprefix("previous_").split("_")
            plan.add((mode, arm, int(seed), step))
    covered = defaultdict(set)
    adapters = {}
    edited = {}
    for r in batch:
        mode = r["mode"]
        block = mode, r["arm"], int(r["seed"]), int(r["step"])
        case = int(r["case"])
        assert block in plan and case in old.CASES and case not in covered[block]
        covered[block].add(case)
        assert int(r["pass"]) == 1 and 0 < int(r["tokens"]) <= CAP
        assert re.fullmatch("[0-9a-f]{64}", r["sha"])
        assert adapters.setdefault(block, r["adapter"]) == r["adapter"]
        turns = int(r["turns"])
        assert turns > 0
        assert r["split"] == ("old" if case < old.CASES.start + 245 else "new")
        label = str(r["task"]), r["split"], turns
        if mode == "primary_stress":
            task, split, actual = metadata[case]
            delta = turns - actual
            assert (task, split) == label[:2]
            assert delta in (0, 1) and edited.setdefault(case, delta) == delta
        elif mode in ("primary", "curve"):
            assert metadata.setdefault(case, label) == label
        else:
            assert metadata[case] == label
        assert r["history_check"] in old.HISTORY
        assert int(r["facts"]) == int(r["history_check"] == "ok")
        assert old._hit(r, "count") == (old._prediction(r["prediction"]) == turns)
        assert int(r["call"]) in (0, 1) and int(r["format"]) in (0, 1)
        assert int(r["joint"]) == int(r["call"]) * int(r["facts"]) * int(r["format"])
    assert set(covered) == plan and all(
        len(cases) == len(old.CASES) for cases in covered.values()
    )
    if edited:
        assert sum(edited.values()) == two.STRESS_CASES
    return [{"case": c} for c, delta in sorted(edited.items()) if delta]


def _view(batch, ref, candidate):
    """Make a fresh two-arm view without modifying rows or any module-level state."""
    roles = {ref: "verl", candidate: "yu"}
    return [dict(r, arm=roles[r["arm"]]) for r in batch if r["arm"] in roles]


def _contrasts(end, draws):
    report = two.paired([r for r in end if r["arm"] in old.PRIMARY], draws=draws)
    for ref, candidate in SECONDARY:
        diag = two.paired(_view(end, ref, candidate), draws=draws)
        for name, records in diag.items():
            dest = "secondary_" + name.removeprefix("paired_")
            for row in records:
                # A control may have better observed quality; it is never a primary.
                out = dict(row, reference=ref, candidate=candidate)
                out["candidate_hits"] = out.pop("yu_hits")
                if "primary" in out:
                    out["primary"] = 0
                report.setdefault(dest, []).append(out)
    return report


def _descriptive(evals, end, repeats, stress):
    """Use the same single-arm metrics for all three arms, deduplicating veRL."""
    report = defaultdict(list)
    for current in ("yu", CONTROL):

        def pair(batch, current=current):
            return _view(batch, "verl", current)

        results = {
            "curve": old.curves(pair(evals)),
            "by_count": two.by_count(pair(end)),
            "determinism": two.determinism(pair(end), pair(repeats)),
            **two.stress_tables(pair(stress), pair(end)),
        }
        counts = []
        for k in CHECKS:
            block = pair(r for r in evals if int(r["step"]) == k)
            counts.extend(dict(z, step=k) for z in two.by_count(block))
        results["count_curve"] = counts
        for name, records in results.items():
            for r in records:
                if r["arm"] == "yu":
                    report[name].append(dict(r, arm=current))
                elif current == "yu":
                    report[name].append(r)
    return dict(report)


def prior_changes(end, prior):
    """Match prompts by seed and case. Only prior Yu is available for the IID control."""
    before = {old._key(r): r for r in prior}
    totals = defaultdict(Counter)
    for r in end:
        arm, seed, case = old._key(r)
        reference = "verl" if arm == "verl" else "yu"
        base = before[reference, seed, case]
        for metric in old.METRICS:
            x, y = old._hit(base, metric), old._hit(r, metric)
            for s in (str(seed), "all"):
                for b in (band(str(r["turns"])), "all"):
                    totals[arm, s, b, metric].update(
                        n=1,
                        prior_hits=x,
                        hits=y,
                        gain=(1 - x) * y,
                        loss=x * (1 - y),
                        both=x * y,
                        neither=(1 - x) * (1 - y),
                    )
    result = []
    for (arm, s, b, metric), c in sorted(totals.items()):
        assert c["n"] == c["gain"] + c["loss"] + c["both"] + c["neither"]
        assert c["hits"] - c["prior_hits"] == c["gain"] - c["loss"]
        result.append(
            dict(
                arm=arm,
                prior_arm="verl" if arm == "verl" else "yu",
                seed=s,
                turns=b,
                metric=metric,
                **c,
                pp=100 * (c["gain"] - c["loss"]) / c["n"],
            )
        )
    return result


def tables(evals, repeat, stress_eval, prior, *, draws=20000):
    """Rows from eval.csv, repeat.csv, stress_eval.csv and prior.csv respectively."""
    assert __debug__ and draws > 0 and set(ARMS) == {*old.PRIMARY, CONTROL}
    metadata = {}
    _validate(evals, ("primary", "curve"), metadata)
    _validate(repeat, ("primary_cold",), metadata)
    eligible = _validate(stress_eval, ("primary_stress",), metadata)
    _validate(prior, ("prior",), metadata)
    old_tasks, new_tasks = [
        {t for t, split, _ in metadata.values() if split == key}
        for key in ("old", "new")
    ]
    assert (
        len(old_tasks) == 7 and len(new_tasks) == 12 and old_tasks.isdisjoint(new_tasks)
    )
    end = [r for r in evals if int(r["step"]) == STEPS]
    stress = stress_pairs(end, stress_eval, eligible)
    return {
        **_contrasts(end, draws),
        **_descriptive(evals, end, repeat, stress),
        "stress": stress,
        "prior_by_count": two.by_count(prior),
        "prior_changes": prior_changes(end, prior),
    }
