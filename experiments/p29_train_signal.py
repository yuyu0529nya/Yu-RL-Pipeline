"""Post-hoc training-only diagnostics from the exported four-answer groups."""

from collections import Counter, defaultdict
from itertools import product

from experiments.p27_task import SEEDS, STEPS, N
from experiments.p29_eval import OUT
from experiments.p29_export import rows
from experiments.p29_metrics import ARMS
from experiments.p29_verify import sources, training
from experiments.r2_inputs import make
from experiments.r2_stats import save


def group_signal(scores):
    """Recover joint history correctness, never exact count, from the reward."""
    assert len(scores) == 4 and all(x in (0, 1, 2, 3, 4, 5, 6, 8) for x in scores)
    facts = sum(v in (2, 3, 6, 8) for v in scores)
    return Counter(
        groups=1,
        effective=int(len(set(scores)) > 1),
        history_hits=facts,
        mixed_history=int(0 < facts < 4),
        no_history=int(not facts),
        flat_no_history=int(not facts and len(set(scores)) == 1),
        flat_five=int(all(v == 5 for v in scores)),
        joint_hits=scores.count(8),
    )


def band(turns):
    return turns if int(turns) < 4 else "4+"


def distributions(cases, mix):
    for name, part in [
        ("fixed", cases[:N]),
        ("mix", mix),
        ("mix_unsplit", [x for x in mix if x["mode"] != "split"]),
        ("mix_split", [x for x in mix if x["mode"] == "split"]),
        ("held", cases[N:]),
    ]:
        for k in ("1", "2", "3", "4+"):
            subset = [x for x in part if band(x["turns"]) == k]
            yield {
                "source": name,
                "turns": k,
                "positions": len(subset),
                "total": len(part),
                "histories": len({x["history"] for x in subset}),
                "tasks": len({x["task"] for x in subset}),
            }


def tables(cases, mix):
    counts = defaultdict(Counter)
    obs = defaultdict(Counter)
    orders = {s: make(STEPS, s) for s in SEEDS}
    for t in rows("steps"):
        a, s, j = t["arm"], int(t["seed"]), int(t["step"]) - 1
        step_totals = Counter()
        for i in range(24):
            pos = j * 24 + i
            idx = orders[s][pos]
            r = cases[idx] if a == "data" else mix[pos // N * N + idx]
            values = list(map(int, t["rewards"][4 * i : 4 * i + 4]))
            item = group_signal(values)
            step_totals.update(item)
            counts[a, s, j // 40, band(r["turns"])].update(item)
        for key, field in [
            ("effective", "mixed"),
            ("history_hits", "facts"),
            ("joint_hits", "joint"),
        ]:
            assert step_totals[key] == int(t[field])
    for t in rows("train_counts"):
        n = int(t["n"])
        c = obs[t["arm"], int(t["seed"]), (int(t["end"]) - 1) // 40, band(t["actual"])]
        c.update(
            {
                "answers": n,
                "count_hits": n * int(t["prediction"] == t["actual"]),
                "predicted_three": n * int(t["prediction"] == "3"),
            }
        )
    assert counts.keys() == obs.keys()
    for key, c in counts.items():
        assert 4 * c["groups"] == obs[key]["answers"]
        assert obs[key]["count_hits"] >= c["history_hits"]
        c.update(obs[key])
    result = []
    for a, s, k, b in product(ARMS, (*SEEDS, "all"), range(5), ("1", "2", "3", "4+")):
        c = Counter()
        for seed in SEEDS if s == "all" else [s]:
            c.update(counts[a, seed, k, b])
        result.append(
            dict(arm=a, seed=s, start=40 * k + 1, end=40 * (k + 1), turns=b, **c)
        )
    assert sum(r["groups"] for r in result if r["seed"] == "all") == 72000
    return result


if __name__ == "__main__":
    assert __debug__
    cases, mix, _ = sources()
    training(cases, mix)
    dest = OUT.parent / "diagnosis"
    dest.mkdir(exist_ok=True)
    save(dest / "coverage.csv", list(distributions(cases, mix)))
    save(dest / "signal.csv", tables(cases, mix))
