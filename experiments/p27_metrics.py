"""Matched work, joint accuracy, threshold confirmation, and paired task bootstrap."""

import statistics as st

from experiments.p26_stats import group, p95, paired_eval
from experiments.p27_plan import GAINS
from experiments.p27_task import CHECKS, SEEDS, STEPS, reward


def different(values):
    assert len(values) % 4 == 0
    return sum(len(set(values[j : j + 4])) > 1 for j in range(0, len(values), 4))


def signal(rows):
    scores = [int(8 * reward(r)) for r in rows]
    calls = [int(r["call"]) for r in rows]
    hard = [int(r["joint"]) for r in rows]
    return {
        "rewards": "".join(map(str, scores)),
        "calls": "".join(map(str, calls)),
        "strict": "".join(map(str, hard)),
        "mixed": different(scores),
        "mixed_call": different(calls),
        "mixed_joint": different(hard),
        "points": sum(scores),
        "correct": sum(calls),
        "joint": sum(hard),
        **{
            k: sum(int(t[k]) for t in rows)
            for k in ("facts", "format", "valid", "long", "sections", "body")
        },
    }


def totals(rows):
    n = 96 * len(rows)

    def total(k):
        return sum(int(t[k]) for t in rows)

    seconds = [float(t["seconds"]) for t in rows]
    wall = sum(seconds)
    gen = sum(float(t["gen"]) for t in rows)
    return {
        "steps": len(rows),
        "answers": n,
        "tokens": total("tokens"),
        "seconds": wall,
        "gpu_h": wall / 600,
        "tok_s": total("tokens") / wall,
        "answers_s": n / wall,
        "length": total("tokens") / n,
        "p95": p95(seconds),
        "mean": st.mean(seconds),
        "gen": gen / len(rows),
        "after": (wall - gen) / len(rows),
        "mixed": total("mixed"),
        "effective": total("mixed") * 4 / n,
        "effective_s": total("mixed") / wall,
        "call_mixed": total("mixed_call") * 4 / n,
        "joint_mixed": total("mixed_joint") * 4 / n,
        "reward": total("points") / (8 * n),
        "call": total("correct") / n,
        "joint": total("joint") / n,
        **{
            k: total(k) / n
            for k in ("facts", "format", "long", "sections", "body", "valid", "capped")
        },
        "splits": total("splits"),
    }


def quality(rows):
    n = len(rows)
    return {
        "n": n,
        "hits": sum(int(r["joint"]) for r in rows),
        "calls": sum(int(r["call"]) for r in rows),
        **{
            k: st.mean(int(r[k]) for r in rows)
            for k in (
                "valid",
                "tool",
                "call",
                "facts",
                "long",
                "sections",
                "format",
                "joint",
                "body",
                "tokens",
            )
        },
    }


def passes(initial, row, pp):
    return (
        100 * (float(row["joint"]) - float(initial["joint"])) >= pp - 1e-9
        and 100 * (float(row["call"]) - float(initial["call"])) >= -2 - 1e-9
        and float(row["tokens"]) >= 512
    )


def confirmed(initial, points, pp):
    prior = False
    for r in points:
        now = passes(initial, r, pp)
        if now and prior:
            return int(r["step"])
        prior = now
    return 0


def curves(steps, scores):
    runs = group(steps, "arm", "seed")
    init = quality([r for r in scores if r["arm"] == "initial"])
    out = [{"arm": "initial", "seed": 0, "step": 0, "gpu_h": 0.0, **init}]
    gates = []
    for (arm, seed), run in runs.items():
        assert [int(r["step"]) for r in run] == list(range(1, STEPS + 1))
        sub = []
        for k in CHECKS:
            batch = [
                r
                for r in scores
                if r["arm"] == arm
                and str(r["seed"]) == str(seed)
                and int(r["step"]) == k
            ]
            assert len(batch) == init["n"]
            sub.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "step": k,
                    "gpu_h": sum(float(r["seconds"]) for r in run[:k]) / 600,
                    **quality(batch),
                }
            )
        out += sub
        for pp in GAINS:
            k = confirmed(init, sub, pp)
            row = next((r for r in sub if int(r["step"]) == k), None)
            gates.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "gain_pp": pp,
                    "target": init["joint"] + pp / 100,
                    "step": k or "",
                    **{
                        c: row[c] if row else ""
                        for c in ("gpu_h", "joint", "call", "tokens")
                    },
                }
            )
    return out, gates


def costs(gates):
    out = []
    for (pp,), part in group(gates, "gain_pp").items():
        complete = []
        for (seed,), pair in group(part, "seed").items():
            a, b = [next(t for t in pair if t["arm"] == s) for s in ("verl", "yu")]
            v, y = a["gpu_h"], b["gpu_h"]
            delta = ratio = frac = ""
            if v and y:
                delta = float(v) - float(y)
                ratio = float(v) / float(y)
                frac = 1 - 1 / ratio
                complete.append((float(v), float(y)))
            out.append(
                {
                    "gain_pp": pp,
                    "seed": seed,
                    "verl_step": a["step"],
                    "yu_step": b["step"],
                    "verl_h": v,
                    "yu_h": y,
                    "saved_h": delta,
                    "ratio": ratio,
                    "saving": frac,
                }
            )
        if len(complete) == len(SEEDS):
            v, y = map(sum, zip(*complete))
            out.append(
                {
                    "gain_pp": pp,
                    "seed": "all",
                    "verl_step": "",
                    "yu_step": "",
                    "verl_h": v,
                    "yu_h": y,
                    "saved_h": v - y,
                    "ratio": v / y,
                    "saving": 1 - y / v,
                }
            )
    return out


def intervals(scores):
    results = []
    for key in ("joint", "call"):
        rows = [{**r, "hit": r[key]} for r in scores if int(r["step"]) in (0, STEPS)]
        for arm in [None, "verl", "yu"]:
            stats, _ = paired_eval(rows, initial_vs=arm)
            results.append(
                {
                    "metric": key,
                    "ref": "initial" if arm else "verl",
                    "candidate": arm or "yu",
                    **stats,
                }
            )
    return results
