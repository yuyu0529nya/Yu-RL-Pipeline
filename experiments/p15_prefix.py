"""Check for loss of exact first calls on P0's old 424 prefix regression set."""

import json
import statistics as st
import sys
from pathlib import Path

from experiments.p15_eval import policies
from experiments.p15_stats import OUT, SEEDS
from experiments.r2_long import score, worker
from experiments.r2_quality import paired_interval, read_scores
from experiments.r2_stats import save


def endpoints(mode):
    for name, path in policies():
        yield (
            name,
            0
            if name == "initial"
            else 40
            if name.startswith("post_initial_")
            else 240
            if name.startswith("post_")
            else 200,
            path,
        )


def report():
    data = read_scores("greedy", 616, endpoints, OUT)
    labels = [x[0] for x in json.loads(Path("results/p0/tasks.json").read_text())[192:]]
    scores = {a: [r[0] for r in rows[192:]] for (a, k), rows in data.items()}
    assert all(len(v) == 424 for v in scores.values())
    rows = [
        {"arm": k, "hits": sum(v), "pct": 100 * sum(v) / 424} for k, v in scores.items()
    ]

    def matrix(a):
        return [scores[a if a == "initial" else f"{a}_{s}"] for s in SEEDS]

    output = []
    arms = ("initial", "base", "tuned", "mix", "new", "det", "bat")
    for a, b in (
        [
            (a, "post_bat")
            for a in ("base", "tuned", "post_base", "post_tuned", "post_initial")
        ]
        + [(a, "bat") for a in ("base", "tuned", "mix", "det")]
        + [(a, "post_det") for a in ("base", "tuned", "post_base", "post_tuned")]
        + [(a, "det") for a in ("base", "tuned", "mix")]
        + [(a, "post_" + a) for a in arms]
        + [(a, "mix") for a in ("base", "tuned", "new")]
        + [(a, "post_mix") for a in ("base", "tuned", "post_base", "post_tuned")]
    ):
        first = matrix(a)
        second = matrix(b)
        output.append(
            {
                "control": a,
                "candidate": b,
                "control_hits": st.mean(map(sum, first)),
                "candidate_hits": st.mean(map(sum, second)),
                **paired_interval(first, second, labels),
            }
        )
    save(OUT / "prefix.csv", rows)
    save(OUT / "prefix_effects.csv", output)
    print((OUT / "prefix_effects.csv").read_text())


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    elif len(sys.argv) == 2:
        score("greedy", "experiments.p15_prefix", OUT)
    else:
        from experiments.p15_shrink import install

        install(True)
        worker("greedy", int(sys.argv[2]), endpoints, OUT)
