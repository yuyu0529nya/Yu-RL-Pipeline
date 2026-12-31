"""Additional regression audit using P0's teacher-forced loss on the same 424 prefixes."""

import json
import sys
from pathlib import Path

from experiments.p15_prefix import endpoints
from experiments.p15_stats import OUT
from experiments.r2_long import score, worker
from experiments.r2_quality import read_scores
from experiments.r2_stats import save


def report():
    sizes = [r[2] for r in json.loads(Path("results/p0/tasks.json").read_text())[192:]]
    assert len(sizes) == 424 and min(sizes) > 0
    values = read_scores("nll", 616, endpoints, OUT)
    assert len(values) == 46
    rows = []
    for (arm, step), losses in values.items():
        loss = sum(n * v for n, v in zip(sizes, losses[192:], strict=True))
        rows.append(
            {"arm": arm, "step": step, "tokens": sum(sizes), "nll": loss / sum(sizes)}
        )
    save(OUT / "nll.csv", rows)


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    elif sys.argv[1] == "nll" and len(sys.argv) == 2:
        score("nll", "experiments.p15_nll", OUT)
    else:
        worker("nll", int(sys.argv[2]), endpoints, OUT)
