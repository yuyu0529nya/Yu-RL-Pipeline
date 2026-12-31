"""Independent end-to-end reproducibility with the full optimized configuration."""

import statistics as st
import sys

from experiments.p15_stats import OUT, ROOT, SEEDS, run
from experiments.r2_stats import records, save


def compare(arm="det", sync="syn"):
    a, b = (records(ROOT / n / "steps.jsonl") for n in (sync + "0", arm + "0"))
    assert len(a) == len(b) == 200
    rows = []
    for step, (x, y) in enumerate(zip(a, b, strict=True), 1):
        assert step == x["step"] == y["step"]
        pairs = list(zip(x["samples"], y["samples"], strict=True))
        rows.append(
            {
                "step": step,
                "diff_slots": sum(i[0] != j[0] for i, j in pairs),
                "diff_design": int(x.get("design") != y.get("design")),
                "diff_reward": sum(
                    a != b for i, j in pairs for a, b in zip(i[1], j[1], strict=True)
                ),
                "diff_seq": sum(
                    a != b for i, j in pairs for a, b in zip(i[2], j[2], strict=True)
                ),
                "diff_grad_norm": int(x["grad"] != y["grad"]),
                "diff_weight": int(x["weights"] != y["weights"]),
                "sync_s": x["seconds"],
                "pool_s": y["seconds"],
                "sync_sha": x["weights"],
                "pool_sha": y["weights"],
            }
        )
    summary = {
        k: sum(r[k] for r in rows)
        for k in rows[0]
        if k.startswith("diff_") or k.endswith("_s")
    }
    save(OUT / ("cold.csv" if arm == "det" else "bat_cold.csv"), rows)
    print(summary)
    return summary


def main():
    arm, sync = ("bat", "bsy") if "bat" in sys.argv else ("det", "syn")
    trials = [run(seed, arm) for seed in SEEDS]
    trials.append(run(271000, sync))
    for file, ix in [
        ("training", 0),
        ("steps", 1),
        ("paired", 2),
        ("hashes", 3),
        ("selections", 4),
    ]:
        save(
            OUT / (arm + "_" + file + ".csv"),
            [row for t in trials for row in t[ix]]
            if ix in (1, 4)
            else [t[ix] for t in trials],
        )
    print(
        {
            k: st.mean(t[0][k] for t in trials[:-1])
            for k in (
                "tokens_s",
                "mixed_s",
                "seconds",
                "gpu_pct",
                "mixed_pct",
                "peak_GiB",
            )
        }
    )
    diff = compare(arm, sync)
    assert not any(v for k, v in diff.items() if k.startswith("diff_"))


if __name__ == "__main__":
    main()
