"""Re-evaluate every eighth shared checkpoint using the original 616-row bank."""

import json
import statistics as st
import sys
from pathlib import Path

from experiments import r2_chart as chart
from experiments.p1_stats import CONTROL, EXPORT, LONG, ROOT, digest, read_csv
from experiments.r2_long import SEEDS, score, worker
from experiments.r2_quality import confirmed, paired_interval, read_scores
from experiments.r2_stats import save


def policies(mode):
    yield "initial", 0, Path("long/adapter")
    for seed, name in zip(SEEDS, LONG, strict=True):
        for k in range(8, 201, 8) if mode == "greedy" else [200]:
            yield f"ipc_{seed}", k, ROOT / name / f"v{k}"


def sensitivity(curves):
    results = []
    for target in range(176, 181):

        def cost(a, seed, threshold=target):
            series = [r for r in curves if r["arm"] == f"{a}_{seed}"]
            assert [int(r["step"]) for r in series] == list(range(0, 201, 8))
            stop = confirmed([int(r["hits"]) for r in series], threshold)
            return float(series[stop // 8]["gpu_hours"]) if stop else None

        for a in ("base", "tuned", "yu"):
            values = []
            row = {"target": target, "control": a}
            for seed in SEEDS:
                x, y = cost(a, seed), cost("ipc", seed)
                ratio = x / y if x and y else None
                row[f"speed_{seed}"] = ratio
                if ratio:
                    values.append(ratio)
            row["pairs"] = len(values)
            row["median"] = st.median(values) if len(values) == 3 else None
            results.append(row)
    return results


def report():
    old = read_scores("greedy", 616)
    scores = read_scores("greedy", 616, policies, EXPORT)
    nll = read_scores("nll", 616, policies, EXPORT)
    tasks = json.loads(Path("results/p0/tasks.json").read_text())[192:]
    labels = [r[0] for r in tasks]
    lengths = [r[2] for r in tasks]

    def held(x):
        return [r[0] for r in x[192:]]

    assert held(old["initial", 0]) == held(scores["initial", 0])

    def control(f):
        return [r for r in read_csv(CONTROL / f) if not r["arm"].startswith("new_")]

    summary = control("quality.csv")
    curves = control("curves.csv")
    train = control("training.csv")
    steps = read_csv(EXPORT / "steps.csv")
    ipc_train = {r["arm"]: r for r in read_csv(EXPORT / "training.csv")}
    sha_file = EXPORT / "hashes.csv"
    if not sha_file.exists():
        hashes = []
        for arm, k, path in policies("greedy"):
            hashes.append(
                {
                    "name": arm,
                    "step": k,
                    "sha256": digest(path / "adapter_model.safetensors"),
                }
            )
        save(sha_file, hashes)
    for seed, name in zip(SEEDS, LONG, strict=True):
        seconds = [float(r["seconds"]) for r in steps if r["arm"] == name]
        assert len(seconds) == 200
        arm = f"ipc_{seed}"
        train.append({**ipc_train[name], "arm": arm})
        hit = []
        for k in range(0, 201, 8):
            key = (arm, k) if k else ("initial", 0)
            h = sum(held(scores[key]))
            hit.append(h)
            loss = ""
            if key in nll:
                loss = sum(
                    v * l for v, l in zip(nll[key][192:], lengths, strict=True)
                ) / sum(lengths)
            secs = sum(seconds[:k])
            curves.append(
                {
                    "arm": arm,
                    "step": k,
                    "seconds": secs,
                    "gpu_hours": secs / 600,
                    "hits": h,
                    "accuracy": 100 * h / 424,
                    "nll": loss,
                }
            )
        stop = confirmed(hit)
        summary.append(
            {
                "arm": arm,
                "hits": hit[-1],
                "nll": loss,
                "confirmed_step": stop,
                "gpu_hours_to_target": sum(seconds[:stop]) / 600 if stop else "",
                "total_gpu_hours": secs / 600,
                "tokens_s": ipc_train[name]["tokens_s"],
            }
        )
    intervals = []
    for a in ("base", "tuned", "yu"):
        control_hits = [held(old[f"{a}_{s}", 200]) for s in SEEDS]
        trial = [held(scores[f"ipc_{s}", 200]) for s in SEEDS]
        delta = [y - x for xs, ys in zip(control_hits, trial) for x, y in zip(xs, ys)]
        intervals.append(
            {
                "baseline": a,
                "won": delta.count(1),
                "lost": delta.count(-1),
                **paired_interval(control_hits, trial, labels),
            }
        )
    save(EXPORT / "sensitivity.csv", sensitivity(curves))
    save(EXPORT / "curves.csv", curves)
    save(EXPORT / "quality.csv", summary)
    save(EXPORT / "prefix_paired.csv", intervals)
    arms = {k: v for k, v in chart.ARMS.items() if k != "new"}
    arms["ipc"] = ("Yu 共享", "#008364")
    chart.draw(train, summary, curves, arms, EXPORT / "quality.svg", "四组题序相同。")
    print(summary[-3:], intervals)


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    elif len(sys.argv) == 2:
        assert sys.argv[1] in ("greedy", "nll")
        score(sys.argv[1], "experiments.p1_prefix", EXPORT)
    else:
        worker(sys.argv[1], int(sys.argv[2]), policies, EXPORT)
