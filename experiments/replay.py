"""Reconstruct action/communication partial scores; original outcomes stay frozen."""

import argparse
import hashlib
import json
import tarfile
from collections import defaultdict
from pathlib import Path

from tau2_rl_pipeline.env import compute_partial_score_from_reward_info


def extract(archive, tasks):
    expected = [
        "430a7b637763ffcc795873f0ac9ad68f8e37fa6bf1375a065fde0a2c0616905f",
        "40d692b3fca780f46b56d48b447fd8db79a653f216667b8ed7c1a88380544532",
    ]
    if [
        hashlib.sha256(p.read_bytes()).hexdigest() for p in (archive, tasks)
    ] != expected:
        raise ValueError("expected the pinned public evaluation and task files")
    criteria = {
        t["id"]: t["evaluation_criteria"] for t in json.loads(tasks.read_text())
    }
    traces = []
    with tarfile.open(archive, "r|gz") as f:
        for file in f:
            if not (
                file.name.startswith("outputs/nail_down_0705/")
                and file.name.endswith("_eval.jsonl")
            ):
                continue
            for line in f.extractfile(file):
                r = json.loads(line)
                t = criteria[r["task_id"]]
                msgs = [m for m in r["messages"] if m["role"] == "assistant"]
                calls = [c for m in msgs for c in (m.get("tool_calls") or [])]
                # Strict full argument equality, not tool-name-only credit.
                actions = [
                    any(
                        c["name"] == a["name"] and c["arguments"] == a["arguments"]
                        for c in calls
                    )
                    for a in t["actions"]
                ]
                comm = [
                    any(
                        s.lower() in (m.get("content") or "").replace(",", "").lower()
                        for m in msgs
                    )
                    for s in t["communicate_info"]
                ]
                info = {
                    "action_checks": [{"action_match": x} for x in actions],
                    "communicate_checks": [{"met": x} for x in comm],
                }
                score, _ = compute_partial_score_from_reward_info(info)
                traces.append(
                    {
                        "model": Path(file.name).stem.removesuffix("_eval"),
                        "task": r["task_id"],
                        "trial": r["trial"],
                        "reward": r["reward"],
                        "partial": score,
                        "actions": actions,
                        "communication": comm,
                    }
                )
    if len(traces) != 800:
        raise ValueError("expected exactly four checkpoints x 20 tasks x 10 trials")
    return sorted(traces, key=lambda x: (x["model"], int(x["task"]), x["trial"]))


def audit(traces, k):
    from tau2_rl_pipeline.reward import _normalize_rewards

    by_task = defaultdict(dict)
    for r in traces:
        by_task[r["model"], r["task"]][r["trial"]] = r
    if len(by_task) != 80 or any(set(g) != set(range(10)) for g in by_task.values()):
        raise ValueError("incomplete trial grid")
    if 10 % k:
        raise ValueError("k must divide 10")
    report = []
    for (model, task), trials in sorted(by_task.items()):
        for start in range(0, 10, k):
            group = [trials[j] for j in range(start, start + k)]
            raw = [r["reward"] for r in group]
            shaped = [r["reward"] + 0.25 * r["partial"] for r in group]

            def adv(rewards, outcomes=None):
                return _normalize_rewards(
                    rewards,
                    valid_mask=[1.0] * k,
                    n_samples_per_prompt=k,
                    apply_std=True,
                    outcomes=outcomes,
                )

            baseline = adv(raw)
            before = adv(shaped)
            after = adv(shaped, raw)
            if len(set(raw)) == 2 and before != after:
                raise AssertionError("changed mixed group")
            report.append(
                {
                    "model": model,
                    "task": task,
                    "first": start,
                    "wins": int(sum(raw)),
                    "binary": baseline,
                    "shaped": before,
                    "gated": after,
                }
            )
    return report


def summarize(groups, k):
    result = {}
    for name, items in [
        ("all_failure", [g for g in groups if not g["wins"]]),
        ("all_success", [g for g in groups if g["wins"] == k]),
        ("mixed", [g for g in groups if 0 < g["wins"] < k]),
    ]:
        result[name] = {
            "groups": len(items),
            **{
                a: sum(any(abs(v) > 1e-6 for v in g[a]) for g in items)
                for a in ("binary", "shaped", "gated")
            },
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--source", type=Path, nargs=2, metavar=("TGZ", "TASKS"))
    args = p.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    path = args.directory / "traces.jsonl"
    if args.source:
        path.write_text("".join(json.dumps(t) + "\n" for t in extract(*args.source)))
    traces = [json.loads(l) for l in path.read_text().splitlines()]
    for k in [2, 5, 10]:
        groups = audit(traces, k)
        print(k, summarize(groups, k))
