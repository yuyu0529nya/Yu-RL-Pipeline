"""Optional post-training greedy evaluation on 48 disjoint prompts."""

import hashlib
import json

import ray

from experiments.long_data import exact


def evaluate(rollouts, root, paths, filename="heldout.json"):
    rows = json.loads((root / "rows.json").read_text())["valid"]
    assert len(rows) == 48
    report = {}
    for version, (name, path) in enumerate(paths, 9):
        assert (
            ray.get([e.publish.remote(version, str(path.resolve())) for e in rollouts])
            == [version] * 6
        )
        groups = ray.get(
            [
                e.greedy.remote(version, rows[8 * i : 8 * i + 8])
                for i, e in enumerate(rollouts)
            ]
        )
        replies = [x for g in groups for x in g]
        assert len(replies) == 48
        report[name] = [
            [
                i,
                row["task"],
                exact(text, row["gold"]),
                length,
                hashlib.sha256(text.encode()).hexdigest(),
            ]
            for i, (row, (text, length)) in enumerate(zip(rows, replies))
        ]
    (root / filename).write_text(json.dumps(report, indent=2))
