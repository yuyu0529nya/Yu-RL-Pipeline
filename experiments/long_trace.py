"""Extract server-side time anchors immediately after a completed run."""

import json
import re
import sys
from pathlib import Path

for arm in sys.argv[1:]:
    folder = Path("results/long") / arm
    if (folder / "steps.txt").exists():
        # veRL reward callback closes the score file just before the remaining
        # actor work. Reconstruct the end from the final step timer.
        last = (folder / "steps.txt").read_text().splitlines()[-1]
        tail = float(re.search("timing_s/step:([0-9.]+)", last)[1]) - float(
            re.search("timing_s/gen:([0-9.]+)", last)[1]
        )
        marker = folder / "scores.jsonl"
    else:
        marker = folder / "steps.jsonl"
        assert len(marker.read_text().splitlines()) == 8
        tail = 0.0
    trace = {"marker": marker.name, "mtime": marker.stat().st_mtime, "tail": tail}
    if (folder / "weights.txt").exists():
        log = (folder / "console.log").read_text()
        trace["old"] = [
            float(x) for x in re.findall(r"'perf/log_probs_time': ([\d.eE+-]+)", log)
        ]
        assert len(trace["old"]) == 8
    (folder / "trace.json").write_text(json.dumps(trace, indent=2) + "\n")
