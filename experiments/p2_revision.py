"""Audit and retry the single failed 2048 run without rewriting the frozen P2 plan."""

import difflib
import fcntl
import hashlib
import json
import os
import sys
from pathlib import Path

from experiments.p2_matrix import LOG, ROOT, job

OUT = ROOT / "report"
ARCHIVE = LOG / "failed_certificate_2048"
TRIAL = ["safe", 2048, "safe_2048"]
VALIDATION = ["safe", 1024, "safe_fix_1024"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_revision(original, record):
    assert record["retry"] == TRIAL
    assert record["before"] == original and record["after"] == sha(
        Path("experiments/p2_gate.py")
    )
    code = Path("experiments/p2_gate.py").read_text()
    for change in reversed(record["edits"]):
        start = change["offset"]
        added = change["added"]
        assert code[start : start + len(added)] == added
        code = code[:start] + change["removed"] + code[start + len(added) :]
    assert hashlib.sha256(code.encode()).hexdigest() == original
    assert record["steps_completed"] == 20
    assert record["exit_code"] != 0


def audit():
    from experiments.p2_sched import PLAN

    cfg = json.loads((OUT / "scheduler.json").read_text())
    assert [list(p) for p in PLAN] == cfg["jobs"] and cfg["jobs"][-1] == TRIAL
    for file, checksum in cfg["code"].items():
        if file != "p2_gate.py":
            assert sha(Path("experiments") / file) == checksum
    for _, _, name in PLAN[:-1]:
        assert (LOG / (name + ".exit")).read_text().strip() == "0"
    assert "assert certificate(decode(seq)" in (ARCHIVE / "safe_2048.log").read_text()
    old = (ARCHIVE / "p2_gate.py").read_text().splitlines(keepends=True)
    new = Path("experiments/p2_gate.py").read_text().splitlines(keepends=True)
    record = {
        "edits": [
            {
                "offset": len("".join(new[:j])),
                "removed": "".join(old[i:x]),
                "added": "".join(new[j:y]),
            }
            for tag, i, x, j, y in difflib.SequenceMatcher(None, old, new).get_opcodes()
            if tag != "equal"
        ],
        "retry": TRIAL,
        "reason": "U+FFFD after the first closing marker returned unknown for an already final score",
        "before": sha(ARCHIVE / "p2_gate.py"),
        "after": sha(Path("experiments/p2_gate.py")),
        "steps_completed": len(
            (ARCHIVE / "trial/steps.jsonl").read_text().splitlines()
        ),
        "exit_code": int((ARCHIVE / "safe_2048.exit").read_text()),
        "log": sha(ARCHIVE / "safe_2048.log"),
        "trace": sha(ARCHIVE / "trial/steps.jsonl"),
        "monitor": sha(ARCHIVE / "trial/gpu.csv"),
    }
    check_revision(cfg["code"]["p2_gate.py"], record)
    path = OUT / "scheduler_revision.json"
    if path.exists():
        assert record == json.loads(path.read_text())
    else:
        path.write_text(json.dumps(record, indent=2) + "\n")


def replay():
    """Test the revised decision at every simulated rank stop, before relaunch."""
    from tokenizers import Tokenizer

    from experiments.p2_gate import Group, can_retire, certificate

    tok = Tokenizer.from_file(os.environ["MODEL"] + "/tokenizer.json")
    bank = json.loads(Path("results/long/rows.json").read_text())["train"]
    for cap in [1024, 2048]:
        count = 0
        for line in (ROOT / f"yu_{cap}/steps.jsonl").read_text().splitlines():
            entries = json.loads(line)["samples"]
            for i in range(0, 24, 4):
                batch = entries[i : i + 4]
                groups = [Group(bank[x[0]]["gold"]) for x in batch]
                for t in range(1, cap + 1):
                    for g, (_, _, seqs, _) in zip(groups, batch, strict=True):
                        for k, seq in enumerate(seqs):
                            if t <= len(seq):
                                g.update(k, seq[:t], t == len(seq), tok.decode)
                    if can_retire(groups, tok.decode):
                        break
                for g, (_, scores, seqs, _) in zip(groups, batch, strict=True):
                    assert g.proof == scores
                    for k, seq in enumerate(seqs):
                        assert (
                            certificate(tok.decode(seq[:t]), g.gold, len(seq) <= t)
                            == scores[k]
                        )
                        if len(seq) > t:
                            assert len(set(scores)) == 1
                        count += 1
        assert count == 2304
        print("Checked rank stops", cap, count, flush=True)


if __name__ == "__main__":
    with (LOG / "matrix.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        replay()
        audit()
        if "validate" in sys.argv:
            assert (LOG / "safe_2048.exit").read_text().strip() == "0"
            validation = {
                "job": VALIDATION,
                "reference": "yu_1024",
                "purpose": "Check the revised gate on the primary cap after the 2048 retry",
                "gate": sha(Path("experiments/p2_gate.py")),
            }
            manifest = OUT / "validation.json"
            if manifest.exists():
                assert json.loads(manifest.read_text()) == validation
            else:
                manifest.write_text(json.dumps(validation, indent=2) + "\n")
            job(VALIDATION[0], VALIDATION[1], 24, VALIDATION[2])
        elif "retry" in sys.argv:
            job("safe", 2048, 24, "safe_2048")
