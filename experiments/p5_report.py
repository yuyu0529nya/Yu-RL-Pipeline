"""Export only hashes and timings, then audit the six-step cold restart offline."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import mean

from experiments.p5_checkpoint import ADAPTER, read, require, sha, verify
from experiments.p5_monitor import devices, summarize
from experiments.p211_data import orders
from experiments.p211_route import rate

OUT = Path("results/p5/report")
ATTEMPTS = {
    "control": ("control", 1, 0, 6, 0),
    "fault": ("restart", 1, 0, 3, 86),
    "resume": ("restart", 2, 3, 6, 0),
}
EQUAL = (
    "lr",
    "grad",
    "weights",
    "state",
    "clipped_gradient",
    "adapter",
    "streams",
    "effective",
)
SOURCES = ("config.json", "attempts.json", "steps.jsonl")


def encode(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, indent=2) + "\n"


def check_saved_state(folder, record):
    """Independently reconstruct the live learner fingerprint from CPU files."""
    import torch
    from safetensors.torch import load_file

    weights = load_file(folder / ADAPTER)
    state = torch.load(folder / "optimizer.pt", map_location="cpu", weights_only=True)
    (group,) = state["adam"]["param_groups"]
    names = state["names"]
    require(
        state["version"] == record["step"] and group["lr"] == record["lr"],
        "saved clock mismatch",
    )
    require(
        len(names) == len(weights) and set(names) == weights.keys(),
        "saved parameter layout",
    )
    combined = hashlib.sha256()
    params = hashlib.sha256()
    for name, key in zip(names, group["params"], strict=True):
        data = weights[name].float().numpy().tobytes()
        params.update(data)
        combined.update(data)
        adam = state["adam"]["state"][key]
        require(adam["step"].item() == record["step"], "invalid AdamW step")
        for part in ("step", "exp_avg", "exp_avg_sq"):
            combined.update(adam[part].numpy().tobytes())
    require(
        params.hexdigest() == record["weights"]
        and combined.hexdigest() == record["state"],
        "saved tensors differ from live state",
    )


def collect(root):
    cfg = read(root / "control/config.json")
    require(cfg == read(root / "restart/config.json"), "different configurations")
    attempts = {}
    rows = []
    for name, (arm, number, start, end, _) in ATTEMPTS.items():
        run = root / arm
        folder = run / f"attempt-{number:03d}"
        events = {}
        for p in sorted(folder.glob("*-*.json")):
            event = read(p)
            if "event" in event:
                events[p.stem] = event
        attempts[name] = {
            "start": float((root / f"{name}.start").read_text()),
            "end": float((root / f"{name}.end").read_text()),
            "exit": int((root / f"{name}.exit").read_text()),
            "devices": devices(root / f"{name}.gpu.csv"),
            "events": events,
        }
        for step in range(start + 1, end + 1):
            path = run / f"step-{step:06d}"
            row = verify(path, cfg, step)
            check_saved_state(path, row)
            require(row["attempt"] == number, "unexpected owner of committed step")
            rows.append(
                dict(
                    row,
                    job=name,
                    checkpoint_bytes=sum(p.stat().st_size for p in path.iterdir()),
                )
            )
        if name == "fault":
            (pending,) = run.glob(".pending-*")
            require(
                not (pending / "manifest.json").exists(),
                "pending step has a commit manifest",
            )
            row = read(pending / "record.json")
            check_saved_state(pending, row)
            require(
                row["adapter"] == sha(pending / ADAPTER), "pending adapter mismatch"
            )
            require(
                pending.name == events["interrupted-000004"]["pending"],
                "wrong abandoned step",
            )
            rows.append(dict(row, job="pending"))
        else:
            require(len(list(run.glob("step-*"))) == 6, "unexpected step count")
    return {
        "config.json": encode(cfg),
        "attempts.json": encode(attempts),
        "steps.jsonl": "".join(
            json.dumps(r, allow_nan=False, sort_keys=True) + "\n" for r in rows
        ),
    }


def validate(row, order):
    step = row["step"]
    require(
        len(row["answers"]) == 96 and len(row["streams"]) == 6,
        "incomplete answers or RNGs",
    )
    require(math.isclose(row["lr"], rate(step - 1, 6), abs_tol=1e-15), "wrong schedule")
    require(0 <= row["grad"] < math.inf and row["seconds"] > 0, "invalid step")
    require(
        math.isclose(
            sum(row[k] for k in ("gen", "tail", "reduce", "publish")), row["seconds"]
        ),
        "unaccounted step time",
    )
    hashes = [
        row[k] for k in ("weights", "state", "clipped_gradient", "adapter")
    ] + row["streams"]
    for j, (idx, reward, count, token_sha) in enumerate(row["answers"]):
        require(idx == order[(step - 1) * 24 + j // 4], "wrong question order")
        require(0 <= reward <= 1 and 0 < count <= 1280, "invalid reward or length")
        hashes.append(token_sha)
    require(all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes), "invalid digest")
    effective = sum(
        len({a[1] for a in row["answers"][i : i + 4]}) > 1 for i in range(0, 96, 4)
    )
    require(effective == row["effective"], "wrong effective group count")


def compare(a, b):
    pairs = list(zip(a, b, strict=True))
    matches = {key: sum(x[key] == y[key] for x, y in pairs) for key in EQUAL}
    answers = sum(
        u == v
        for x, y in pairs
        for u, v in zip(x["answers"], y["answers"], strict=True)
    )
    require(
        all(n == len(pairs) for n in matches.values()) and answers == 96 * len(pairs),
        f"trajectory mismatch in {len(pairs)} steps: {matches}, {answers} matching answers",
    )
    return {"steps": len(pairs), "matching_answers": answers, "matching_steps": matches}


def stats(rows, jobs):
    durations = [job["end"] - job["start"] for job in jobs]
    seconds = math.fsum(durations)
    counters = [r for job in jobs for r in job["devices"].values()]
    checkpoint = [
        e["checkpoint_s"]
        for job in jobs
        for e in job["events"].values()
        if e["event"] == "committed"
    ]
    perf = summarize(rows)
    return {
        **perf,
        "checkpoint_mean_s": mean(checkpoint),
        "checkpoint_total_s": math.fsum(checkpoint),
        "checkpoint_max_s": max(checkpoint),
        "checkpoint_mean_bytes": mean(row["checkpoint_bytes"] for row in rows),
        "job_s": seconds,
        "job_gpu_h": seconds / 600,
        "useful_job_tok_s": perf["tokens"] / seconds,
        "busy_pct": sum(r["busy_sum"] for r in counters)
        / sum(r["samples"] for r in counters),
        "peak_gib": max(r["peak_mib"] for r in counters) / 1024,
    }


def audit(cfg, jobs, rows):
    require(
        cfg["seed"] == 271000
        and cfg["steps"] == 6
        and cfg["world"] == 6
        and cfg["gpus"] == "0,1,2,3,6,7"
        and cfg["projection"] == "stable"
        and cfg["batch"] == [24, 4]
        and cfg["cap"] == 1280,
        "wrong experiment",
    )
    for file, expected in cfg["files"].items():
        if file.startswith("experiments/"):
            require(sha(Path(file)) == expected, f"training code changed: {file}")
    require(set(jobs) == set(ATTEMPTS), "wrong attempts")
    require(
        len(rows) == 13 and sum(r["job"] == "pending" for r in rows) == 1,
        "wrong trace size",
    )
    order = orders()[cfg["seed"]]
    for row in rows:
        validate(row, order)
    committed = {"control": [], "restart": []}
    for name, (arm, attempt, start, end, code) in ATTEMPTS.items():
        job = jobs[name]
        events = job["events"]
        require(job["exit"] == code and job["start"] < job["end"], "unexpected exit")
        require(
            set(job["devices"]) == set(cfg["gpus"].split(",")), "unexpected devices"
        )
        for gpu in job["devices"].values():
            require(
                gpu["samples"] > 0
                and 0 <= gpu["busy_sum"] <= 100 * gpu["samples"]
                and 0 < gpu["peak_mib"] < 48 * 1024,
                "invalid telemetry",
            )
        block = [r for r in rows if r["job"] == name]
        require(
            [r["step"] for r in block] == list(range(start + 1, end + 1)),
            "noncontiguous steps",
        )
        sequence = [
            f"start-{start:06d}",
            "restored-000003" if start else "ready-000000",
        ]
        for row in block:
            key = f"committed-{row['step']:06d}"
            sequence.append(key)
            event = events[key]
            require(
                row["attempt"] == attempt
                and event["seconds"] == row["seconds"]
                and event["tokens"] == sum(a[2] for a in row["answers"])
                and event["checkpoint_s"] > 0,
                "inconsistent commit event",
            )
        sequence.append("interrupted-000004" if code else "complete-000006")
        require(set(sequence) == set(events), "missing or duplicate events")
        previous = job["start"]
        for key in sequence:
            event = events[key]
            require(
                key == f"{event['event']}-{event['step']:06d}"
                and event["attempt"] == attempt
                and previous < event["time"] <= job["end"],
                "incorrect event sequence",
            )
            previous = event["time"]
        committed[arm].extend(block)
    ctrl, rec = committed["control"], committed["restart"]
    interrupted = jobs["fault"]["events"]["interrupted-000004"]
    loaded = jobs["resume"]["events"]["restored-000003"]
    fourth = jobs["resume"]["events"]["committed-000004"]
    (pending,) = [r for r in rows if r["job"] == "pending"]
    require(
        interrupted["last_committed"] == loaded["step"] == 3
        and pending["step"] == 4
        and pending["attempt"] == 1
        and loaded["restore_s"] > 0,
        "wrong restart boundary",
    )
    require(
        jobs["control"]["end"] <= jobs["fault"]["start"]
        and jobs["fault"]["end"] <= jobs["resume"]["start"],
        "overlapping jobs",
    )
    require(
        all(loaded[k] == rec[2][k] for k in ("weights", "state", "streams")),
        "restored state differs from last committed step",
    )
    return {
        "full": compare(ctrl, rec),
        "after_restart": compare(ctrl[3:], rec[3:]),
        "recomputed_uncommitted": compare([pending], [rec[3]]),
        "control": stats(ctrl, [jobs["control"]]),
        "restart": stats(rec, [jobs["fault"], jobs["resume"]]),
        "restore_s": loaded["restore_s"],
        "fault_to_ready_s": loaded["time"] - interrupted["time"],
        "fault_to_commit_s": fourth["time"] - interrupted["time"],
        "discarded_loop_s": pending["seconds"],
        "fault_to_finish_s": jobs["resume"]["end"] - interrupted["time"],
    }


def report(out, root=None):
    if root:
        files = collect(root)
    else:
        files = {k: (out / k).read_text() for k in SOURCES}
    summary = audit(
        json.loads(files["config.json"]),
        json.loads(files["attempts.json"]),
        [json.loads(line) for line in files["steps.jsonl"].splitlines()],
    )
    files["summary.json"] = encode(summary)
    if root:
        out.mkdir(exist_ok=False, parents=True)
        for name, body in files.items():
            (out / name).write_text(body)
    else:
        require(
            (out / "summary.json").read_text() == files["summary.json"],
            "summary changed",
        )
    checks = "".join(f"{sha(out / name)}  {name}\n" for name in sorted(files))
    if root:
        (out / "checks.sha256").write_text(checks)
    else:
        require(
            (out / "checks.sha256").read_text() == checks, "report checksum mismatch"
        )
    print(
        f"P5 matched {summary['full']['matching_answers']} answers, "
        f"{summary['after_restart']['matching_answers']} after restart. "
        f"Fault to next commit {summary['fault_to_commit_s']:.2f}s."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--export", metavar="PAIRED_RUN", type=Path)
    action.add_argument("--verify", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    opts = parser.parse_args()
    report(opts.out, opts.export)
