"""Six-card memory gate. Use raw generation, reward, routing and GPU traces."""

import csv
import hashlib
import json
import re
import statistics as st
import sys
from datetime import datetime, timezone
from pathlib import Path

from experiments import r2_stats as stats
from experiments.r2_long import SEEDS

ROOT = Path("results/p1")
LOG = Path("long/p1")
EXPORT = ROOT / "report"
CONTROL = Path("results/r2/p4")
SHORT = ["ref", "shared", "alloc"]
LONG = [f"ipc{s - 271000}" for s in SEEDS]


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def audit(name):
    path = ROOT / name
    cfg = json.loads((path / "config.json").read_text())
    assert (LOG / (name + ".exit")).read_text().strip() == "0"
    assert (cfg["steps"], cfg["seed"]) == (
        (24, 271000) if name in SHORT else (200, 271000 + int(name[3:]))
    )
    assert (
        cfg["mode"] == "pool"
        and cfg["graphs"]
        and cfg["engine_rng"]
        and not any(
            cfg[k] for k in ("answer_head", "adaptive", "corrected", "replay", "order")
        )
    )
    assert cfg.get("share_mlp", False) == (name == "shared" or name in LONG)
    assert cfg.get("ipc_allocator", False) == (name == "alloc")
    base = json.loads(Path(f"results/r2/yu_{cfg['seed']}/config.json").read_text())
    for key in (
        "inputs",
        "initial",
        "gpu_fraction",
        "hf_checkpoint",
        "engine_seed",
        "native_dense",
        "mode",
        "graphs",
        "logs",
        "engine_rng",
        "seed",
        "world",
    ):
        assert cfg[key] == base[key], key
    with (path / "gpu.csv").open() as f:
        rows = [row for row in csv.reader(f, skipinitialspace=True) if len(row) == 5]

    def stamp(row):
        return (
            datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f")
            .replace(tzinfo=timezone.utc)
            .timestamp()
        )

    meta = {"started": stamp(rows[0]), "ended": stamp(rows[-1])}
    (LOG / (name + ".json")).write_text(json.dumps(meta))
    prev = stats.ROOT, stats.LOG
    try:
        stats.ROOT, stats.LOG = ROOT, LOG
        row, steps, picks = stats.metrics(name, cfg["steps"], cfg["seed"], False)
    finally:
        stats.ROOT, stats.LOG = prev
    devices = sorted({r[1] for r in rows})
    mem = {d: max(int(r[3]) for r in rows if r[1] == d) / 1024 for d in devices}
    allocation = 0
    if cfg.get("share_mlp"):
        for phase in ("start", "end"):
            views = json.loads((path / f"shared_{phase}.json").read_text())
            assert sorted(r["gpu"] for r in views) == devices
            assert all(
                r["views"] == 84 and r["shared_bytes"] == 28 * 3 * 3584 * 18944 * 2
                for r in views
            )
            allocation = views[0]["shared_bytes"]
    blocks = {
        int(x)
        for x in re.findall(
            r"# cuda blocks: (\d+)", (path / "console.log").read_text(errors="replace")
        )
    }
    assert blocks
    audit_row = dict(
        arm=name,
        steps=cfg["steps"],
        seed=cfg["seed"],
        engine_seed=cfg["engine_seed"],
        initial=cfg["initial"],
        inputs=cfg["inputs"],
        picks=hashlib.sha256(bytes(r["idx"] for r in picks)).hexdigest(),
        shared_bytes=allocation,
        blocks_min=min(blocks),
        blocks_max=max(blocks),
        **{"gpu" + d: mem[d] for d in devices},
        final=digest(path / f"v{cfg['steps']}/adapter_model.safetensors"),
        config=digest(path / "config.json"),
        trace=digest(path / "steps.jsonl"),
        vram=digest(path / "gpu.csv"),
    )
    return row, steps, audit_row


def check_probes():
    probes = json.loads((ROOT / "shared/probes.json").read_text())
    assert [p["step"] for p in probes] == list(range(1, 25))
    active = [p for p in probes if p["cos"] is not None]
    stats.save(EXPORT / "gradient.csv", probes)
    cosine = st.mean(p["cos"] for p in active)
    rel = st.mean(p["rel"] for p in active)
    print(
        "probe",
        len(active),
        cosine,
        rel,
        min(p["cos"] for p in active),
        max(p["rel"] for p in active),
    )
    assert len(active) >= 20 and cosine >= 0.9999 and rel <= 0.01


def main(stage):
    EXPORT.mkdir(exist_ok=True)
    names = {"ref": ["ref"], "probe": SHORT[:2], "short": SHORT, "long": SHORT + LONG}[
        stage
    ]
    training, steps, evidence = [], [], []
    for name in names:
        row, ss, info = audit(name)
        training.append(row)
        steps.extend(ss)
        evidence.append(info)
        print(
            name,
            *(
                round(row[k], 4)
                for k in (
                    "peak_GiB",
                    "tokens_s",
                    "gpu_pct",
                    "s_step",
                    "mixed_pct",
                    "mixed_s",
                    "job_s",
                )
            ),
            info["blocks_min"],
        )
    stats.save(EXPORT / "training.csv", training)
    stats.save(EXPORT / "steps.csv", steps)
    stats.save(EXPORT / "evidence.csv", evidence)
    assert len({e["picks"] for e in evidence if e["steps"] == 24}) == 1
    if stage == "ref":
        return
    check_probes()
    compare = []

    def pair(new, old):
        speed = new["tokens_s"] / float(old["tokens_s"])
        memory = new["peak_GiB"] / float(old["peak_GiB"])
        compare.append(
            {
                "arm": new["arm"],
                "control": old["arm"],
                "speed": speed,
                "peak_ratio": memory,
                "delta_gib": new["peak_GiB"] - float(old["peak_GiB"]),
            }
        )
        print(new["arm"], old["arm"], speed, memory)

    pair(training[1], training[0])
    if "alloc" in names:
        pair(training[1], training[2])
    if stage == "long":
        baseline = {r["arm"]: r for r in read_csv(CONTROL / "training.csv")}
        for row, s in zip(training[3:], SEEDS, strict=True):
            for a in ("yu", "base", "tuned"):
                pair(row, baseline[f"{a}_{s}"])
    stats.save(EXPORT / "paired.csv", compare)
    assert max(t["peak_GiB"] for t in training if t["arm"] in LONG + ["shared"]) <= 34
    assert min(t["speed"] for t in compare) >= 0.95


if __name__ == "__main__":
    main(sys.argv[1])
