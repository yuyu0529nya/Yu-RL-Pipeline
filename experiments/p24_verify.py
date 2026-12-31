"""Portable integrity, exactness, timing and trace checks. Python standard library only."""

import csv
import json
import statistics as st
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from experiments.p23_plan import sha
from experiments.p23_verify import group, near, online
from experiments.p24_plan import OUT
from experiments.p24_select import MODES
from experiments.p24light import supplemental


def read(key):
    with (OUT / f"{key}.csv").open() as f:
        return list(csv.DictReader(f))


def verify_micro():
    codec = json.loads((OUT / "codec.json").read_text())
    assert codec["collisions"] == 65536
    assert [c["lane"] for c in codec["patterns"]] == list(range(8))
    assert all(
        c["tested"] == 65536 and c["errors"] == 0 and c["escapes"] >= 61440
        for c in codec["patterns"]
    )
    probes = json.loads((OUT / "reduction.json").read_text())
    for n, k in [(37888, 3584), (3584, 18944)]:
        item = probes[f"{n}x{k}"]
        assert item["ops"][0]["block"] == [32, 4, 1]
        tree = item["tree"]
        assert all(tree[str(i)]["count"] == k // i for i in (1, 2, 4, 8, 16))
        assert tree["32"]["first"] == [0, 32] and tree["64"]["first"] == [0, 32, 64]
    points = defaultdict(list)
    for row in read("operator"):
        points[row["kind"], row["m"], row["variant"]].append(float(row["us"]))
    cases = read("operator_median")
    assert len(points) == len(cases) == 33
    checks = 0
    for r in cases:
        v = r["variant"]
        times = points[r["kind"], r["m"], v]
        assert len(times) == 20 and min(times) > 0
        near(st.median(times), r["median_us"])
        assert int(r["diff"]) == 0
        if v != "native":
            assert int(r["checked"]) == 16 * 5 * int(r["n"])
            checks += int(r["checked"])
    assert checks == 13271040
    print(len(points) * 20, "timing samples,", checks, "BF16 outputs")


def verify_probes():
    dec = defaultdict(list)
    for t in read("decode"):
        dec[t["probe"], t["tag"], t["step"]].append(t)
    profiles = read("profiles")
    assert len(dec) == len(profiles) == 24
    sizes = {"base": (0, 0), "gate_5": (16, 0), "both_3": (2, 28), "wide_3": (27, 12)}
    for step, items in group(profiles, "step").items():
        assert len(items) == 12 and len({r["digest"] for r in items}) == 1
        for row in items:
            assert row["tag"] in MODES[row["probe"]]
            assert row["diffs"] == "0" and row["requests"] == "16" and row["n"] == "201"
            assert int(row["tokens"]) == {"13": 4582, "16": 8839}[step]
            g, d = sizes[row["variant"]]
            near(row["layers_cached"], g + d)
            near(row["bytes"], (2 * g + d) * 3584 * 18944 * 3 // 2)
            chunk = dec[row["probe"], row["tag"], step]
            assert [int(t["cursor"]) for t in chunk] == list(range(1830, 2031))
            assert all(t["n"] == "1" for t in chunk)
            for metric in ["elapsed", "decoder", "head", "sampler"]:
                near(st.mean(float(t[metric]) for t in chunk), row[metric + "_ms"])
    calls = defaultdict(Counter)
    for row in read("kernels"):
        assert row["step"] == "13"
        near(float(row["launches"]) / 9, row["calls_per_token"])
        near(float(row["total_us"]) / 9000, row["ms_per_token"])
        calls[row["probe"], row["tag"]][row["operator"]] += int(row["launches"])
    assert len(calls) == 12
    for (_, tag), c in calls.items():
        g, d = sizes[tag.split("-")[0]]
        assert c["cuBLAS"] == 9 * (113 - g - d)
        assert c["packed_gate"] == 9 * g and c["packed_down"] == 9 * d
    print(
        len(profiles),
        "real probes,",
        sum(len(t) for t in dec.values()),
        "one-request engine steps",
    )


def verify_runs(cfg, selection):
    online(cfg, selection, read=read)
    stats = {r["name"]: r for r in read("training")}
    variants = selection["variants"]
    expected = {"base", "share", "wide", "wide_b", "base_b"}
    if (OUT / "supplement.json").exists():
        expected.add("light")
    assert set(stats) == set(variants) == expected
    for n, items in group(read("workers"), "name").items():
        for w in items:
            assert w["gemv"] == stats[n]["gemv"] == variants[n]
            units, layers = {
                "base": (0, 0),
                "share": (0, 0),
                "wide_3": (66, 39),
                "gate_5": (32, 16),
            }[variants[n]]
            near(w["extra_bytes"], 0 if variants[n] == "base" else 3824156672)
            near(w["bytes"], units * 3584 * 18944 * 3 // 2)
            near(w["layers_cached"], layers)
            assert (int(w["escapes"]) > 0) == (layers > 0)
        s = stats[n]
        near(
            (
                datetime.fromisoformat(s["monitor_last"])
                - datetime.fromisoformat(s["monitor_first"])
            ).total_seconds(),
            s["monitor_s"],
        )
        assert float(s["monitor_s"]) > float(s["seconds"])
        near(float(s["tokens"]) / float(s["monitor_s"]), s["job_tokens_s"])
        near(float(s["tokens"]) / float(s["gen"]) / 24, s["gen_tokens_s"])
    steps = group(read("steps"), "arm")
    answers = read("answers")
    for name, series in steps.items():
        assert stats[name]["kv_blocks"] == "3705"
        side = "before" if name == "base" else "after"
        key = "reference" if name == "base" else "trial"
        pair = next((t["reference"], t["trial"]) for t in answers if t[key] == name)
        requests = group(
            [t for t in answers if (t["reference"], t["trial"]) == pair], "step"
        )
        for t in series:
            lengths = sorted(
                int(r[side + "_len"])
                for r in requests[t["step"]]
                if int(r["slot"]) // 4 == int(t["slow_rank"])
            )
            assert len(lengths) == 16
            near(lengths[-1], t["slow_longest"])
            near(lengths[-2], t["slow_next"])
            near(lengths[-1] - lengths[-2], t["length_gap"])
        near(sum(int(s["length_gap"]) for s in series), stats[name]["length_gap"])
    for r in read("paired"):
        a, b = stats[r["reference"]], stats[r["trial"]]
        near(float(b["gen_tokens_s"]) / float(a["gen_tokens_s"]), r["gen_ratio"])
        near(float(b["job_tokens_s"]) / float(a["job_tokens_s"]), r["job_ratio"])
        assert r["identical"] == "1"


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    files = {
        p.name: sha(p) for p in OUT.iterdir() if p.suffix in (".csv", ".svg", ".json")
    }
    assert files == {
        line.split()[1]: line.split()[0]
        for line in (OUT / "checks.sha256").read_text().splitlines()
    }
    cfg, selection = [
        json.loads((OUT / f"{p}.json").read_text()) for p in ("protocol", "selection")
    ]
    supplemental(selection)
    assert Counter(cfg["order"]) == Counter(list(range(192)) * 3)
    for name, digest in {**cfg["scripts"], **selection["code"]}.items():
        assert sha(Path("experiments") / name) == digest, name
    verify_micro()
    verify_probes()
    verify_runs(cfg, selection)


if __name__ == "__main__":
    main()
