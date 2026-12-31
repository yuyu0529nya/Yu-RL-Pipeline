"""Recompute P2-5 from the portable evidence, using only standard Python."""

import csv
import statistics as st
from collections import defaultdict
from datetime import datetime

from experiments.p23_plan import sha
from experiments.p23_verify import group, near, online
from experiments.p25_plan import OUT, check_codes, load
from experiments.p25_route import targets
from experiments.p25_select import JOBS, MODES, PAIRS, TAGS


def read(name):
    with (OUT / f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def index(rows, *keys):
    data = defaultdict(list)
    for row in rows:
        data[tuple(row[k] for k in keys)].append(row)
    return data


def check_micro():
    raw = index(read("operator"), "kind", "m", "mode")
    med = read("operator_median")
    assert len(raw) == len(med) == 72
    assert len(index(med, "kind", "m", "mode")) == 72
    assert set(load(OUT / "native.json")) == {
        f"{kind}_{m}" for kind in ("gate", "down") for m in MODES
    }
    for r in med:
        kind, m, mode = r["kind"], int(r["m"]), r["mode"]
        assert kind in ("gate", "down") and m in MODES
        assert mode in ("control", "1", "2", "3", "4", "5")
        samples = raw[kind, str(m), mode]
        assert [int(x["sample"]) for x in samples] == list(range(1, 17))
        assert all(
            float(x["us"]) > 0
            and all(x[k] == r[k] for k in x if k not in ("us", "sample"))
            for x in samples
        )
        near(st.median(float(x["us"]) for x in samples), r["us"])
        if mode != "control":
            assert int(r["checked"]) == int(r["n"]) * m * 24
        selected = kind == "gate" and mode == str(MODES[m])
        assert int(r["selected"]) == selected
        if selected:
            assert int(r["diff"]) == 0
            before = st.median(float(x["us"]) for x in raw[kind, str(m), "control"])
            if m > 1:
                assert float(r["us"]) < before
            print(f"gate m={m:2d} {before:.2f} -> {float(r['us']):.2f} us")


def check_decode(cfg):
    stats = read("probes")
    decode = read("decode")
    keys = ("step", "tag", "phase")
    timings = index(decode, *keys)
    assert len(stats) == len(timings) == len(index(stats, *keys)) == 24
    assert {r["step"] for r in stats} == {"13", "16"}
    for step, rows in group(stats, "step").items():
        assert len({r["digest"] for r in rows}) == len({r["tokens"] for r in rows}) == 1
        assert {r["tag"] for r in rows} == set(TAGS)
        shape = {}
        for r in rows:
            assert r["gpu"] == cfg["gpus"].split(",")[TAGS.index(r["tag"])]
            assert r["mode"] == r["tag"].split("-")[0]
            assert r["diffs"] == "0" and r["requests"] == "16"
            phase = r["phase"]
            assert phase in ("multi", "one")
            points = timings[step, r["tag"], phase]
            assert len(points) == int(r["n"])
            trace = [(int(t["cursor"]), int(t["n"])) for t in points]
            assert shape.setdefault(phase, trace) == trace
            assert all((n > 1) == (phase == "multi") and 1 <= n <= 16 for _, n in trace)
            assert all(t["mode"] == r["mode"] for t in points)
            for metric in ("elapsed", "decoder", "head", "sampler"):
                near(st.mean(float(t[metric]) for t in points), r[metric + "_ms"])
        cursors = sorted(c for trace in shape.values() for c, n in trace)
        assert cursors == [c for c in range(5, 2031) if not 1790 <= c <= 1829]
    for key, rows in sorted(index(decode, "phase", "mode").items()):
        print(
            *key,
            len(rows),
            *[
                round(st.mean(float(r[k]) for r in rows), 4)
                for k in ("decoder", "elapsed")
            ],
        )


def check_grad():
    assert set(load(OUT / "diagnostic.json")) == {
        "mm0",
        "mm1",
        "mm2",
        "act3",
        "act4",
        "act5",
    }
    grads = read("gradients")
    ranks = index(read("rank_timings"), "tag", "step", "slot")
    assert len(grads) == len(ranks) == 12
    for tag in ("grad2", "grad3", "grad4"):
        rows = group(grads, "tag")[tag]
        assert [(int(r["step"]), int(r["slot"])) for r in rows] == [
            (1, 22),
            (13, 6),
            (16, 11),
            (4, 0),
        ]
        for r in rows:
            samples = ranks[tag, r["step"], r["slot"]]
            assert [int(t["rank"]) for t in samples] == list(range(6))
            assert r["params"] == "2523136" and r["traffic"] == "5344002048"
            assert all(
                t["role"] == "shard" and t["traffic"] == r["traffic"]
                for t in samples[:4]
            )
            assert all(
                t["role"] == "dense" and int(t["traffic"]) == 0 for t in samples[4:]
            )
            near(r["sharded"], max(float(t["seconds"]) for t in samples[:4]))
            near(r["baseline"], samples[4]["seconds"])
            if tag == "grad4":
                assert all(
                    float(r["ordered_" + k]) == 0
                    for k in ("mismatch", "relative", "max")
                )
                near(r["ordered_cos"], 1)
        print(
            tag,
            "mismatches",
            sum(int(r["ordered_mismatch"]) for r in rows),
            "of",
            sum(int(r["params"]) for r in rows),
        )


def check_all_gradients():
    expected = {(t["step"], t["slot"]) for t in read("groups") if t["arm"] == "base"}
    grads = read("all_gradients")
    timings = index(read("all_rank_timings"), "step", "slot")
    assert len(grads) == len(expected) and set(timings) == expected
    assert {(g["step"], g["slot"]) for g in grads} == expected
    for g in grads:
        assert g["tag"] == "all_groups" and int(g["params"]) == 2523136
        samples = timings[g["step"], g["slot"]]
        assert [int(t["rank"]) for t in samples] == list(range(6))
        assert all(t["tag"] == g["tag"] for t in samples)
        near(g["baseline"], samples[4]["seconds"])
        near(g["sharded"], max(float(t["seconds"]) for t in samples[:4]))
        assert int(g["traffic"]) == 5344002048
        assert all(
            float(g["ordered_" + k]) == 0 for k in ("mismatch", "relative", "max")
        )
        near(g["ordered_cos"], 1)
    print(
        "complete group replay",
        len(grads),
        "groups",
        sum(int(g["params"]) for g in grads),
        "gradient elements",
    )


def check_routes():
    jobs = {r["name"]: r for r in read("training")}
    steps = group(read("steps"), "arm")
    workers = group(read("workers"), "name")
    routes = index(read("routes"), "arm", "step")
    groups = index(read("groups"), "arm", "step")
    for name, variant in JOBS:
        job = jobs[name]
        ss = steps[name]
        assert job["variant"] == variant
        tiled = variant in ("tile", "both")
        for w in workers[name]:
            assert int(w["cache_bytes"]) == 6721634304 and w["variant"] == variant
            assert int(w["tile_layers"]) == (27 if tiled else 0)
            assert int(w["tile_bytes"]) == (5499518976 if tiled else 0)
            assert w["captures"] == ("1x27,2x27,4x27,8x27,16x27" if tiled else "")
        first, last = [
            datetime.fromisoformat(job["monitor_" + k]) for k in ("first", "last")
        ]
        near((last - first).total_seconds(), job["monitor_s"])
        assert float(job["monitor_s"]) > float(job["seconds"])
        near(int(job["tokens"]) / float(job["monitor_s"]), job["job_tokens_s"])
        near(int(job["tokens"]) / sum(float(r["gen"]) for r in ss), job["gen_tokens_s"])
        near(st.mean(float(r["tail"]) for r in ss), job["wait_s"])
        near(sum(int(r["sharded"]) for r in ss), job["splits"])
        assert (int(job["splits"]) > 0) == (variant in ("tail", "both"))
        for r in ss:
            events = routes.pop((name, r["step"]), [])
            slot = int(r["shard_slot"])
            chunk = groups.pop((name, r["step"]), [])
            assert len(chunk) == len({t["slot"] for t in chunk}) == int(r["mixed"])
            assert sum(int(t["last"]) for t in chunk) == int(bool(chunk))
            assert sum(int(t["tokens"]) for t in chunk) == int(r["active_tokens"])
            for t in chunk:
                begin, end = float(t["begin"]), float(t["end"])
                assert (
                    float(t["emitted"])
                    <= begin
                    < end
                    <= float(r["gen"]) + float(r["tail"])
                )
                assert int(t["workers"]) == (4 if int(t["slot"]) == slot else 1)
                near(t["elapsed"], end - begin)
                near(t["exposed_s"], max(0.0, end - max(float(r["gen"]), begin)))
                assert int(t["last"]) == (end == max(float(q["end"]) for q in chunk))
                if int(t["workers"]) == 1:
                    near(t["worker_s"], end - begin)
                else:
                    near(t["worker_s"], sum(float(v["seconds"]) for v in events))
                    near(begin, min(float(v["begin"]) for v in events))
                    near(end, max(float(v["end"]) for v in events))
            if r["sharded"] == "0":
                assert (
                    not events
                    and slot == -1
                    and float(r["shard_s"]) == int(r["communication_bytes"]) == 0
                )
                continue
            assert r["sharded"] == "1" and len(events) == 4 and 0 <= slot < 24
            t = events[0]
            assert all(
                len({v[k] for v in events}) == 1
                for k in ("slot", "launch", "busy", "remaining", "emitted")
            )
            assert (
                int(t["slot"]) == slot and int(r["communication_bytes"]) == 5344002048
            )
            remaining = list(map(int, t["remaining"].split(",")))
            busy = [int(i) for i in t["busy"].split(",") if i]
            assert len(remaining) == 6 and all(0 <= n <= 4 for n in remaining)
            assert [int(v["rank"]) for v in events] == targets(
                slot // 4, remaining, busy, 1, False
            )
            assert [int(v["owner"]) for v in events] == [1, 0, 0, 0]
            for v in events:
                assert (
                    max(float(v["drained"]), float(v["emitted"]))
                    <= float(v["launch"])
                    <= float(v["begin"])
                    < float(v["end"])
                    <= float(r["gen"]) + float(r["tail"])
                )
                near(float(v["end"]) - float(v["begin"]), v["seconds"])
            near(
                max(float(v["end"]) for v in events) - float(t["launch"]), r["shard_s"]
            )
    assert not routes and not groups
    for name, rows in group(read("groups"), "arm").items():
        near(
            sum(int(t["last"]) for t in rows if t["workers"] == "4"),
            jobs[name]["split_last"],
        )
        near(sum(float(t["worker_s"]) for t in rows), jobs[name]["worker_s"])
    for r in read("paired"):
        assert r["identical"] == "1"
        a, b = jobs[r["reference"]], jobs[r["trial"]]
        for out, col in (
            ("job_ratio", "job_tokens_s"),
            ("gen_ratio", "gen_tokens_s"),
            ("wait_ratio", "wait_s"),
        ):
            near(float(b[col]) / float(a[col]), r[out])


def check_timeline(cfg):
    stats = group(read("telemetry"), "arm")
    for job in read("training"):
        series = stats.pop(job["name"])
        assert len(series) == 6 and {t["gpu"] for t in series} == set(
            cfg["gpus"].split(",")
        )
        near(job["peak_gib"], max(int(t["job_peak_mib"]) for t in series) / 1024)
        near(
            job["busy"],
            sum(int(t["busy_total"]) for t in series)
            / sum(int(t["samples"]) for t in series),
        )
        for r in series:
            near(r["mean_busy"], int(r["busy_total"]) / int(r["samples"]))
    assert not stats
    tracks = index(read("timeline"), "arm", "step")
    work = index(read("groups"), "arm", "step", "slot")
    for step in read("steps"):
        name = step["arm"]
        rows = tracks.pop((name, step["step"]))
        for events in group(rows, "rank").values():
            end = 0.0
            for event in events:
                assert end <= float(event["start"]) < float(event["end"])
                end = float(event["end"])
            assert end <= float(step["gen"]) + float(step["tail"])
        gen = [r for r in rows if r["task"] == "generate"]
        assert [int(t["rank"]) for t in gen] == list(range(6))
        assert max(float(r["end"]) for r in gen) <= float(step["gen"])
        slow = max(gen, key=lambda r: float(r["end"]))
        assert slow["rank"] == step["slow_rank"]
        near(step["slow_s"], float(slow["end"]) - float(slow["start"]))
        for slot, events in group(
            [t for t in rows if t["task"] != "generate"], "slot"
        ).items():
            (g,) = work.pop((name, step["step"], slot))
            assert len(events) == int(g["workers"]) and events[0]["rank"] == g["owner"]
            assert all(
                t["task"] == ("split" if len(events) == 4 else "dense") for t in events
            )
            near(g["begin"], min(float(t["start"]) for t in events))
            near(g["end"], max(float(t["end"]) for t in events))
    assert not work and not tracks


def main():
    manifest = {
        p.name: sha(p) for p in OUT.iterdir() if p.suffix in (".json", ".csv", ".svg")
    }
    assert manifest == {
        f: h
        for h, f in (
            line.split() for line in (OUT / "checks.sha256").read_text().splitlines()
        )
    }
    cfg = load(OUT / "protocol.json")
    sel = load(OUT / "selection.json")
    check_codes({**cfg["scripts"], **sel["code"]})
    assert cfg["gpus"] == "0,1,3,4,5,7" and (
        cfg["seed"],
        cfg["steps"],
        cfg["cap"],
        cfg["prompt"],
        cfg["responses"],
    ) == (271000, 24, 2048, 768, 4)
    assert sel["variants"] == dict(JOBS) and sel["pairs"] == [
        list(pair) for pair in PAIRS
    ]
    assert sel["modes"] == {str(k): v for k, v in MODES.items()}
    check_micro()
    check_decode(cfg)
    check_grad()
    online(cfg, sel, read=read)
    check_routes()
    check_timeline(cfg)
    check_all_gradients()
    print("P2-5 evidence OK")


if __name__ == "__main__":
    main()
