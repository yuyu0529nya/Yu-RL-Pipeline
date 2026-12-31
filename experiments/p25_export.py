"""Publish per-shape timing, realistic decoding and response-sharding checks."""

import json
import statistics as st

from experiments.p23_plan import sha
from experiments.p25_plan import OUT, ROOT, load
from experiments.p25_select import MODES, TAGS
from experiments.r2_stats import save


def micro():
    times = []
    results = []
    launches = {}
    for src in sorted((ROOT / "search").glob("*.json")):
        sample = load(src)
        launches[src.stem] = sample["native"]
        for r in sample["samples"]:
            row = {k: v for k, v in r.items() if k not in ("us", "median_us")}
            assert len(r["us"]) == 16 and st.median(r["us"]) == r["median_us"]
            selected = r["kind"] == "gate" and str(MODES[r["m"]]) == r["mode"]
            results.append({**row, "us": r["median_us"], "selected": int(selected)})
            times.extend(
                {**row, "sample": i, "us": value} for i, value in enumerate(r["us"], 1)
            )
    save(OUT / "operator.csv", times)
    save(OUT / "operator_median.csv", results)
    (OUT / "native.json").write_text(json.dumps(launches, indent=2))


def probes():
    # Fixed cursor windows on both engines. Skip warmup, PyTorch profiler and drain.
    timings = []
    info = []
    for step in [13, 16]:
        captures = None
        for tag in TAGS:
            path = ROOT / "prof" / f"{tag}_{step}.json"
            raw = load(path)
            stages = raw["stages"]
            assert len(stages) == 2050
            assert "# cuda blocks: 3705," in (ROOT / "prof" / f"{tag}.log").read_text()
            if tag.startswith("tile"):
                assert load(ROOT / "prof" / f"{tag}_tile.json")["layers"] == 27
            batch = [(t["cursor"], t["n"]) for t in stages]
            captures = captures or batch
            assert batch == captures
            meta = raw["info"]
            for phase in ["multi", "one"]:
                rows = [
                    t
                    for t in stages
                    if "decoder" in t
                    and 5 <= t["cursor"] <= 2030
                    and not 1790 <= t["cursor"] <= 1829
                    and ((t["n"] > 1) if phase == "multi" else (t["n"] == 1))
                ]
                key = {
                    "tag": tag,
                    "mode": tag.split("-")[0],
                    "step": step,
                    "phase": phase,
                }
                metrics = ["decoder", "head", "elapsed", "sampler"]
                timings.extend(
                    {
                        **key,
                        "cursor": r["cursor"],
                        "n": r["n"],
                        **{k: r[k] for k in metrics},
                    }
                    for r in rows
                )
                info.append(
                    {
                        **key,
                        "gpu": meta["device"],
                        "sha": sha(path),
                        "digest": meta["digest"],
                        "tokens": meta["tokens"],
                        "n": len(rows),
                        "diffs": meta["diffs"],
                        "requests": meta["requests"],
                        **{k + "_ms": st.mean(t[k] for t in rows) for k in metrics},
                    }
                )
    save(OUT / "decode.csv", timings)
    save(OUT / "probes.csv", info)


def gradients(tags, prefix=""):
    events = []
    rows = []
    for tag in tags:
        paths = [ROOT / tag / f"{i}.json" for i in range(6)]
        ranks = [load(f) for f in paths]
        for j, r in enumerate(ranks[0]):
            key = {"tag": tag, "step": r["step"], "slot": r["slot"]}
            actual = [v[j] for v in ranks]
            assert (
                len({v["step"] for v in actual}) == 1
                and actual[5]["ordered"]["mismatch"] == 0
            )
            for v, path in zip(actual, paths, strict=True):
                events.append(
                    {
                        **key,
                        "rank": v["rank"],
                        "seconds": v["elapsed"],
                        "role": "shard" if v["rank"] < 4 else "dense",
                        "source": sha(path),
                        "traffic": v["traffic"],
                    }
                )
            rows.append(
                {
                    **key,
                    "baseline": actual[4]["elapsed"],
                    "sharded": max(v["elapsed"] for v in actual[:4]),
                    "params": r["params"],
                    "traffic": r["traffic"],
                    **{
                        kind + "_" + k: v
                        for kind in ("ordered", "sum")
                        for k, v in r[kind].items()
                    },
                }
            )
    save(OUT / f"{prefix}gradients.csv", rows)
    save(OUT / f"{prefix}rank_timings.csv", events)
    if prefix:
        return
    diagnosis = {p.stem: load(p) for p in sorted((ROOT / "diag").glob("*.json"))}
    assert len(diagnosis) == 6
    (OUT / "diagnostic.json").write_text(json.dumps(diagnosis, indent=2))


if __name__ == "__main__":
    micro()
    probes()
    gradients(["grad2", "grad3", "grad4"])
    gradients(["all_groups"], "all_")
