"""Export hardware timings without exposing requests or decoded text."""

import csv
import json
import statistics as st
from collections import defaultdict

from experiments.p23_ops import MODES
from experiments.p23_plan import OUT, ROOT, sha
from experiments.r2_stats import save


def category(name):
    if name in ("_project", "_lora_expand_kernel", "_qv", "_lora_shrink_kernel"):
        return name
    if "gemvx::kernel" in name:
        return "gemv"
    if "flash::" in name:
        return "attention"
    if "SoftMax" in name:
        return "softmax"
    return "other"


def main():
    events = []
    profiles = []
    kernels = []
    for mode in MODES:
        previous = 0
        for step in (13, 16):
            source = ROOT / "prof" / f"{mode}_{step}.json"
            d = json.loads(source.read_text())
            meta = d["info"]
            stages = d["stages"]
            now = meta["fast_calls"]
            meta["fast_calls"] = now - previous
            previous = now
            assert len(stages) == 2050 and all(
                t["cursor"] == i for i, t in enumerate(stages, 1)
            )
            assert [t["cursor"] for t in stages if "prefill" in t] == [1, 2]
            window = [t for t in stages if 1830 <= t["cursor"] <= 2030]
            assert len(window) == 201 and all(
                t["n"] == 1 and "decoder" in t for t in window
            )
            for t in stages[:2] + window:
                events.append(
                    {
                        "mode": mode,
                        "step": step,
                        "cursor": t["cursor"],
                        "returned": t["n"],
                        **{
                            k: t.get(k, 0.0)
                            for k in (
                                "elapsed",
                                "decoder",
                                "prefill",
                                "head",
                                "sampler",
                            )
                        },
                    }
                )
            profiles.append(
                {
                    **meta,
                    "source": sha(source),
                    "N": len(window),
                    "prefill_ms": sum(t.get("prefill", 0) for t in stages),
                    **{
                        k + "_ms": st.mean(t[k] for t in window)
                        for k in ("elapsed", "decoder", "head", "sampler")
                    },
                }
            )
            if step == 13:
                gpu = defaultdict(lambda: [0, 0.0])
                assert d["kernels"]
                for k, (n, us) in d["kernels"].items():
                    label = category(k)
                    gpu[label][0] += n
                    gpu[label][1] += us
                for label, (count, timing) in sorted(gpu.items()):
                    kernels.append(
                        {
                            "mode": mode,
                            "step": step,
                            "from": 1801,
                            "to": 1809,
                            "operator": label,
                            "launches": count,
                            "total_us": timing,
                            "calls_per_token": count / 9,
                            "ms_per_token": timing / 9000,
                        }
                    )
    save(OUT / "decode.csv", events)
    save(OUT / "profiles.csv", profiles)
    save(OUT / "kernels.csv", kernels)
    with (OUT / "operator.csv").open() as f:
        points = defaultdict(list)
        for r in csv.DictReader(f):
            points[int(r["m"]), int(r["bn"])].append(float(r["us"]))
    save(
        OUT / "operator_median.csv",
        [
            {
                "m": m,
                "native_us": st.median(points[m, 0]),
                "qv_us": st.median(points[m, 64]),
                "ratio": st.median(points[m, 0]) / st.median(points[m, 64]),
            }
            for m in [1, 2, 4, 8, 16, 32]
        ],
    )


if __name__ == "__main__":
    main()
