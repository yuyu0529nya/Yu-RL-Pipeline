"""Export the five matrix shapes, decoder timing windows and GEMV kernel traces."""

import json
import statistics as st
from collections import defaultdict

from experiments.p23_plan import sha
from experiments.p24_plan import OUT, ROOT
from experiments.p24_select import MODES
from experiments.r2_stats import save


def export_micro():
    rows = []
    summary = []
    for source in sorted((ROOT / "micro").glob("*.json")):
        for case in json.loads(source.read_text()):
            times = case.pop("us")
            median = case.pop("median")
            assert len(times) == 20 and st.median(times) == median
            case["layers"] = " ".join(map(str, case["layers"]))
            for i, value in enumerate(times, 1):
                rows.append({**case, "sample": i, "us": value})
            summary.append({**case, "median_us": median})
    save(OUT / "operator.csv", rows)
    save(OUT / "operator_median.csv", summary)


def export_profiles():
    events = []
    kernels = []
    profiles = []
    for folder, tags in MODES.items():
        for tag in tags:
            mode = tag.split("-")[0]
            path = ROOT / folder
            cache = (
                {}
                if mode == "base"
                else json.loads((path / f"{tag}_dense.json").read_text())
            )
            assert "# cuda blocks: 3705," in (path / f"{tag}.log").read_text()
            for step in [13, 16]:
                file = path / f"{tag}_{step}.json"
                raw = json.loads(file.read_text())
                info = raw["info"]
                stages = raw["stages"]
                assert len(stages) == 2050 and info["step"] == step
                key = {"probe": folder, "tag": tag, "variant": mode, "step": step}
                sample = stages[1829:2030]
                metrics = ["elapsed", "decoder", "head", "sampler"]
                for r in sample:
                    events.append(
                        {
                            **key,
                            "cursor": r["cursor"],
                            "n": r["n"],
                            **{k: r[k] for k in metrics},
                        }
                    )
                summary = {
                    **key,
                    "source": sha(file),
                    "device": info["device"],
                    "requests": info["requests"],
                    "tokens": info["tokens"],
                    "diffs": info["diffs"],
                    "digest": info["digest"],
                    "layers_cached": cache.get("layers", 0),
                    "bytes": cache.get("bytes", 0),
                    "escapes": cache.get("escapes", 0),
                    "n": len(sample),
                    **{k + "_ms": st.mean(r[k] for r in sample) for k in metrics},
                }
                profiles.append(summary)
                if step != 13:
                    continue
                counts = defaultdict(lambda: [0, 0.0])
                for op, (calls, us) in raw["kernels"].items():
                    if "p24::gemv32<" in op:
                        name = "packed_down" if "18944," in op else "packed_gate"
                    elif "internal::gemvx::kernel" in op:
                        name = "cuBLAS"
                    else:
                        continue
                    counts[name][0] += calls
                    counts[name][1] += us
                for name, (calls, us) in sorted(counts.items()):
                    kernels.append(
                        {
                            **key,
                            "operator": name,
                            "launches": calls,
                            "total_us": us,
                            "calls_per_token": calls / 9,
                            "ms_per_token": us / 9000,
                        }
                    )
    save(OUT / "decode.csv", events)
    save(OUT / "profiles.csv", profiles)
    save(OUT / "kernels.csv", kernels)


if __name__ == "__main__":
    export_micro()
    export_profiles()
