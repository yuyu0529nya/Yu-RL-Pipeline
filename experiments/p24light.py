"""Optional post-hoc memory-budget point, kept separate from the main sequence."""

import json

from experiments.p23_plan import freeze, sha
from experiments.p24_plan import OUT, ROOT


def supplemental(selection):
    extra = OUT / "supplement.json"
    if not extra.exists():
        return
    spec = json.loads(extra.read_text())
    assert spec["variant"] == "gate_5" and spec["selection"] == sha(
        OUT / "selection.json"
    )
    selection["jobs"].append(["light", "fast"])
    selection["variants"]["light"] = spec["variant"]
    selection["pairs"].extend(spec["pairs"])


if __name__ == "__main__":
    for step in [13, 16]:
        digest = None
        for tag in ["base-a", "gate_5-a", "gate_5-b"]:
            raw = json.loads((ROOT / "prof" / f"{tag}_{step}.json").read_text())
            digest = digest or raw["info"]["digest"]
            assert raw["info"]["digest"] == digest and raw["info"]["diffs"] == 0
    freeze(
        ROOT / "light_plan.json",
        {
            "variant": "gate_5",
            "selection": sha(OUT / "selection.json"),
            "pairs": [["base_b", "light"], ["share", "light"]],
            "question": "Can a smaller cache improve throughput without exceeding the P2-3 peak VRAM?",
            "scope": "Exploratory, 16 gate/up projections, one follow-up against the immediately preceding base_b.",
        },
    )
