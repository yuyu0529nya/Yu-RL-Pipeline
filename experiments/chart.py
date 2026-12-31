"""Build the repository comparison chart with only the Python standard library."""

import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
data = json.loads((root / "summary.json").read_text())
sft = data["training"]["summary"]
rl = data["routing"]["summary"]
compact = data["compact"]["summary"]
s = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="366" viewBox="0 0 1080 366" role="img">',
    "<title>Training throughput and tool selection accuracy</title>",
    '<rect width="1080" height="366" rx="16" fill="#0c2036"/>',
    '<path stroke="#34516d" d="M530 28V338"/>',
]


def label(x, y, text, size=15, color="#eef6ff", weight=400, anchor="start"):
    s.append(
        f'<text x="{x}" y="{y}" fill="{color}" font-family="Arial,sans-serif" font-weight="{weight}" font-size="{size}" text-anchor="{anchor}">{text}</text>'
    )


def bar(x, y, length, color):
    s.append(
        f'<rect x="{x}" y="{y - 12}" width="{length:.2f}" height="14" rx="3" fill="{color}"/>'
    )


mint = "#52ddc4"
blue = "#82b8ff"
grey = "#aac3dd"
label(30, 42, "01   Training throughput", 22, weight=600)
label(30, 70, "Input tokens / second   ·   2 seeds   ·   L40S", 15, grey)
label(560, 42, "02   Next-tool accuracy", 22, weight=600)
label(560, 70, "14 choices   ·   104 decisions   ·   3 seeds", 15, grey)
for i, (key, text) in enumerate(
    [
        ("single-all", "1 GPU / all"),
        ("single-selected", "1 GPU / selected"),
        ("dual-selected", "2 GPUs / cyclic"),
        ("dual-balanced", "2 GPUs / balanced"),
    ]
):
    v = sft[key]["input_per_s"]
    y = 120 + i * 49
    label(30, y, text)
    bar(170, y, v / 11000 * 248, mint if i == 3 else blue)
    label(494, y, f"{v:,.0f}", 17, weight=600, anchor="end")
for i, (text, v) in enumerate(
    [
        ("Nearest (TF-IDF)", data["transfer"]["router"]["internal"]["nearest"]),
        ("Base", rl["base"]),
        ("SFT", rl["sft"]),
        ("Binary GRPO", rl["binary"]),
        ("Shaped", rl["shaped"]),
        ("Shaped + gate", rl["gated"]),
        ("Compact + SFT", compact["sft"]),
        ("Compact + gate", compact["gated"]),
    ]
):
    y = 101 + i * 28
    label(560, y, text)
    bar(705, y, v["acc"] * 490, mint if i in (0, 6) else blue)
    label(1040, y, f"{v['acc'] * 100:.1f}%", 17, weight=600, anchor="end")
gain = sft["dual-balanced"]["input_per_s"] / sft["dual-selected"]["input_per_s"] - 1
label(30, 333, f"Same two GPUs   {gain:+.1%} vs. cyclic assignment", 15, mint, 600)
label(560, 333, "One-step decisions on teacher histories", 15, grey)
s.append("</svg>")
(root / "comparison.svg").write_text("\n".join(s) + "\n")
