"""Per-step paired deltas and an example of measured per-worker intervals."""

import csv
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

root = Path("results/dispatch")
with (root / "trials.csv").open() as f:
    data = {(int(r["step"]), r["mode"]): r for r in csv.DictReader(f)}
trial = next(
    t
    for t in map(json.loads, (root / "paired/trials.jsonl").read_text().splitlines())
    if t["step"] == 12
)
steps = range(9, 25)
parts = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 780" role="img" aria-label="调度耗时配对和六卡时间线">',
    '<rect width="100%" height="100%" rx="12" fill="#f6f9fc"/>',
    '<g font-family="system-ui, PingFang SC, sans-serif" fill="#19364c">',
]


def label(x, y, text, size=14, weight=400, anchor="start"):
    parts.append(
        f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{text}</text>'
    )


def rect(x, y, w, h, color):
    parts.append(
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="1" fill="{color}"/>'
    )


violet, green, blue, orange, grid = (
    "#884ba5",
    "#00856e",
    "#2477a9",
    "#d97d21",
    "#d5e1ea",
)
label(32, 42, "同一步重新实跑   /   相对同步调度节省的时间", 23, 700)
label(
    32,
    71,
    "每一步从相同 LoRA、优化器和题组开始，三种调度各生成 96 条回答并更新权重。负值表示变慢。",
    15,
)
for x, c, t in [(680, violet, "本卡异步"), (832, green, "跨卡异步")]:
    rect(x, 29, 17, 12, c)
    label(x + 24, 41, t, 15, 600)


def delta(k, m):
    return 1000 * (float(data[k, "sync"]["seconds"]) - float(data[k, m]["seconds"]))


modes = ["async", "pool"]
vals = [delta(k, m) for k in steps for m in modes]
hi = max(1, math.ceil(max(vals) / 500))
lo = min(-1, math.floor(min(vals) / 500))


def y(v):
    return 96 + (500 * hi - v) * 162 / (500 * (hi - lo))


for j in range(lo, hi + 1):
    label(85, y(j * 500) + 5, f"{500 * j}", 13, 500, "end")
    rect(95, y(j * 500), 860, 1, grid if j else "#8096a4")
label(17, 100, "ms", 13)
for k in steps:
    x = 122 + (k - 9) * 53.6
    label(x, 280, k, 14, 500, "middle")
    for dx, m, col in zip([-16, 1], modes, [violet, green]):
        end = y(delta(k, m))
        rect(x + dx, min(y(0), end), 15, abs(y(0) - end), col)
label(954, 300, "训练步", 13, 400, "end")
label(32, 337, "第 12 步   /   各卡生成与训练时间线", 21, 700)
for x, c, t in [
    (585, blue, "生成"),
    (695, orange, "前后向"),
    (817, "#526577", "归约与发布"),
]:
    rect(x, 325, 17, 12, c)
    label(x + 24, 337, t, 15, 600)
records = trial["records"]
limit = math.ceil(max(records[m]["seconds"] for m in ["sync", "pool"]))
scale = 783 / limit
for t in range(limit + 1):
    x = 168 + scale * t
    rect(x, 365, 1, 342, grid)
    label(x, 724, f"{t}s", 13, 400, "middle")
for top, m, name in [(371, "sync", "同步"), (551, "pool", "跨卡异步")]:
    r = records[m]
    label(32, top + 54, name, 16, 600)
    label(32, top + 79, f"{r['seconds']:.3f} s", 14, 500)
    for rank, (a, b) in enumerate(r["generations"]):
        y0 = top + rank * 25
        label(152, y0 + 14, f"R{rank}", 13, 500, "end")
        rect(168 + scale * a, y0, scale * (b - a), 8, blue)
    for a, b, n, rank in r["backwards"]:
        if n:
            rect(168 + scale * a, top + rank * 25 + 10, scale * (b - a), 8, orange)
    start = r["gen"] + r["tail"]
    rect(168 + scale * start, top, scale * (r["seconds"] - start), 143, "#526577")
label(
    32,
    760,
    "R0–R5 为训练进程及同卡的生成引擎。区间来自单机单调时钟，包含调度和同步开销。",
    14,
)
parts.append("</g></svg>")
svg = "\n".join(parts)
ET.fromstring(svg)
(root / "timeline.svg").write_text(svg)
