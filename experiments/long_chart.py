"""Render directly from the eight-step wall times in summary.csv."""

import csv
import math
from pathlib import Path

root = Path("results/long")
names = {
    "verl": "原生 veRL",
    "yu": "veRL + Yu 更新",
    "slime4": "slime · 适配版",
    "slime_sleep": "slime · 微批 4",
    "slime2": "slime · 微批 2",
    "serial": "Yu · 同步",
    "stream": "Yu · 异步",
}
with (root / "summary.csv").open() as f:
    rows = [r for r in csv.DictReader(f) if r["steps"] == "8"]
height = 193 + len(rows) * 54
parts = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 {height}" role="img" aria-label="六卡在线训练每步耗时">',
    '<rect width="100%" height="100%" rx="12" fill="#f5f8fc"/>',
    '<g font-family="system-ui, PingFang SC, sans-serif" fill="#162e48">',
]


def label(x, y, text, size=15, weight=400, align="start"):
    parts.append(
        f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{align}">{text}</text>'
    )


label(28, 39, "7B 在线 GRPO   /   6 × L40S", 24, 700)
label(
    28,
    68,
    "每步 24 题 × 4 条回答   ·   输入 768，输出上限 256   ·   8 步平均，含首步",
    15,
)
label(28, 107, "训练路径", 14, 600)
label(203, 107, "每步耗时（秒，越短越好）", 14, 600)
label(920, 107, "回答 token/s", 14, 600, "end")
scale = 490 / (5 * math.ceil(max(float(r["seconds_per_step"]) for r in rows) / 5))
for i, r in enumerate(rows):
    y = 138 + i * 54
    arm = r["arm"]
    label(28, y + 5, names[arm], 16, 550)
    x = 204
    total = float(r["seconds_per_step"])
    gen = float(r["gen_s"])
    for seconds, color in [(gen, "#27689d"), (total - gen, "#14806d")]:
        width = seconds * scale
        parts.append(
            f'<rect x="{x:.2f}" y="{y - 14}" width="{width:.2f}" height="28" fill="{color}"/>'
        )
        x += width
    label(x + 10, y + 5, f"{total:.2f}", 16, 650)
    label(920, y + 5, format(float(r["tokens_s"]), ",.1f"), 16, 600, "end")
for x, color, text in [
    (28, "#27689d", "采样及对应调度"),
    (233, "#14806d", "其余关键路径耗时"),
]:
    parts.append(
        f'<rect x="{x}" y="{height - 52}" width="13" height="13" fill="{color}"/>'
    )
    label(x + 20, height - 40, text, 14)
label(
    28,
    height - 15,
    "各框架的阶段边界有差异，异步训练重叠部分只计一次。比较总时长时请同时检查回答长度和命中率。",
    13,
)
parts.append("</g></svg>")
(root / "comparison.svg").write_text("\n".join(parts))
