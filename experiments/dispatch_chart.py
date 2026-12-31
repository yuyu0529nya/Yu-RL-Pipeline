"""Render the measured curves directly from dispatch_report CSVs."""

import csv
from pathlib import Path
from xml.etree import ElementTree as ET

root = Path("results/dispatch")
with (root / "summary.csv").open() as f:
    runs = [x for x in csv.DictReader(f) if x["first"] == "1" and x["last"] == "24"]
with (root / "steps.csv").open() as f:
    steps = list(csv.DictReader(f))
names = {
    "eager": "Eager · 均匀同步",
    "graph": "图执行 · 均匀同步",
    "priority": "优先复采 · 同步",
    "async": "优先复采 · 本卡异步",
    "pool": "优先复采 · 跨卡异步",
}
colors = ["#536176", "#1e71a1", "#cc7623", "#884ba5", "#00856e", "#a6374a"]
height = 485 + len(runs) * 44
parts = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {height}" role="img" aria-label="每秒有效组与累计有效组">',
    '<rect width="100%" height="100%" rx="12" fill="#f6f9fc"/>',
    '<g font-family="system-ui, PingFang SC, sans-serif" fill="#19364c">',
]


def label(x, y, text, size=15, weight=400, anchor="start"):
    parts.append(
        f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{text}</text>'
    )


def line(x, y, u, v, c="#d6dfe6", w=1):
    parts.append(
        f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}"/>'
    )


label(34, 41, "在线 GRPO   /   相同预算下的有效组吞吐", 24, 700)
label(
    34,
    70,
    "Qwen2.5-7B LoRA   ·   6 × L40S   ·   每组 4 答   ·   192 个不同前缀   ·   24 步共 576 组",
    16,
)
label(34, 110, "配置", 15, 650)
label(245, 110, "有效组 / 秒", 15, 650)
for x, text in [(716, "有效率"), (832, "秒 / 步"), (963, "回答 token/s")]:
    label(x, 110, text, 15, 650, "end")
maximum = max(float(r["mixed_s"]) for r in runs)
for i, r in enumerate(runs):
    y = 142 + 44 * i
    name = r["arm"]
    line(34, y, 52, y, colors[i], 5)
    label(62, y + 5, names.get(name, name), 15, 550)
    w = float(r["mixed_s"]) / maximum * 320
    parts.append(
        f'<rect x="245" y="{y - 12}" width="{w}" height="24" rx="2" fill="{colors[i]}"/>'
    )
    label(254 + w, y + 5, format(float(r["mixed_s"]), ".3f"), 15, 600)
    label(716, y + 5, format(float(r["mixed_pct"]), ".1f") + "%", 16, 500, "end")
    label(832, y + 5, format(float(r["step_s"]), ".2f"), 16, 500, "end")
    label(963, y + 5, format(float(r["tokens_s"]), ",.0f"), 16, 500, "end")
top = 190 + 44 * len(runs)
bottom = top + 211
label(34, top - 27, "累计有效组", 17, 650)
peak = max(int(r["mixed"]) for r in runs)
cap = ((peak + 39) // 40) * 40
for i in range(5):
    y = bottom - 211 * i / 4
    line(86, y, 954, y)
    label(72, y + 5, str(int(i * cap / 4)), 14, 400, "end")
for k in range(0, 25, 4):
    label(86 + 868 * k / 24, bottom + 25, str(k), 14, 400, "middle")
boundary = 86 + 868 / 3
line(boundary, top, boundary, bottom, "#8da5ba", 1.6)
label(boundary + 10, top + 22, "第 9 步开始复采", 14, 500)
for i, r in enumerate(runs):
    total = 0
    points = [f"86,{bottom}"]
    for x in steps:
        if x["arm"] == r["arm"]:
            total += int(x["mixed"])
            points.append(
                f"{86 + 868 * int(x['step']) / 24:.1f},{bottom - 211 * total / cap:.1f}"
            )
    assert total == int(r["mixed"])
    parts.append(
        f'<polyline points="{" ".join(points)}" stroke="{colors[i]}" stroke-width="3" fill="none" opacity=".85"/>'
    )
label(954, bottom + 49, "训练步", 14, 400, "end")
label(
    34,
    height - 17,
    "同题 4 答中同时有正确和错误回答，计为一个有效组。曲线接近或重合表示相同预算下产生的有效组数接近。",
    13,
)
parts.append("</g></svg>")
svg = "\n".join(parts)
ET.fromstring(svg)
(root / "comparison.svg").write_text(svg)
