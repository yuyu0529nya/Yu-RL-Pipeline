"""Plot actual full-loop times and throughput, with raw per-step observations."""

import csv
import math
from xml.etree import ElementTree as ET

from experiments.framework_export import root


def data(name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


runs = data("summary.csv")
steps = data("steps.csv")
labels = {"verl": "veRL 0.6.1", "slime": "slime 适配版", "yu": "Yu Pipeline"}
assert [r["arm"] for r in runs] == list(labels) and len(steps) == 72
out = ET.Element(
    "svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 1080 666", role="img"
)
ET.SubElement(out, "title").text = "六卡 GRPO 同题序在线训练 · 每步耗时与有效组吞吐"
g = ET.SubElement(
    out, "g", {"font-family": "system-ui, PingFang SC, sans-serif", "fill": "#16334a"}
)


def text(x, y, value, size=15, weight=400, anchor="start", color="#16334a"):
    ET.SubElement(
        g,
        "text",
        {
            "x": str(x),
            "y": str(y),
            "font-size": str(size),
            "font-weight": str(weight),
            "text-anchor": anchor,
            "fill": color,
        },
    ).text = str(value)


def box(x, y, w, h, color):
    ET.SubElement(
        g, "rect", x=str(x), y=str(y), width=str(w), height=str(h), fill=color
    )


box(0, 0, 1080, 666, "#f6f9fc")
text(36, 47, "在线 GRPO   /   三套训练系统的端到端实测", 25, 700)
text(
    36,
    80,
    "Qwen2.5-7B LoRA    ·    6 × L40S    ·    同一题序，重新采样    ·    每步 24 题 × 4 答    ·    连续 24 步",
    16,
)
palette = ["#2675a3", "#edac52", "#168773", "#98a5b3"]
for x, c, s in zip(
    [36, 278, 440, 672],
    palette,
    ["生成与调度", "旧概率重算", "更新及剩余训练等待", "其余开销与独立权重发布"],
):
    box(x, 111, 15, 12, c)
    text(x + 23, 123, s)
for x, s in [(760, "秒 / 步"), (900, "回答 token/s"), (1040, "有效组 / 秒")]:
    text(x, 165, s, 15, 600, "end")
scale = 500 / max(float(r["seconds_per_step"]) for r in runs)
for j, r in enumerate(runs):
    y = 197 + 53 * j
    text(36, y + 6, labels[r["arm"]], 17, 600)
    x = 179
    total = float(r["seconds_per_step"])
    stages = [float(r[k]) for k in ("gen_s", "old_s", "train_s")]
    for t, c in zip(stages + [max(0.0, total - sum(stages))], palette):
        box(x, y - 14, t * scale, 28, c)
        if t * scale > 53:
            text(
                x + t * scale / 2,
                y + 5,
                f"{t:.2f}",
                14,
                550,
                "middle",
                "#17354b" if c == palette[1] else "white",
            )
        x += t * scale
    for col, val in [
        (760, f"{total:.2f}"),
        (900, format(float(r["tokens_s"]), ",.0f")),
        (1040, format(float(r["mixed_s"]), ".3f")),
    ]:
        text(col, y + 6, val, 17, 650, "end")

text(36, 371, "24 步实际耗时（秒）", 19, 650)
top = 409
limit = 10 * math.ceil(max(float(r["seconds"]) for r in steps) / 10)


def xy(r):
    return (
        86 + 940 * (int(r["step"]) - 1) / 23,
        top + 157 * (1 - float(r["seconds"]) / limit),
    )


for i in range(0, limit + 1, 10):
    y = top + 157 * (1 - i / limit)
    text(68, y + 5, i, 14, 450, "end")
    box(86, y, 940, 1, "#d6e0e8")
for i in [1, 4, 8, 12, 16, 20, 24]:
    text(86 + 940 * (i - 1) / 23, 593, i, 14, 450, "middle")
for (arm, label), x, c in zip(
    labels.items(), [539, 704, 894], ["#2264a0", "#ad601c", "#008369"]
):
    box(x, 362, 20, 4, c)
    text(x + 29, 370, label, 15, 550)
    points = [xy(r) for r in steps if r["arm"] == arm]
    ET.SubElement(
        g,
        "polyline",
        {
            "points": " ".join(f"{x:.2f},{y:.2f}" for x, y in points),
            "stroke": c,
            "fill": "none",
            "stroke-width": "2.7",
        },
    )
    for a, b in points:
        ET.SubElement(g, "circle", cx=str(a), cy=str(b), r="3", fill=c)
text(
    36,
    625,
    "整步含采样、打分和训练，重叠部分只计一次。各系统权重切换和计时边界见报告。",
    14,
)
text(
    36,
    649,
    "slime 0.2.0 使用原同步主循环与 FSDP2，适配 LoRA 和 vLLM。有效组需同组四答有对有错。",
    14,
)
ET.indent(out)
ET.ElementTree(out).write(root / "comparison.svg", encoding="unicode")
