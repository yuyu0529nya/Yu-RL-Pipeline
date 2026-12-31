"""Reproducible comparison figure. No interpolation between training runs."""

import csv
from xml.etree import ElementTree as ET

from experiments.p0_plan import EVAL, ROOT


def load(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


perf = {r["arm"]: r for r in load("throughput.csv")}
held = {
    (r["arm"], int(r["step"])): r for r in load("quality.csv") if r["split"] == "held"
}
arms = [
    ("verl", "原生 veRL", "#405470"),
    ("uniform", "树形 · 均匀", "#6b55ae"),
    ("dense", "对齐 · 全输出", "#2675a3"),
    ("projected", "对齐 · 回答输出", "#007960"),
    ("priority", "树形 · 优先复采", "#b45e13"),
    ("corrected", "树形 · 概率校正", "#a53863"),
]
svg = ET.Element(
    "svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 1080 724", role="img"
)
ET.SubElement(svg, "title").text = "104 步 7B GRPO 吞吐和留出效果"
g = ET.SubElement(svg, "g", {"font-family": "system-ui, PingFang SC, sans-serif"})


def txt(x, y, text, size=15, w=400, anchor="start", color="#183650"):
    ET.SubElement(
        g,
        "text",
        {
            "x": str(x),
            "y": str(y),
            "font-size": str(size),
            "font-weight": str(w),
            "text-anchor": anchor,
            "fill": color,
        },
    ).text = str(text)


def rect(x, y, w, h, c):
    ET.SubElement(g, "rect", x=str(x), y=str(y), width=str(w), height=str(h), fill=c)


rect(0, 0, 1080, 724, "#f7fafc")
txt(34, 45, "104 步在线 GRPO    /    吞吐与留出效果", 25, 700)
txt(
    34,
    78,
    "Qwen2.5-7B LoRA    ·    6 × L40S    ·    每组实验 9,984 条回答    ·    424 个独立前缀，7 个留出任务",
    16,
)
txt(35, 122, "配置", 15, 600)
txt(243, 122, "回答 token/s", 15, 600)
txt(600, 122, "相对吞吐", 15, 600, "end")
txt(641, 122, "各检查点命中数量 / 424", 15, 600)
for j, k in enumerate(EVAL):
    txt(668 + j * 58, 148, f"{k} 步", 13, 500, "middle")
for j, (key, name, col) in enumerate(arms):
    y = 178 + 41 * j
    vals = [held["initial", 0]] + [held[key, k] for k in EVAL[1:]]
    t = float(perf[key]["tokens_s"])
    width = 205 * t / max(float(x["tokens_s"]) for x in perf.values())
    rect(35, y - 11, 5, 22, col)
    txt(50, y + 6, name, 16, 600, color=col)
    rect(243, y - 10, width, 20, col)
    txt(253 + width, y + 5, f"{t:,.0f}", 15, 600)
    txt(
        600, y + 5, format(float(perf[key]["token_ratio"]), ".3f") + "×", 16, 600, "end"
    )
    for i, r in enumerate(vals):
        x = 668 + i * 58
        rect(x - 26, y - 15, 52, 30, "#dfebf1" if i < 6 else "#c7eade")
        txt(x, y + 5, r["hits"], 15, 600 if i == 6 else 400, "middle")
txt(35, 447, "留出集参考答案的平均每 token 负对数似然，越低越好", 17, 650)


def ycoord(n):
    return 476 + 148 * (0.66 - n) / 0.03


for i in range(4):
    n = 0.66 - i * 0.01
    txt(75, ycoord(n) + 5, f"{n:.2f}", 13, 450, "end")
    rect(91, ycoord(n), 938, 1, "#c9d9e4")
for k in EVAL:
    txt(91 + 938 * k / 104, 652, k, 14, 450, "middle")
for key, _, col in arms:
    xy = [
        (
            91 + 938 * k / 104,
            ycoord(float(held[key if k else "initial", k]["token_nll"])),
        )
        for k in EVAL
    ]
    ET.SubElement(
        g,
        "polyline",
        {
            "points": " ".join(f"{x:.2f},{y:.2f}" for x, y in xy),
            "stroke": col,
            "stroke-width": "2.1",
            "fill": "none",
        },
    )
    for x, y in xy:
        ET.SubElement(g, "circle", cx=str(x), cy=str(y), r="3", fill=col)
txt(
    35,
    697,
    "前四行共享均匀题序。后两行改变了选题分布，单列为采样实验。折线连接实际检查点。",
    14,
)
ET.indent(svg)
ET.ElementTree(svg).write(ROOT / "comparison.svg", encoding="unicode")
