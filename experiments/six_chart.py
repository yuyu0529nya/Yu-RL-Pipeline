"""Draw measured phase timings with a shared x-axis. No plotting dependencies."""

import csv
import sys
from pathlib import Path


def draw(folder):
    with (folder / "summary.csv").open() as f:
        data = {x["arm"]: x for x in csv.DictReader(f) if x["part"] == "cycle"}
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="420" viewBox="0 0 1080 420" role="img" aria-label="六卡 GRPO 各阶段耗时、吞吐和峰值分配显存">',
        '<rect width="1080" height="420" fill="#f7f9fc" rx="18"/>',
        '<g font-family="Inter,Segoe UI,PingFang SC,Noto Sans CJK SC,sans-serif" fill="#14243c">',
    ]

    def text(x, y, value, size=16, weight=400, color="#14243c", anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{value}</text>'
        )

    def rect(x, y, w, h, color):
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{color}"/>'
        )

    text(28, 40, "六卡 GRPO  ·  相同采样器下的一轮训练", 24, 700)
    text(
        28,
        70,
        "6 × L40S   /   Qwen2.5-1.5B   /   576 组 × 4 条回答   /   三轮均值",
        16,
        400,
        "#50637c",
    )
    for x, label, color in [
        (28, "采样、打分与分组", "#a8c4ef"),
        (235, "策略更新", "#205399"),
    ]:
        rect(x, 94, 14, 14, color)
        text(x + 22, 107, label, 15)
    for x, label in [
        (168, "更新路径"),
        (738, "整轮秒数"),
        (891, "更新 token/s"),
        (1044, "峰值 MiB/卡"),
    ]:
        text(x, 149, label, 15, 600, "#51647e", "end")
    rect(26, 161, 1028, 1, "#d5dde8")
    methods = [
        ("slime-4", "slime · HF"),
        ("full-4", "Yu · 全投影"),
        ("selected-4", "Yu · 局部投影"),
        ("verl-4", "veRL · Actor"),
        ("tree-4", "Yu · 树形共享"),
    ]
    scale = 455 / max(float(d["mean_s"]) for d in data.values())
    for i, (k, name) in enumerate(methods):
        row = data[k + "/shared-16"]
        y = 178 + 41 * i
        fg = "#047457" if i == 4 else "#14243c"
        if i == 4:
            rect(24, y - 6, 1032, 37, "#ddf4eb")
        text(168, y + 18, name, 17, 600, fg, "end")
        left = scale * float(row["sample_s"])
        rect(186, y, left, 24, "#a8c4ef")
        rect(186 + left, y, scale * float(row["update_s"]), 24, "#205399")
        for x, key, spec in [
            (738, "mean_s", ".3f"),
            (891, "train_tps", ",.0f"),
            (1044, "peak_mib", ",.0f"),
        ]:
            text(x, y + 18, format(float(row[key]), spec), 17, 600, fg, "end")
    text(
        28,
        399,
        "仅计有效回答 token。显存为更新阶段单卡 PyTorch 峰值分配。外部框架仅测指定 Actor 路径。",
        15,
        400,
        "#50637c",
    )
    (folder / "comparison.svg").write_text("\n".join(parts + ["</g></svg>"]) + "\n")


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
