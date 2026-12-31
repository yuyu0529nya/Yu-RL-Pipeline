"""Compact, dependency-free comparison of paired, single-GPU timings."""

import json
import sys
from pathlib import Path


def draw(path):
    d = json.loads((path / "summary.json").read_text())
    arms = [("slime-4", "slime"), ("verl-4", "veRL"), ("tree-4", "Yu · 共享前缀")]
    times = {c["arm"]: c for c in d["cycle"] if not c["shared_rollout"]}
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="760" height="307" viewBox="0 0 1000 404" role="img" aria-label="策略更新与单轮采集训练时间对照">',
        '<rect width="1000" height="404" fill="#fafbfe" rx="14"/>',
        '<g font-family="system-ui, sans-serif" fill="#152a41">',
    ]

    def label(x, y, value, size=16, weight=450, color="#152a41"):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}">{value}</text>'
        )

    def bar(x, y, w, color):
        parts.append(
            f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="25" fill="{color}"/>'
        )

    label(32, 40, "相同的 768 条回答，训练节省的时间占整轮多少？", 24, 700)
    label(
        32,
        72,
        "单张 L40S  ·  Qwen2.5-1.5B  ·  每题 4 个回答  ·  768 + 8 token  ·  微批 4",
        16,
        450,
        "#486078",
    )
    label(32, 120, "策略更新 / 步", 19, 650)
    label(512, 120, "采集到更新 / 轮", 19, 650)
    label(32, 146, "19 步均值，取 3 轮中位数", 15)
    label(512, 146, "同一个 HF 采样器，单轮实测", 15)
    for j, (arm, name) in enumerate(arms):
        y = 178 + j * 55
        ms = d["matched"]["methods"][arm]["step_ms"]
        v = times[arm]
        label(32, y + 19, name, 16, 600)
        bar(153, y, ms * 0.68, "#146c72")
        label(164 + ms * 0.68, y + 19, f"{ms:.1f} ms", 16, 600)
        w = v["collection_s"] * 14
        bar(512, y, w, "#a1c8ef")
        bar(512 + w, y, v["updates_s"] * 14, "#146c72")
        label(522 + v["total_s"] * 14, y + 19, f"{v['total_s']:.2f} s", 16, 600)
    bar(32, 345, 22, "#a1c8ef")
    label(63, 364, "采样、打分和筛选")
    bar(244, 345, 22, "#146c72")
    label(275, 364, "策略更新")
    label(512, 364, "只比较单卡训练步骤，未启用原生分布式调度。", 15, 450, "#486078")
    parts.append("</g></svg>")
    (path / "timing.svg").write_text("\n".join(parts) + "\n")


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
