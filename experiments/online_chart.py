"""Render the paired rollout/training timeline from synchronized worker clocks."""

import csv
import json
import sys
from pathlib import Path


def render(folder):
    with (folder / "summary.csv").open() as f:
        data = {row["arm"]: row for row in csv.DictReader(f) if row["first"] == "3"}
    records = [
        list(
            map(
                json.loads,
                (folder / "paired" / f"rank{r}.jsonl").read_text().splitlines(),
            )
        )
        for r in range(6)
    ]
    # Use the same preselected step for both schedules, including all ranks.
    groups = [
        [
            next(
                r for r in rows if r["arm"] == mode and r["rep"] == 0 and r["step"] == 2
            )
            for rows in records
        ]
        for mode in ("serial", "overlap")
    ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="650" viewBox="0 0 1080 650" role="img" aria-label="三卡采样与三卡更新实测时间线">',
        '<rect width="1080" height="650" rx="16" fill="#f5f8fc"/>',
        '<g font-family="Arial,PingFang SC,Noto Sans CJK SC,sans-serif">',
    ]

    def text(x, y, content, size=15, bold=400, color="#183146", align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" fill="{color}" text-anchor="{align}">{content}</text>'
        )

    def bar(x, y, w, color, h=13):
        if w > 0:
            svg.append(
                f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" rx="2" fill="{color}"/>'
            )

    colors = {"rollout": "#3274b8", "backward": "#078478", "reduce_step": "#c88028"}
    text(30, 45, "同一策略版本内，采样与更新如何重叠", 26, 700)
    text(
        30,
        76,
        "6 × L40S    /    Qwen2.5-1.5B    /    每步 48 组 × 4 条回答    /    展示第一轮第 3 步",
        17,
        400,
        "#50657a",
    )
    for i, (k, v) in enumerate(zip(colors, ["采样与评分", "前后向", "归约与优化器"])):
        bar(32 + 162 * i, 97, 17, colors[k])
        text(56 + 162 * i, 109, v)
    max_t = max(max(r["end"] for r in g) - min(r["start"] for r in g) for g in groups)
    scale = 875 / max_t
    for i, group in enumerate(groups):
        y = 156 + 239 * i
        a = min(r["start"] for r in group)
        b = max(r["end"] for r in group)
        label = ["串行执行", "流水线重叠"][i]
        d = data[group[0]["arm"]]
        text(30, y, label, 19, 700)
        text(
            1044,
            y,
            "示例步 {:.0f} ms    /    18 步平均 {:.0f} ms".format(
                (b - a) * 1000, 1000 * float(d["s_step"])
            ),
            16,
            600,
            "#385773",
            "end",
        )
        for j, r in enumerate(group[3:] + group[:3]):
            pos = y + 19 + j * 25
            text(32, pos + 12, ("采样" if j < 3 else "训练") + f" GPU {r['gpu']}", 14)
            bar(153, pos, (b - a) * scale, "#e1e9f1")
            for k, s, t in r["events"]:
                bar(153 + (s - a) * scale, pos, (t - s) * scale, colors[k])
        for ms in range(0, int(max_t * 1000) + 1, 100):
            text(
                round(153 + ms / 1000 * scale),
                y + 187,
                str(ms),
                13,
                400,
                "#50657a",
                "middle",
            )
        text(1053, y + 187, "ms", 13, 400, "#50657a", "end")
    text(
        30,
        621,
        "灰色包含通信、等待、权重发布和同步。色块由主机时间戳和 CUDA 同步界定，不代表 GPU 内核利用率。",
        15,
        400,
        "#50657a",
    )
    (folder / "timeline.svg").write_text("\n".join(svg + ["</g></svg>"]) + "\n")


if __name__ == "__main__":
    render(Path(sys.argv[1]))
