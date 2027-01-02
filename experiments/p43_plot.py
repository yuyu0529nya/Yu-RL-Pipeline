"""Render checkpoint means and paired cost-to-target using only the audited tables."""

from html import escape
from statistics import mean

from experiments.p43_train import CHECKS, REPORT, TARGET
from experiments.p421_plan import SEEDS
from experiments.p421_replay import load_csv


def render(folder=REPORT):
    curve = load_csv(folder, "curve")
    costs = {
        row["job"]: float(row["target_gpu_h"]) for row in load_csv(folder, "targets")
    }
    colors = {"verl": "#405f92", "fast": "#087765"}
    ink, muted, grid = "#142c43", "#52677b", "#dce5ee"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="700" viewBox="0 0 1200 700" role="img" aria-labelledby="title desc">',
        '<title id="title">六卡长回答训练的留出效果与达标成本</title>',
        '<desc id="desc">上图按训练步数对比三个种子的平均精确调用率和联合成功率。下表按每个种子实际连续达标的时间比较训练卡时。</desc>',
        '<style>text{font-family:Inter,"PingFang SC","Noto Sans CJK SC",Arial,sans-serif;font-variant-numeric:tabular-nums}</style>',
        '<rect width="1200" height="700" fill="#f3f7fa"/>',
    ]

    def text(x, y, label, size=17, color=ink, weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(label))}</text>'
        )

    def line(x, y, u, v, color, width=1, dashed=False):
        dash = ' stroke-dasharray="7 5"' if dashed else ""
        svg.append(
            f'<line x1="{x}" y1="{y:.2f}" x2="{u}" y2="{v:.2f}" stroke="{color}" stroke-width="{width}"{dash}/>'
        )

    text(36, 46, "长回答在线 GRPO   /   六卡三种子", 26, ink, 700)
    for arm, title, x in [("verl", "调优 veRL", 846), ("fast", "Yu", 1050)]:
        line(x, 38, x + 35, 38, colors[arm], 4, arm == "verl")
        text(x + 46, 44, title, 19, colors[arm], 600)
    for left, metric, title, low, high in [
        (26, "call", "精确调用率", 40, 90),
        (612, "joint", "联合成功率", 10, 60),
    ]:
        svg.append(
            f'<rect x="{left}" y="73" width="562" height="350" rx="14" fill="white"/>'
        )
        text(left + 23, 110, title, 22, ink, 650)
        threshold = round(100 * TARGET[metric])
        text(left + 535, 108, f"虚线门槛  {threshold}%", 16, "#945517", 500, "end")
        origin = left + 69

        def height(value):
            return 353 - (value - low) * 211 / (high - low)

        for tick in range(low, high + 1, 10):
            y = height(tick)
            text(origin - 12, y + 5, f"{tick}%", 15, muted, 400, "end")
            boundary = tick == threshold
            line(
                origin,
                y,
                origin + 459,
                y,
                "#bf7a35" if boundary else grid,
                1.6 if boundary else 1,
                boundary,
            )
        for j, step in enumerate(CHECKS):
            text(origin + j * 51, 379, step, 15, muted, 400, "middle")
        text(left + 285, 407, "训练步数", 16, muted, 400, "middle")
        for arm, color in colors.items():
            points = []
            for j, step in enumerate(CHECKS):
                values = [
                    float(r[metric])
                    for r in curve
                    if int(r["step"]) == step and r["job"].startswith(arm + "_")
                ]
                assert len(values) == 3
                points.append((origin + j * 51, height(100 * mean(values))))
            for (x, y), (u, v) in zip(points, points[1:]):
                line(x, y, u, v, color, 3, arm == "verl")
            for x, y in points:
                svg.append(
                    f'<circle cx="{x}" cy="{y:.2f}" r="3.4" stroke="{color}" stroke-width="2" fill="{"white" if arm == "verl" else color}"/>'
                )
    text(38, 464, "连续两次达标时的累计训练 GPU 小时", 21, ink, 650)
    text(1157, 464, "各种子独立判定，计至第二次确认", 16, muted, 400, "end")
    for idx, letters in enumerate(("a", "b", "c", "abc")):
        x = 27 + idx * 292
        total = len(letters) == 3
        svg.append(
            f'<rect x="{x}" y="486" width="270" height="141" rx="12" fill="{"#e2f1ed" if total else "white"}"/>'
        )
        text(x + 18, 518, "三种子合计" if total else f"种子 {SEEDS[idx]}", 18, ink, 600)
        a, b = [sum(costs[f"{arm}_{k}"] for k in letters) for arm in colors]
        text(x + 18, 559, f"{a:.2f}", 25, colors["verl"], 600)
        text(x + 106, 559, "→", 23, muted)
        text(x + 149, 559, f"{b:.2f}", 25, colors["fast"], 600)
        text(x + 18, 602, f"节省  {1 - b / a:.2%}", 19, ink, 600)
    text(
        36,
        669,
        "曲线为三个种子的均值，每个检查点评估 770 条留出前缀。达标要求两项同时过线，终点非劣性另行检验。",
        17,
        muted,
    )
    return "\n".join([*svg, "</svg>", ""])


if __name__ == "__main__":
    (REPORT / "convergence.svg").write_text(render())
