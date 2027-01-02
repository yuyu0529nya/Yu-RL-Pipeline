"""Render the audited fixed-step comparison with the Python standard library."""

import csv
from html import escape

from experiments.p421_plan import REPORT, SEEDS


def by(path, key):
    with path.open() as f:
        return {
            r[key]: {
                name: float(value) if value else None
                for name, value in r.items()
                if name != key
            }
            for r in csv.DictReader(f)
        }


def plot(folder=REPORT):
    perf = by(folder / "performance.csv", "job")
    pairs = by(folder / "pairs.csv", "pair")
    ref, yu = perf["verl_all"], perf["fast_all"]
    assert ref["steps"] == yu["steps"] == 72
    ink = "#11283d"
    secondary = "#516779"
    baseline = "#527095"
    candidate = "#047663"
    s = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="646" viewBox="0 0 1200 646" role="img" aria-labelledby="title desc">',
        '<title id="title">调优 veRL 与 Yu 的六卡长回答训练对照</title>',
        '<desc id="desc">左侧为三个种子的全作业吞吐，右侧为平均训练步耗时和固定训练预算下的资源开销。质量评测另列。</desc>',
        '<style>text{font-family:Inter,"PingFang SC","Noto Sans CJK SC",Arial,sans-serif;font-variant-numeric:tabular-nums}</style>',
    ]

    def box(x, y, w, h, color, r=0):
        s.append(
            f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="{r}" fill="{color}"/>'
        )

    def txt(x, y, label, size=17, color=ink, bold=400, anchor="start"):
        s.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" fill="{color}" text-anchor="{anchor}">{escape(str(label))}</text>'
        )

    box(0, 0, 1200, 646, "#f1f5f8")
    txt(
        38,
        40,
        "P4-2.1     /     QWEN2.5-7B-INSTRUCT     /     6 × L40S",
        15,
        secondary,
        700,
    )
    txt(
        38,
        90,
        f"对比调优 veRL，Yu 的全作业吞吐提高 {(pairs['all']['job_ratio'] - 1) * 100:.2f}%",
        34,
        ink,
        700,
    )
    txt(
        38,
        127,
        "在线 GRPO     ·     每种子 24 步     ·     每步 24 题 × 4 答     ·     遇 EOS 或 1,280 token 停止",
        18,
        secondary,
    )
    box(36, 156, 578, 421, "white", 14)
    box(636, 156, 528, 421, "white", 14)
    txt(60, 196, "每秒生成的回答 token", 22, ink, 700)
    for x, col, label in [(60, baseline, "调优 veRL"), (207, candidate, "Yu")]:
        box(x, 218, 14, 14, col, 3)
        txt(x + 22, 232, label, 16, secondary)
    txt(585, 232, "相对提升", 15, secondary, 400, "end")
    for i, k in enumerate(["a", "b", "c", "all"]):
        y = 263 + i * 79
        if k == "all":
            box(53, y - 9, 546, 69, "#ebf7f4", 8)
        txt(64, y + 30, SEEDS[i] if i < 3 else "合计", 16, ink, 600)
        for a, j, col in [("verl", 0, baseline), ("fast", 1, candidate)]:
            value = perf[f"{a}_{k}"]["job_tps"]
            width = value * 0.148
            box(145, y + j * 28, width, 19, col, 3)
            txt(153 + width, y + 15 + j * 28, f"{value:,.0f}", 16, col, 600)
        txt(
            585,
            y + 30,
            f"+{(pairs[k]['job_ratio'] - 1) * 100:.1f}%",
            17,
            candidate,
            700,
            "end",
        )
    txt(660, 196, "平均每步时间", 22, ink, 700)
    txt(1138, 196, "秒", 16, secondary, 400, "end")
    for i, (d, label, col) in enumerate(
        [(ref, "veRL", baseline), (yu, "Yu", candidate)]
    ):
        y = 223 + 50 * i
        txt(660, y + 21, label, 17, col, 700)
        box(720, y, 8 * d["step_s"], 29, "#e2e9ef", 4)
        box(720, y, 8 * d["gen_s"], 29, col, 4)
        txt(730, y + 20, "生成 %.2f" % d["gen_s"], 16, "white", 600)
        txt(1138, y + 21, "%.2f" % d["step_s"], 17, col, 700, "end")
    txt(660, 334, "灰色为生成结束后至本步结束的时间", 15, secondary)
    box(660, 356, 478, 1, "#d4dfe9")
    txt(660, 389, "三种子合计", 16, secondary)
    txt(997, 389, "调优 veRL", 16, baseline, 700, "end")
    txt(1138, 389, "Yu", 16, candidate, 700, "end")
    for i, (name, key) in enumerate(
        [
            ("P95 步耗时（秒）", "p95_s"),
            ("GPU 小时", "job_gpu_h"),
            ("单卡峰值显存（GiB）", "peak_gib"),
            ("GPU 忙碌率（%）", "job_busy"),
        ]
    ):
        y = 430 + i * 39
        txt(660, y, name)
        for x, d, col in [(997, ref, baseline), (1138, yu, candidate)]:
            txt(x, y, f"{d[key]:.2f}", 17, col, 600, "end")
    txt(
        38,
        618,
        "全作业计入加载、保存与退出。卡时按固定训练步数计算，调参和离线评测另计。",
        17,
        secondary,
    )
    s.append("</svg>")
    (folder / "comparison.svg").write_text("\n".join(s) + "\n")


if __name__ == "__main__":
    plot()
