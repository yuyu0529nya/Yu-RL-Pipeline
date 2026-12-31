"""Offline visual summaries of the registered endpoint and sampling controls."""

from math import ceil, floor
from statistics import mean

from experiments.p2_chart import FAINT, INK, MUTED, TRAIN, TUNED, YU, Chart
from experiments.p27_chart import plot
from experiments.p27_task import SEEDS, read
from experiments.p28_data import OUT
from experiments.p28_plan import CHECKS, MARGIN
from experiments.p28_verify import rows

ARMS = ("verl", "yu")
LABELS = {"all": "全部 770 条", "old": "原有 245 条", "new": "新增 525 条"}


def save(c, name):
    (OUT / f"{name}.svg").write_text("\n".join(c.data + ["</g></svg>", ""]))


def headline():
    data = rows("curve")
    tests = [r for r in rows("intervals") if r["version"] == "p28"]
    decision = read(OUT / "verdict.json")
    c = Chart(
        1116,
        "P2-8   /   用一半算力，能保住第 200 步的效果吗？",
        "Qwen2.5-7B-Instruct    ·    6 × L40S    ·    每框架 3 个种子 × 200 步    ·    19 个留出任务",
    )
    c.key(895, 48, TUNED, "原生 veRL")
    c.key(1048, 48, YU, "Yu Pipeline")
    c.box(30, 110, 1180, 345, r=16)
    for i, (key, label) in enumerate(
        [("joint", "留出集联合成功率"), ("call", "工具调用精确匹配率")]
    ):
        pts = [
            [
                (
                    k,
                    mean(
                        float(r[key])
                        for r in data
                        if r["arm"] == (a if k else "initial")
                        and int(r["step"]) == k
                        and r["split"] == "all"
                        and r["version"] in ("p28", "initial")
                    ),
                )
                for k in [0, *CHECKS]
            ]
            for a in ARMS
        ]
        plot(c, 100 + 580 * i, 190, 478, 183, label, pts)
    c.box(30, 470, 1180, 347, r=16)
    c.text(60, 508, "终点差值及 95% 区间   /   Yu 减 veRL，单位为百分点", 21, bold=True)
    c.text(1172, 508, "橙色虚线为 −2 pp 非劣界值", 16, TRAIN, "end")
    low = min(-4, floor(min(float(t["lo"]) for t in tests) - 0.5))
    high = max(3, ceil(max(float(t["hi"]) for t in tests) + 0.5))

    def px(v):
        return 380 + (v - low) / (high - low) * 500

    for v in [low, 0, high]:
        c.box(px(v), 546, 1, 223, FAINT)
        c.text(px(v), 540, f"{v:g}", 14, MUTED, "middle")
    c.data.append(
        f'<path d="M{px(-MARGIN)} 546 v223" stroke="{TRAIN}" stroke-width="2" stroke-dasharray="5 4"/>'
    )
    for j, t in enumerate(tests):
        y = 566 + 36 * j
        if j % 2 == 0:
            c.text(60, y + 20, LABELS[t["split"]], 18, bold=True)
            if j:
                c.box(52, y - 19, 1130, 1, FAINT)
        c.text(
            220, y + 5, "联合成功" if t["metric"] == "joint" else "精确调用", 16, MUTED
        )
        col = YU if int(t["passed"]) else TRAIN
        lo, m, hi = [float(t[k]) for k in ("lo", "pp", "hi")]
        c.box(px(lo), y - 1.5, px(hi) - px(lo), 3, col)
        for v in [lo, hi]:
            c.box(px(v) - 1, y - 5, 2, 10, col)
        c.data.append(f'<circle cx="{px(m)}" cy="{y}" r="5" fill="{col}"/>')
        c.text(
            1170, y + 6, f"{m:+.2f}     [ {lo:+.2f}, {hi:+.2f} ]", 18, col, "end", True
        )
    c.text(
        60,
        794,
        "主检验使用全部留出集。两项区间下界均须高于 −2。按任务及配对种子联合重采样 20,000 次。",
        16,
        MUTED,
    )
    c.box(30, 832, 1180, 257, r=16)
    c.text(60, 872, "三个种子的累计 GPU 小时", 22, bold=True)
    tab = [t for t in rows("cost") if t["seed"] == "all"]
    top = max(float(r["verl_gpu_h"]) for r in tab)
    for j, t in enumerate(tab):
        y = 910 + j * 65
        c.text(60, y + 20, "训练循环" if j == 0 else "含启动和保存", 18, bold=True)
        for col, name, dy in [(TUNED, "verl_gpu_h", 0), (YU, "yu_gpu_h", 22)]:
            value = float(t[name])
            w = value / top * 505
            c.box(235, y + dy - 7, w, 15, col, 3)
            c.text(245 + w, y + dy + 6, f"{value:.2f}", 16, col)
        c.text(
            1170,
            y + 18,
            f"节省 {float(t['saved_h']):.2f} GPU 小时    /    {float(t['fraction']):.2%}",
            19,
            INK,
            "end",
            True,
        )
    label = lambda b: "通过" if b else "未通过"
    c.text(
        60,
        1061,
        f"终点非劣性  {label(decision['noninferior'])}      ·      两种成本均下降至少 50%  {label(decision['halved'])}      ·      不计公共离线评估",
        17,
        MUTED,
    )
    save(c, "comparison")


def late():
    c = Chart(
        895,
        "训练后期的分化来自哪些样本？",
        "第 160、180、200 步    ·    相同的 770 条留出样本    ·    每步每边共 2,310 次预测",
    )
    c.key(900, 48, TUNED, "原生 veRL")
    c.key(1050, 48, YU, "Yu Pipeline")
    data = rows("curve")
    for j, key in enumerate(["joint", "call", "turn_errors"]):
        y = 110 + j * 210
        c.box(30, y, 1180, 198, r=16)
        c.text(
            60,
            y + 39,
            ["联合成功率", "调用精确率", "用户消息数错误次数"][j],
            20,
            bold=True,
        )
        for i, k in enumerate([160, 180, 200]):
            x = 295 + i * 310
            c.text(x + 110, y + 39, f"第 {k} 步", 17, MUTED, "middle")
            for role, col, dx in [("verl", TUNED, 0), ("yu", YU, 117)]:
                c.text(
                    x + dx + 53,
                    y + 72,
                    "veRL" if role == "verl" else "Yu",
                    16,
                    col,
                    "middle",
                    True,
                )
        for l, version in enumerate(["p27", "p28"]):
            yy = y + 107 + 52 * l
            c.text(60, yy + 5, "P2-7 复评" if not l else "P2-8", 18, bold=True)
            c.box(60, yy - 24, 1110, 1, FAINT)
            for i, k in enumerate([160, 180, 200]):
                for arm, col, dx in [("verl", TUNED, 0), ("yu", YU, 117)]:
                    a = [
                        float(t[key])
                        for t in data
                        if t["split"] == "all"
                        and t["version"] == version
                        and t["arm"] == arm
                        and int(t["step"]) == k
                    ]
                    c.text(
                        348 + i * 310 + dx,
                        yy + 5,
                        f"{mean(a):.2%}" if j < 2 else f"{sum(a):.0f}",
                        19,
                        col,
                        "middle",
                        True,
                    )
    c.text(50, 781, "三种子终点联合成功率", 20, bold=True)
    for i, s in enumerate(SEEDS):
        vals = [
            next(
                float(t["joint"])
                for t in data
                if t["version"] == "p28"
                and t["split"] == "all"
                and int(t["step"]) == 200
                and int(t["seed"]) == s
                and t["arm"] == arm
            )
            for arm in ARMS
        ]
        c.text(
            50 + i * 395,
            836,
            f"{s}     {vals[0]:.2%}   →   {vals[1]:.2%}",
            19,
            bold=True,
        )
    save(c, "late")


def count_errors():
    records = rows("counts")
    c = Chart(
        855,
        "用户消息数   /   训练与留出的差距",
        "横轴为训练步数，纵轴为计数错误率（含无法解析）。各图内部对照相同题目与种子。",
    )
    c.key(900, 48, TUNED, "原生 veRL")
    c.key(1050, 48, YU, "Yu Pipeline")
    for i, (mode, title, note) in enumerate(
        [
            ("train", "训练回答", "每 20 步，5,760 条随机生成回答"),
            ("heldout", "留出评测", "每个检查点，2,310 条贪心生成回答"),
        ]
    ):
        x = 30 + 598 * i
        c.box(x, 110, 582, 364, r=16)
        c.text(x + 30, 150, title, 21, bold=True)
        c.text(x + 30, 180, note, 17, MUTED)
        base = x + 75

        def px(k, base=base):
            return base + (k - 80) * 3.4

        def py(p):
            return 414 - p * 500

        for j in range(5):
            y = py(j / 10)
            c.box(base, y, 408, 1, FAINT)
            c.text(base - 10, y + 5, f"{j * 10}%", 15, MUTED, "end")
        for step in (80, 120, 160, 200):
            c.text(px(step), 442, step, 16, MUTED, "middle")
        for arm, col in zip(ARMS, (TUNED, YU)):
            pts = []
            for k in (80, 100, 120, 140, 160, 180, 200):
                b = [
                    r
                    for r in records
                    if r["mode"] == mode and r["arm"] == arm and int(r["end"]) == k
                ]
                if not b:
                    continue
                rate = sum(
                    int(r["n"]) for r in b if r["prediction"] != r["actual"]
                ) / sum(int(r["n"]) for r in b)
                pts.append((px(k), py(rate)))
            coords = " ".join(f"{u:.1f},{v:.1f}" for u, v in pts)
            c.data.append(
                f'<polyline points="{coords}" fill="none" stroke="{col}" stroke-width="3"/>'
            )
            for u, v in pts:
                c.data.append(
                    f'<circle cx="{u:.1f}" cy="{v:.1f}" r="4" fill="white" stroke="{col}" stroke-width="2"/>'
                )
            offset = -6 if (arm == "verl") == (mode == "train") else 17
            c.text(px(200) + 10, pts[-1][1] + offset, f"{rate:.2%}", 16, col, bold=True)
    c.box(30, 490, 1180, 325, r=16)
    c.text(60, 533, "第 200 步，实际有两条用户消息时的误报", 21, bold=True)
    c.text(
        60,
        565,
        "同一组 513 个前缀 × 3 个种子。按模型预测的条数分别计错，单位为次。",
        17,
        MUTED,
    )
    series = {}
    for a in ARMS:
        b = [
            r
            for r in records
            if r["mode"] == "heldout"
            and r["actual"] == "2"
            and r["arm"] == a
            and r["end"] == "200"
        ]
        for j in ("1", "3", "4", "other"):
            series[a, j] = sum(
                int(r["n"])
                for r in b
                if (
                    r["prediction"] == j
                    if j != "other"
                    else r["prediction"] not in ("1", "2", "3", "4")
                )
            )
    limit = max(max(series.values()), 1)
    for i, j in enumerate(("1", "3", "4", "other")):
        x = 60 + 285 * i
        c.text(x, 617, f"预测为 {j} 条" if j != "other" else "其余错误", 17, MUTED)
        for m, (a, col) in enumerate(zip(ARMS, (TUNED, YU))):
            n = series[a, j]
            w = n / limit * 182
            y = 640 + 38 * m
            c.box(x, y, 182, 18, "#EBF1F5", 3)
            c.box(x, y, w, 18, col, 3)
            c.text(x + 232, y + 16, n, 18, col, "end", True)
    for i, a in enumerate(ARMS):
        n = sum(v for (arm, _), v in series.items() if a == arm)
        c.text(
            60 + i * 510,
            770,
            ("原生 veRL" if not i else "Yu Pipeline")
            + f"    {n:,} / 1,539 错误（{n / 1539:.2%}）",
            19,
            TUNED if not i else YU,
            bold=True,
        )
    save(c, "count_errors")


if __name__ == "__main__":
    headline()
    late()
    count_errors()
