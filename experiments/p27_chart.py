"""Plot measured time-to-quality, endpoint metrics, and reward diagnostics."""

from math import ceil
from statistics import mean

from experiments.p2_chart import FAINT, INK, MUTED, TUNED, YU, Chart
from experiments.p27_plan import PRIMARY
from experiments.p27_task import CHECKS, OUT
from experiments.p27_verify import rows

ARMS = ("verl", "yu")
COLORS = (TUNED, YU)


def save(c, k):
    (OUT / f"{k}.svg").write_text("\n".join([*c.data, "</g></svg>", ""]))


def avg(data, key):
    return mean(float(t[key]) for t in data)


def series(data, key, clock=False, train=False):
    points = []
    for arm in ARMS:
        curve = []
        for k in [*CHECKS] if train else [0, *CHECKS]:
            z = [
                r
                for r in data
                if r["arm"] == (arm if k else "initial")
                and int(r["end" if train else "step"]) == k
            ]
            curve.append((avg(z, "gpu_h") if clock else k, avg(z, key)))
        points.append(curve)
    return points


def plot(c, x, y, w, h, title, points, clock=False, threshold=0):
    c.text(x - 26, y - 34, title, 20, bold=True)
    hi = ceil(max(v for curve in points for t, v in curve) * 5) / 5
    xmax = 4 * ceil(max(curve[-1][0] for curve in points) / 4) if clock else 200

    def px(t):
        return x + t * w / xmax

    def py(t):
        return y + h * (1 - t / hi)

    for j in range(5):
        v = hi * j / 4
        c.text(x - 10, py(v) + 5, f"{v:.0%}", 14, MUTED, "end")
        c.box(x, py(v), w, 1, FAINT)
        c.text(px(j * xmax / 4), y + h + 24, f"{j * xmax / 4:g}", 15, MUTED, "middle")
    if threshold:
        c.data.append(
            f'<path d="M{x} {py(threshold)} h{w}" stroke="#AF5518" stroke-dasharray="5 4" stroke-width="1.8" fill="none"/>'
        )
    for curve, col in zip(points, COLORS):
        path = " ".join(f"{px(t):.2f},{py(v):.2f}" for t, v in curve)
        c.data.append(
            f'<polyline points="{path}" fill="none" stroke="{col}" stroke-width="3"/>'
        )
        for t, v in curve:
            if col == YU:
                c.data.append(
                    f'<circle cx="{px(t)}" cy="{py(v)}" r="4" fill="white" stroke="{col}" stroke-width="2.5"/>'
                )
            else:
                c.box(px(t) - 4, py(v) - 4, 8, 8, col)
    c.text(
        x + w / 2,
        y + h + 49,
        "累计训练 GPU 小时 / 种子" if clock else "训练步数",
        15,
        MUTED,
        "middle",
    )


def quality():
    data = rows("curve")
    start = float(data[0]["joint"])
    gate = start + PRIMARY / 100
    c = Chart(
        1100,
        "长回答 GRPO   /   达到共同质量门槛要用多少 GPU 小时",
        "Qwen2.5-7B-Instruct    ·    6 × L40S    ·    3 个配对种子，每组 200 步    ·    每 20 步在同一推理环境评估",
    )
    c.key(890, 48, TUNED, "原生 veRL")
    c.key(1040, 48, YU, "Yu Pipeline")
    c.box(30, 108, 1180, 340, r=16)
    for i, clock in enumerate((False, True)):
        plot(
            c,
            104 + i * 584,
            190,
            467,
            183,
            "留出集联合成功率与" + ("训练成本" if clock else "更新步数"),
            series(data, "joint", clock),
            clock,
            gate,
        )
    c.box(30, 465, 1180, 338, r=16)
    c.text(
        60,
        508,
        f"逐种子达标成本    /    联合成功率 ≥ {gate:.2%}，连续两次通过",
        22,
        bold=True,
    )
    tab = [r for r in rows("costs") if int(r["gain_pp"]) == PRIMARY]
    for x, key in [
        (68, "种子"),
        (279, "veRL 步数"),
        (460, "Yu 步数"),
        (650, "veRL 卡时"),
        (827, "Yu 卡时"),
        (988, "节省卡时"),
        (1155, "降幅"),
    ]:
        c.text(x, 551, key, 16, MUTED, "start" if x == 68 else "end")
    for j, r in enumerate(tab):
        y = 589 + j * 42
        if r["seed"] == "all":
            c.box(51, y - 29, 1133, 38, "#E3F5F1", 6)
        else:
            c.box(64, y - 26, 1100, 1, FAINT)
        c.text(68, y, r["seed"] if r["seed"] != "all" else "合计", 18, bold=True)
        for x, k in [
            (279, "verl_step"),
            (460, "yu_step"),
            (650, "verl_h"),
            (827, "yu_h"),
            (988, "saved_h"),
            (1155, "saving"),
        ]:
            v = r[k]
            if k.endswith("step"):
                label = v or ("—" if r["seed"] == "all" else "未达标")
            elif not v:
                label = "—"
            else:
                label = f"{float(v):.1%}" if k == "saving" else f"{float(v):.2f}"
            c.text(
                x,
                y,
                label,
                18,
                TUNED if k.startswith("verl") else YU if k.startswith("yu") else INK,
                "end",
                True,
            )
    c.text(
        65,
        774,
        "还须满足调用精确率相对初始下降 ≤ 2 个百分点，均长 ≥ 512 token。取第二次通过时的累计训练成本。",
        16,
        MUTED,
    )
    c.box(30, 820, 1180, 250, r=16)
    c.text(60, 864, "第 200 步的留出集表现", 22, bold=True)
    for j, (k, label) in enumerate(
        [
            ("joint", "联合成功率"),
            ("call", "调用完全匹配率"),
            ("facts", "历史核验通过率"),
            ("format", "篇幅与结构通过率"),
        ]
    ):
        x = 65 + 286 * j
        c.text(x, 903, label, 17, MUTED)
        vals = [
            avg([r for r in data if r["arm"] == a and int(r["step"]) == 200], k)
            for a in ARMS
        ]
        for i, v in enumerate(vals):
            c.text(
                x,
                944 + 37 * i,
                ("veRL   " if not i else "Yu       ") + f"{v:.2%}",
                21,
                COLORS[i],
                bold=True,
            )
    c.text(
        65,
        1033,
        "曲线取三个种子的均值。橙色虚线为联合成功率门槛，逐种子分别判定。联合指标不涵盖全文事实核查。",
        16,
        MUTED,
    )
    save(c, "quality")


def speed():
    train = rows("windows")
    jobs = rows("pooled")
    c = Chart(
        922,
        "长回答 GRPO    /    吞吐与有效采样",
        "同一批 192 个训练前缀，每题采样 4 次，每步 24 题。每种框架合计 600 步，保留首步。",
    )
    c.key(890, 48, TUNED, "原生 veRL")
    c.key(1040, 48, YU, "Yu Pipeline")
    c.box(30, 108, 1180, 286, r=16)
    for j, (k, label) in enumerate(
        [
            ("tok_s", "回答 token/s"),
            ("p95", "P95 步耗时，秒"),
            ("effective_s", "每秒有效组"),
            ("gpu_h", "训练 GPU 小时"),
        ]
    ):
        x = 63 + 286 * j
        c.text(x, 156, label, 19, bold=True)
        values = [float(a[k]) for a in jobs]
        for i, v in enumerate(values):
            y = 201 + i * 76
            c.text(
                x,
                y,
                f"{v:,.3f}" if k == "effective_s" else f"{v:,.2f}",
                22,
                COLORS[i],
                bold=True,
            )
            c.box(x, y + 12, 225 * v / max(values), 13, COLORS[i], 5)
        c.text(x, 356, f"Yu / veRL    {values[1] / values[0]:.2f}×", 17, MUTED)
    c.box(30, 413, 1180, 351, r=16)
    for j, (key, label) in enumerate(
        [
            ("effective", "训练奖励有差异的题组占比"),
            ("joint_mixed", "严格联合成败有差异的题组占比"),
        ]
    ):
        plot(c, 104 + j * 584, 492, 467, 190, label, series(train, key, train=True))
    c.box(30, 780, 1180, 111, r=16)
    c.text(
        60,
        822,
        "每个点覆盖此前 20 步，三个种子等权。训练奖励对正确调用、历史核验和报告结构分别给分。",
        18,
        bold=True,
    )
    c.text(
        60,
        859,
        "同一题的四答中至少有两个不同分数，才有非零组内优势。严格联合成功要求所有检查同时通过。",
        17,
        MUTED,
    )
    save(c, "comparison")


def frontier():
    data = rows("absolute_targets")
    c = Chart(
        1036,
        "质量门槛越高，达标成本是多少",
        "补充分析    /    三个种子合计训练 GPU 小时    /    同一批留出样本，每 20 步评估一次，连续两次通过",
    )
    c.key(891, 48, TUNED, "原生 veRL")
    c.key(1040, 48, YU, "Yu Pipeline")
    c.box(30, 108, 1180, 588, r=16)
    for x, title in [
        (63, "联合成功率"),
        (236, "完成三个种子所需的 GPU 小时"),
        (904, "节省 GPU 小时"),
        (1099, "降幅"),
    ]:
        c.text(x, 153, title, 17, MUTED)
    paired = {int(r["joint_pct"]): r for r in data if r["seed"] == "all"}
    unit = 507 / max(
        [1] + [float(r[a + "_gpu_h"]) for r in paired.values() for a in ARMS]
    )
    for j, k in enumerate(range(10, 71, 10)):
        y = 172 + j * 66
        if k == 70:
            c.box(48, y, 1144, 64, "#E3F5F1", 7)
        else:
            c.box(60, y, 1118, 1, FAINT)
        c.text(68, y + 39, f"{k}%", 20, INK, bold=True)
        if k not in paired:
            c.text(236, y + 39, "部分作业未确认达标", 17, MUTED)
            continue
        r = paired[k]
        for i, a in enumerate(ARMS):
            v = float(r[a + "_gpu_h"])
            w = unit * v
            c.box(236, y + 11 + 24 * i, w, 16, COLORS[i], 3)
            c.text(248 + w, y + 25 + 24 * i, f"{v:.2f}", 16, INK)
        c.text(1019, y + 39, f"{float(r['saved_h']):.2f}", 19, INK, "end", True)
        c.text(1162, y + 39, f"{float(r['saving']):.2%}", 19, YU, "end", True)
    c.text(
        62,
        670,
        "只有两边三个种子全部确认达标，才合计节省。调用精确率与平均回答长度仍须通过原检查。",
        17,
        MUTED,
    )
    c.box(30, 712, 1180, 295, r=16)
    c.text(62, 758, "哪些门槛可以稳定达到", 22, bold=True)
    c.text(
        62, 793, "按每个种子分别统计两次连续通过。右侧数字表示通过的种子数。", 17, MUTED
    )
    for j, k in enumerate((60, 65, 70, 75, 80, 85)):
        x = 208 + 156 * j
        c.text(x + 47, 832, f"{k}%", 17, INK, "middle", True)
        for i, arm in enumerate(ARMS):
            y = 851 + i * 64
            if j == 0:
                c.text(62, y + 25, ("veRL", "Yu")[i], 19, COLORS[i], bold=True)
            vals = [
                v[arm + "_step"]
                for v in data
                if v["seed"] != "all" and int(v["joint_pct"]) == k
            ]
            for m, p in enumerate(vals):
                c.box(x + 22 * m, y + 6, 18, 20, COLORS[i] if p else FAINT, 3)
            c.text(x + 76, y + 24, f"{sum(map(bool, vals))}/3", 17, INK)
    c.text(
        62,
        981,
        "按种子 271000、271041、271097 从左至右排列。灰色表示 200 步内未确认达标。",
        16,
        MUTED,
    )
    save(c, "frontier")


if __name__ == "__main__":
    quality()
    speed()
    frontier()
