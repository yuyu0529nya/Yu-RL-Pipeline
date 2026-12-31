"""Plot the seven locked P2-11 checkpoints using only anonymous quality tables.

Run python3 -m experiments.p211_chart after verifying the full report.
Rendering from in-memory tables never writes a file.
"""

import csv
import math
from xml.etree import ElementTree

from experiments.p2_chart import FAINT, INK, MUTED, TUNED, YU, Chart
from experiments.p27_task import SEEDS, STEPS
from experiments.p28_plan import CHECKS, MARGIN
from experiments.p211_plan import ARMS, OUT

SERIES = (
    ("verl", "原生 veRL", TUNED, "9 5"),
    ("iid", "Yu 独立采样", "#95508A", "3 5"),
    ("yu", "Yu 分层采样", YU, ""),
)
SIZES = {"1": 60, "4+": 66, "2": 513, "3": 131}
SEED_KEYS = (*map(str, SEEDS), "all")
TABLES = ("count_curve", "prior_changes", "intervals")


def summary(data):
    """Cross-check pooled numerators and paired denominators before plotting."""
    stats = {}
    for r in data["count_curve"]:
        k = int(r["step"]), r["arm"], str(r["seed"]), str(r["turns"])
        assert k not in stats
        stats[k] = tuple(int(r[f]) for f in ("n", "correct", "joint", "call"))
    assert len(stats) == len(CHECKS) * len(ARMS) * len(SEED_KEYS) * 5
    for step in CHECKS:
        for arm in ARMS:
            for b, n in {**SIZES, "all": 770}.items():
                for seed in SEED_KEYS:
                    total, hits, joint, call = stats[step, arm, seed, b]
                    assert total == n * (3 if seed == "all" else 1)
                    assert 0 <= joint <= min(hits, call) <= max(hits, call) <= total
                assert stats[step, arm, "all", b] == tuple(
                    sum(stats[step, arm, str(s), b][i] for s in SEEDS) for i in range(4)
                )
            for seed in SEED_KEYS:
                assert stats[step, arm, seed, "all"] == tuple(
                    sum(stats[step, arm, seed, b][i] for b in SIZES) for i in range(4)
                )
    history = {}
    for r in data["prior_changes"]:
        b = str(r["turns"])
        if (
            r["arm"] != "yu"
            or r["metric"] != "count"
            or r["seed"] != "all"
            or b == "all"
        ):
            continue
        assert b not in history and r["prior_arm"] == "yu"
        n, now, _, _ = stats[STEPS, "yu", "all", b]
        before, gain, loss, both, neither = (
            int(r[f]) for f in ("prior_hits", "gain", "loss", "both", "neither")
        )
        assert (
            min(gain, loss, both, neither) >= 0 and int(r["hits"]) == now == gain + both
        )
        assert (
            int(r["n"]) == n == both + neither + gain + loss and before == both + loss
        )
        history[b] = (before, gain, loss)
    assert set(history) == SIZES.keys()
    intervals = {}
    for r in data["intervals"]:
        if not int(r["primary"]):
            continue
        metric = r["metric"]
        assert (
            metric not in intervals and r["reference"] == "verl" and r["split"] == "all"
        )
        column = {"joint": 2, "call": 3}[metric]
        a, b = (stats[STEPS, arm, "all", "all"][column] for arm in ("verl", "yu"))
        assert (int(r["ref_hits"]), int(r["yu_hits"]), int(r["n"])) == (a, b, 2310)
        lo, hi, pp = (float(r[f]) for f in ("lo", "hi", "pp"))
        assert -100 <= lo <= hi <= 100 and math.isclose(
            pp, 100 * (b - a) / 2310, abs_tol=1e-10
        )
        intervals[metric] = (pp, lo, hi)
    assert set(intervals) == {"joint", "call"}
    return stats, history, intervals


def stroke(c, points, series):
    arm, _, color, dash = series
    coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    pattern = f' stroke-dasharray="{dash}"' if dash else ""
    c.data.append(
        f'<polyline data-arm="{arm}" fill="none" points="{coords}" stroke="{color}" stroke-width="3" stroke-linejoin="round"{pattern}/>'
    )


def marker(c, x, y, series, final=False):
    arm, _, col, _ = series
    r = 6 if final else 4
    if arm == "verl":
        c.data.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r + 2}" stroke="{col}" stroke-width="2.5" fill="white"/>'
        )
    elif arm == "iid":
        c.data.append(
            f'<path d="M{x:.2f} {y - r - 1:.2f}l{r + 1} {r + 1} -{r + 1} {r + 1} -{r + 1} -{r + 1}Z" fill="white" stroke="{col}" stroke-width="2"/>'
        )
    else:
        c.box(x - r + 1, y - r + 1, 2 * r - 2, 2 * r - 2, col, 1)


def legend(c, y):
    for x, s in zip((716, 868, 1046), SERIES):
        stroke(c, [(x, y), (x + 38, y)], s)
        marker(c, x + 19, y, s)
        c.text(x + 47, y + 6, s[1], 17, s[2], bold=True)


def plot(c, stats, bucket, x, y, w, h):
    col = 2 if bucket == "all" else 1
    rates = {}
    for step in CHECKS:
        for arm in ARMS:
            row = stats[step, arm, "all", bucket]
            rates[arm, step] = 100 * row[col] / row[0]
    lo, hi, tick = 0, 100, 25
    if bucket == "all":
        lo = max(0, 10 * math.floor((min(rates.values()) - 2) / 10))
        hi = min(100, 10 * math.ceil((max(rates.values()) + 2) / 10))
        tick = 10 if hi - lo <= 60 else 20

    def xx(step):
        return x + w * (step - CHECKS[0]) / (STEPS - CHECKS[0])

    def yy(rate):
        return y + h * (hi - rate) / (hi - lo)

    for v in range(lo, hi + 1, tick):
        c.box(x, yy(v), w, 1, FAINT)
        c.text(x - 13, yy(v) + 5, f"{v}%", 15, MUTED, "end")
    for k in CHECKS:
        c.text(
            xx(k), y + h + 28, k, 16, INK if k == STEPS else MUTED, "middle", k == STEPS
        )
    c.box(xx(STEPS), y, 1, h, "#A7B8C8")
    for s in SERIES:
        stroke(c, [(xx(k), yy(rates[s[0], k])) for k in CHECKS], s)
    for s in SERIES:
        for k in CHECKS:
            marker(c, xx(k), yy(rates[s[0], k]), s, k == STEPS)


def joint_panel(c, stats, intervals):
    c.box(30, 110, 1180, 446, r=16)
    c.text(58, 153, "联合成功率", 22, bold=True)
    c.text(204, 152, "调用、历史核验和格式均通过", 17, MUTED)
    plot(c, stats, "all", 112, 200, 504, 193)
    c.text(364, 455, "训练步数", 16, MUTED, "middle")
    c.box(652, 143, 1, 303, FAINT)
    c.text(679, 154, "第 200 步联合成功数", 21, bold=True)
    c.text(1181, 154, "每个种子 770 题", 16, MUTED, "end")
    c.text(679, 199, "种子", 16, MUTED)
    cols = (881, 1025, 1176)
    for x, (_, title, col, _) in zip(cols, SERIES):
        c.text(x, 199, title, 17, col, "end", True)
    for j, seed in enumerate(SEED_KEYS):
        y = 242 + j * 44
        c.box(678, y - 29, 504, 1, FAINT)
        c.text(679, y, seed if seed != "all" else "合计", 18, bold=seed == "all")
        for x, (arm, _, color, _) in zip(cols, SERIES):
            hits = stats[STEPS, arm, seed, "all"][2]
            c.text(x, y, f"{hits:,}", 18, color, "end", seed == "all")
    c.box(670, 390, 520, 50, "#EFF5F8", 7)
    c.text(679, 422, "成功率", 17, MUTED)
    for x, (arm, _, color, _) in zip(cols, SERIES):
        c.text(
            x,
            422,
            f"{stats[STEPS, arm, 'all', 'all'][2] / 2310:.2%}",
            20,
            color,
            "end",
            True,
        )
    c.box(53, 476, 1134, 58, "#F0F5FA", 8)
    c.text(72, 512, "分层采样减原生 veRL", 17, INK, bold=True)
    for x, k, label in ((309, "joint", "联合成功"), (731, "call", "精确调用")):
        pp, lo, hi = intervals[k]
        c.text(
            x, 512, f"{label}   {pp:+.2f}   [{lo:+.2f}, {hi:+.2f}]", 18, INK, bold=True
        )


def count_panel(c, stats, history, j, b):
    x = 30 + 598 * (j % 2)
    y = 632 + 400 * (j // 2)
    n = 3 * SIZES[b]
    c.box(x, y, 582, 384, r=16)
    title = "至少 4 条用户消息" if b == "4+" else f"{b} 条用户消息"
    c.text(x + 27, y + 43, title, 21, bold=True)
    c.text(x + 552, y + 42, f"每组每个点 {n:,} 次预测", 16, MUTED, "end")
    plot(c, stats, b, x + 84, y + 76, 451, 151)
    for col, (arm, label, color, _) in enumerate(SERIES):
        center = x + 103 + 188 * col
        c.text(center, y + 287, label, 15, color, "middle", True)
        hits = stats[STEPS, arm, "all", b][1]
        c.text(
            center,
            y + 314,
            f"{hits:,} / {n:,}  {hits / n:.2%}",
            16,
            INK,
            "middle",
            True,
        )
    before, gain, loss = history[b]
    c.box(x + 16, y + 331, 550, 38, "#EFF5F8", 7)
    c.text(
        x + 291,
        y + 356,
        f"P2-10 Yu 重测答对 {before:,} 条    ·    本轮分层采样改对 {gain:,} 条，改错 {loss:,} 条",
        15,
        MUTED,
        "middle",
    )


def chart(data):
    stats, history, intervals = summary(data)
    c = Chart(
        1546,
        "P2-11    /    联合成功与消息计数收敛",
        "Qwen2.5-7B-Instruct    ·    8 × L40S    ·    三组各 3 个种子，按相同顺序训练 200 步，使用相同的 770 条留出题",
    )
    legend(c, 37)
    joint_panel(c, stats, intervals)
    c.text(48, 602, "计数准确率", 22, bold=True)
    c.text(193, 601, "横轴为训练步数。图下数字为第 200 步结果。", 17, MUTED)
    legend(c, 594)
    for j, b in enumerate(SIZES):
        count_panel(c, stats, history, j, b)
    c.text(
        48,
        1459,
        "主对照差值及 95% 配对区间以百分点计。联合成功与精确调用两项区间下界都须严格高于 −2 个百分点。",
        17,
        MUTED,
    )
    c.text(
        48,
        1491,
        "分组依据真实用户消息条数。改对和改错按同一种子、同一题与八卡重测的 P2-10 Yu 终点权重逐条配对。",
        17,
        MUTED,
    )
    c.text(
        48,
        1523,
        "独立采样用于分离采样方式的影响。冷启动复评不扩大样本量，历史权重与中途检查点不参与主判定。",
        17,
        MUTED,
    )
    svg = "\n".join(c.data + ["</g></svg>", ""])
    ElementTree.fromstring(svg)
    return svg


def main():
    assert __debug__ and MARGIN == 2
    data = {}
    for table in TABLES:
        with (OUT / f"{table}.csv").open(encoding="utf-8") as f:
            data[table] = list(csv.DictReader(f))
    target = OUT.parent / "convergence.svg"
    target.write_text(chart(data), encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
