"""Draw P2-10 joint success and count accuracy at every held-out evaluation.

Run python3 -m experiments.p210_curve_chart after the portable verification.
"""

from math import ceil, floor
from xml.etree import ElementTree

from experiments.p2_chart import FAINT, INK, MUTED, TUNED, YU, Chart
from experiments.p26_stats import group
from experiments.p27_task import SEEDS, STEPS
from experiments.p28_plan import CHECKS
from experiments.p210_metrics import BUCKETS, _endpoints, by_count
from experiments.p210_plan import OUT, rows
from experiments.p210_verify import verify_files

SERIES = (("verl", "原生 veRL", TUNED), ("yu", "Yu", YU))


def summarize(records):
    """Check complete matched cases, then use the same buckets as the endpoint."""
    _endpoints(records)
    assert all(
        r["mode"] == ("primary" if int(r["step"]) == STEPS else "curve")
        and int(r["pass"]) == 1
        for r in records
    )
    stats = {}
    for (step,), block in group(records, "step").items():
        for r in by_count(block):
            stats[int(step), r["arm"], str(r["seed"]), r["turns"]] = r
    for b, size in zip(("all", *BUCKETS), (770, 60, 513, 131, 66)):
        for k in CHECKS:
            for arm, _, _ in SERIES:
                pooled = stats[k, arm, "all", b]
                assert pooled["n"] == size * len(SEEDS)
                for key in ("n", "joint", "correct"):
                    assert pooled[key] == sum(
                        stats[k, arm, str(s), b][key] for s in SEEDS
                    )
    return stats


def marker(c, arm, x, y, color, last=False):
    if arm == "verl":
        radius = 8 if last else 5
        c.data.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="white" '
            f'stroke="{color}" stroke-width="2.5"/>'
        )
    else:
        radius = 5 if last else 3.5
        c.box(x - radius, y - radius, 2 * radius, 2 * radius, color, 1)


def line(c, arm, color, coords):
    points = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
    dash = ' stroke-dasharray="8 5"' if arm == "verl" else ""
    c.data.append(
        f'<polyline points="{points}" fill="none" stroke="{color}" '
        f'stroke-linejoin="round" stroke-width="3"{dash}/>'
    )


def legend(c, x, y):
    for j, (arm, label, color) in enumerate(SERIES):
        left = x + 155 * j
        line(c, arm, color, [(left, y), (left + 42, y)])
        marker(c, arm, left + 21, y, color)
        c.text(left + 53, y + 6, label, 17, color, bold=True)


def plot(c, stats, bucket, x, y, width, height):
    field = "joint" if bucket == "all" else "correct"
    rates = {}
    for arm, _, _ in SERIES:
        for k in CHECKS:
            r = stats[k, arm, "all", bucket]
            rates[arm, k] = 100 * r[field] / r["n"]
    # Keep a common 0–100% scale across the four count panels.
    low, high, spacing = 0, 100, 25
    if field == "joint":
        low = max(0, floor((min(rates.values()) - 2) / 10) * 10)
        high = min(100, ceil((max(rates.values()) + 2) / 10) * 10)
        spacing = 10 if high - low <= 60 else 20

    def xx(step):
        return x + width * (step - CHECKS[0]) / (STEPS - CHECKS[0])

    def yy(rate):
        return y + height * (high - rate) / (high - low)

    for tick in range(low, high + 1, spacing):
        c.box(x, yy(tick), width, 1, FAINT)
        c.text(x - 12, yy(tick) + 5, f"{tick}%", 15, MUTED, "end")
    for k in CHECKS:
        col = INK if k == STEPS else MUTED
        c.text(xx(k), y + height + 30, k, 16, col, "middle", k == STEPS)
    c.box(xx(STEPS), y, 1.5, height, "#B5C4CC")
    for arm, _, color in SERIES:
        line(c, arm, color, [(xx(k), yy(rates[arm, k])) for k in CHECKS])
    for arm, _, color in SERIES:
        for k in CHECKS:
            marker(c, arm, xx(k), yy(rates[arm, k]), color, k == STEPS)


def joint_panel(c, stats):
    c.box(30, 110, 1180, 384, r=16)
    c.text(58, 152, "联合成功率", 22, bold=True)
    c.text(214, 151, "须同时满足精确调用、历史核对和格式要求", 17, MUTED)
    plot(c, stats, "all", 110, 198, 560, 209)
    c.text(390, 473, "训练步数", 16, MUTED, "middle")
    c.box(711, 183, 1, 280, FAINT)
    c.text(741, 205, "第 200 步联合成功数", 20, bold=True)
    c.text(741, 249, "训练种子", 17, MUTED)
    c.text(944, 249, "原生 veRL", 17, TUNED, "end", True)
    c.text(1037, 249, "Yu", 17, YU, "end", True)
    c.text(1177, 249, "差值（条）", 17, MUTED, "end")
    for i, seed in enumerate((*map(str, SEEDS), "all")):
        yy = 291 + 41 * i
        combined = seed == "all"
        c.box(741, yy - 27, 430, 1, FAINT)
        c.text(741, yy, "合计" if combined else seed, 18, bold=combined)
        a, b = [stats[STEPS, arm, seed, "all"]["joint"] for arm, _, _ in SERIES]
        for x, label, col in (
            (944, f"{a:,}", TUNED),
            (1037, f"{b:,}", YU),
            (1171, f"{b - a:+,}", INK),
        ):
            c.text(x, yy, label, 18, col, "end", combined)
    n = stats[STEPS, "yu", "all", "all"]["n"]
    c.box(731, 431, 453, 42, "#F1F6F8", 7)
    c.text(741, 459, "成功率", 17, MUTED)
    c.text(944, 459, f"{a / n:.2%}", 19, TUNED, "end", True)
    c.text(1037, 459, f"{b / n:.2%}", 19, YU, "end", True)
    c.text(1171, 459, f"{100 * (b - a) / n:+.2f} 个百分点", 15, INK, "end", True)


def count_panel(c, stats, index, bucket):
    left = 30 + 598 * (index % 2)
    top = 570 + 360 * (index // 2)
    c.box(left, top, 582, 344, r=16)
    n = stats[STEPS, "yu", "all", bucket]["n"]
    label = "至少 4 条" if bucket == "4+" else f"{bucket} 条"
    c.text(left + 27, top + 41, f"{label}用户消息", 20, bold=True)
    c.text(left + 554, top + 40, f"每点每个框架 {n:,} 次预测", 16, MUTED, "end")
    plot(c, stats, bucket, left + 84, top + 73, 453, 171)
    c.box(left + 17, top + 291, 548, 40, "#F1F6F8", 7)
    c.text(left + 30, top + 318, "第 200 步", 16, MUTED)
    for j, (arm, _, color) in enumerate(SERIES):
        val = stats[STEPS, arm, "all", bucket]["correct"]
        x = left + 143 + j * 220
        marker(c, arm, x, top + 311, color)
        c.text(
            x + 14, top + 318, f"{val:,} / {n:,}   {val / n:.2%}", 17, color, bold=True
        )


def chart(records):
    stats = summarize(records)
    c = Chart(
        1384,
        "P2-10    /    联合成功与用户消息计数",
        "6 × L40S    ·    Qwen2.5-7B-Instruct    ·    每个框架 3 个种子，每个种子在同一组 770 条留出题上评测",
    )
    legend(c, 915, 39)
    joint_panel(c, stats)
    c.text(48, 544, "计数准确率", 22, bold=True)
    c.text(204, 543, "按真实用户消息条数分组，横轴为训练步数", 17, MUTED)
    legend(c, 915, 536)
    for i, b in enumerate(BUCKETS):
        count_panel(c, stats, i, b)
    c.text(
        48,
        1324,
        "各点合并 3 个种子的首次评测，差值为 Yu 减去原生 veRL。计数准确率只检查用户消息条数。",
        17,
        MUTED,
    )
    c.text(
        48,
        1356,
        "预定终点为第 200 步。中途检查点只用于观察收敛趋势，质量判定另需检验联合成功率和精确调用率的配对区间。",
        17,
        MUTED,
    )
    svg = "\n".join(c.data + ["</g></svg>", ""])
    ElementTree.fromstring(svg)
    return svg


if __name__ == "__main__":
    assert __debug__
    verify_files(OUT)
    target = OUT.parent / "convergence.svg"
    target.write_text(chart(rows("eval")), encoding="utf-8")
    print(target)
