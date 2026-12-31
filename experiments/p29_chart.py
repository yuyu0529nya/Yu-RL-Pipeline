"""Cost, quality and single-change ablations using the same CSVs as the verifier."""

from math import ceil, floor

from experiments.p2_chart import FAINT, INK, MUTED, TRAIN, TUNED, YU, Chart
from experiments.p27_task import SEEDS, read
from experiments.p29_export import OUT, rows
from experiments.p29_metrics import ARMS

NAMES = {
    "verl": "原生 veRL",
    "yu": "Yu 主方案",
    "data": "恢复旧数据",
    "lr": "固定学习率",
    "stock": "原生采样器",
}


def save(c, name):
    (OUT / f"{name}.svg").write_text("\n".join(c.data + ["</g></svg>", ""]))


def plot(c, x, key, label):
    z = [r for r in rows("curve") if r["split"] == r["seed"] == "all"]
    c.text(x - 20, 153, label, 20, bold=True)

    def xy(k, v):
        return x + (k - 40) * 2.88, 420 - (v - 0.24) * 360

    for v in [0.3, 0.45, 0.6, 0.75, 0.9]:
        _, y = xy(40, v)
        c.box(x, y, 460, 1, FAINT)
        c.text(x - 12, y + 6, f"{v:.0%}", 15, MUTED, "end")
    for k in (40, 80, 120, 160, 200):
        c.text(xy(k, 0)[0], 432, k, 15, MUTED, "middle")
    for arm, col in [("verl", TUNED), ("yu", YU)]:
        points = [xy(int(r["step"]), float(r[key])) for r in z if r["arm"] == arm]
        coords = " ".join(f"{a:.1f},{b:.1f}" for a, b in points)
        c.data.append(
            f'<polyline fill="none" stroke="{col}" stroke-width="3" points="{coords}"/>'
        )
        for a, b in points:
            c.data.append(
                f'<circle cx="{a}" cy="{b}" r="4" fill="white" stroke="{col}" stroke-width="2.5"/>'
            )


def main():
    decision = read(OUT / "verdict.json")
    c = Chart(
        1080,
        "P2-9    /    训练省下一半，终点质量过关了吗？",
        "6 × L40S    ·    Qwen2.5-7B-Instruct    ·    每组 3 个训练种子 × 200 步    ·    770 个留出前缀",
    )
    c.key(910, 48, TUNED, "原生 veRL")
    c.key(1062, 48, YU, "Yu 主方案")
    for x, key, label in [
        (100, "joint", "联合成功率  /  训练步数"),
        (695, "call", "调用精确匹配率  /  训练步数"),
    ]:
        c.box(x - 70, 110, 580, 344, r=17)
        plot(c, x, key, label)
    c.box(30, 470, 1175, 306, r=17)
    c.text(
        60,
        510,
        "终点差值与 95% 配对区间    /    Yu 减 veRL，单位为百分点",
        21,
        bold=True,
    )
    c.text(1168, 510, "橙色虚线为 −2 非劣界值", 16, TRAIN, "end")
    data = [
        r for r in rows("intervals") if r["split"] == "all" and r["reference"] == "verl"
    ]
    low = min(-4, floor(min(float(r["lo"]) for r in data)) - 1)
    high = max(4, ceil(max(float(r["hi"]) for r in data)) + 1)

    def xx(v):
        return 300 + 560 * (v - low) / (high - low)

    for v in (low, 0, high):
        c.box(xx(v), 562, 1, 150, FAINT)
        c.text(xx(v), 552, str(v), 15, MUTED, "middle")
    c.data.append(
        f'<path d="M{xx(-2)} 562 v150" stroke="{TRAIN}" stroke-width="2" stroke-dasharray="6 5"/>'
    )
    for i, r in enumerate(data):
        y = 580 + i * 54
        c.text(
            60,
            y + 6,
            {"joint": "联合成功", "call": "精确调用", "count": "用户计数（诊断）"}[
                r["metric"]
            ],
            19,
            bold=True,
        )
        lo, m, hi = [float(r[k]) for k in ("lo", "pp", "hi")]
        col = MUTED if r["metric"] == "count" else YU if lo > -2 else TRAIN
        c.box(xx(lo), y - 2, xx(hi) - xx(lo), 4, col)
        for v in [lo, hi]:
            c.box(xx(v) - 1, y - 6, 2, 12, col)
        c.data.append(f'<circle cx="{xx(m)}" cy="{y}" r="6" fill="{col}"/>')
        c.text(
            1172, y + 6, f"{m:+.2f}    [ {lo:+.2f}, {hi:+.2f} ]", 20, col, "end", True
        )
    c.text(
        60,
        749,
        "联合成功和精确调用两项区间下界均须高于 −2。按三个配对种子和 19 个任务交叉重采样 20,000 次。",
        17,
        MUTED,
    )
    c.box(30, 792, 1175, 253, r=17)
    c.text(60, 831, "三个种子累计 GPU 小时", 21, bold=True)
    b = [r for r in rows("cost") if r["reference"] == "verl" and r["seed"] == "all"]
    for i, r in enumerate(b):
        c.text(60, 890 + 70 * i, ["训练循环", "含启动和保存"][i], 18, bold=True)
        for j, (key, col) in enumerate([("ref_gpu_h", TUNED), ("yu_gpu_h", YU)]):
            v = float(r[key])
            y = 868 + 70 * i + 23 * j
            c.box(250, y, 7 * v, 16, col, 3)
            c.text(262 + 7 * v, y + 14, f"{v:.2f}", 17, col)
        c.text(
            1168,
            895 + 70 * i,
            f"少用 {float(r['saved_h']):.2f} 小时    /    {float(r['fraction']):.2%}",
            19,
            INK,
            "end",
            True,
        )
    status = "通过" if decision["passed"] else "未通过"
    c.text(60, 1017, f"综合验收{status}。训练成本不含独立评测与消融作业。", 17, MUTED)
    save(c, "comparison")


def ablation():
    c = Chart(
        1020,
        "P2-9    /    单独改变训练数据、学习率和采样器",
        "五组均为三种子各 200 步。每组原题 2,310 次预测，消息拆分测试 2,244 对。",
    )
    c.box(30, 110, 1180, 350, r=16)
    c.text(60, 150, "同一组留出题上的第 200 步结果", 21, bold=True)
    fields = ["联合成功", "调用精确匹配", "用户计数", "两题都数对", "GPU 小时"]
    for j, field in enumerate(fields):
        c.text(414 + 185 * j, 198, field, 17, MUTED, "end")
    scores = {
        r["arm"]: r
        for r in rows("curve")
        if r["step"] == "200" and r["seed"] == r["split"] == "all"
    }
    stress = {r["arm"]: r for r in rows("stress_summary") if r["seed"] == "all"}
    cost = {r["arm"]: float(r["gpu_h"]) for r in rows("full_jobs")}
    for i, a in enumerate(ARMS):
        y = 239 + 48 * i
        col = TUNED if a == "verl" else YU if a == "yu" else INK
        if a == "yu":
            c.box(46, y - 30, 1144, 44, "#E5F5F1", 8)
        c.text(60, y, NAMES[a], 18, col, bold=True)
        for j, v in enumerate(
            [
                *[float(scores[a][k]) for k in ["joint", "call", "count"]],
                float(stress[a]["both_rate"]),
                cost[a],
            ]
        ):
            c.text(
                414 + j * 185,
                y,
                f"{v:.2%}" if j < 4 else f"{v:.2f}",
                19,
                col,
                "end",
                True,
            )
    c.box(30, 480, 1180, 257, r=16)
    c.text(60, 522, "原题与拆分题分别数对的比例", 21, bold=True)
    c.key(920, 519, TUNED, "原题")
    c.key(1050, 519, YU, "拆分题")
    for i, a in enumerate(ARMS):
        x = 80 + i * 230
        c.text(x + 74, 708, NAMES[a], 17, INK, "middle", True)
        for j, (k, col) in enumerate([("original", TUNED), ("changed", YU)]):
            v = float(stress[a][k])
            h = 134 * v
            c.box(x + 80 * j, 674 - h, 68, h, col, 5)
            c.text(x + 34 + 80 * j, 664 - h, f"{v:.1%}", 16, col, "middle", True)
    c.box(30, 757, 1180, 225, r=16)
    c.text(60, 797, "主对照的联合成功条数    /    每种子 770 条", 21, bold=True)
    for i, s in enumerate(SEEDS):
        r = next(
            t
            for t in rows("paired_seeds")
            if t["seed"] == str(s)
            and t["split"] == "all"
            and t["metric"] == "joint"
            and t["reference"] == "verl"
        )
        x = 65 + i * 385
        c.text(x, 845, f"种子 {s}", 17, MUTED)
        v, y = int(r["ref_hits"]), int(r["yu_hits"])
        c.text(
            x,
            895,
            f"{v}  →  {y}      ({y - v:+d})",
            25,
            YU if y >= v else TRAIN,
            bold=True,
        )
    c.text(
        60,
        950,
        "单因素对照只用于解释差异。变更数据时同时改变前缀多样性和消息拆分，两者贡献尚未分开。",
        17,
        MUTED,
    )
    save(c, "ablation")


if __name__ == "__main__":
    main()
    ablation()
