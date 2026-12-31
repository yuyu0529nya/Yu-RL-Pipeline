"""Plot paired online jobs, critical-path time and isolated measurements."""

import statistics as st
from math import ceil, floor

from experiments.p2_chart import BASE, FAINT, INK, MUTED, TRAIN, TUNED, YU, Chart
from experiments.p25_verify import OUT, group, index, read


def save(c, name):
    (OUT / f"{name}.svg").write_text("\n".join(c.data + ["</g></svg>", ""]))


def profile():
    c = Chart(
        854,
        "同一组权重在多请求解码与单请求解码中的表现",
        "Qwen2.5-7B-Instruct    /    6 × L40S    /    BF16    /    左侧为独立投影计时，右侧为真实请求生成探针",
    )
    c.box(30, 106, 620, 470, r=16)
    c.text(58, 149, "门控与上投影", 23, bold=True)
    c.text(615, 148, "中位耗时  ·  微秒", 17, MUTED, "end")
    c.key(61, 189, BASE, "P2-4")
    c.key(181, 189, YU, "新布局")
    c.text(615, 189, "耗时变化", 16, MUTED, "end")
    ops = group([r for r in read("operator_median") if r["kind"] == "gate"], "m")
    for i, m in enumerate(sorted(ops, key=int)):
        a, b = [
            float(next(t["us"] for t in ops[m] if t[k] == v))
            for k, v in (("mode", "control"), ("selected", "1"))
        ]
        y = 210 + 53 * i
        c.text(65, y + 24, f"M={m}", 16, INK, bold=True)
        for j, (v, col) in enumerate(((a, BASE), (b, YU))):
            c.box(126, y + 19 * j, v * 0.83, 14, col, 3)
            c.text(134 + v * 0.83, y + 13 + 19 * j, f"{v:.2f}", 15, MUTED)
        c.text(
            617, y + 23, f"{b / a - 1:+.1%}", 18, YU if b < a else TRAIN, "end", True
        )
    c.text(60, 550, "M=12 仅做微测。线上捕获 1、2、4、8、16 行的图。", 16, MUTED)
    c.box(666, 106, 544, 470, r=16)
    c.text(696, 149, "主干解码", 23, bold=True)
    c.text(1178, 148, "每次调用均值  ·  毫秒", 17, MUTED, "end")
    ds = index(read("decode"), "phase", "mode")
    for i, (key, title) in enumerate((("multi", "多请求"), ("one", "单请求"))):
        a, b = [
            st.mean(float(t["decoder"]) for t in ds[key, mode])
            for mode in ("base", "tile")
        ]
        y = 202 + 153 * i
        n = len(ds[key, "base"])
        c.text(696, y, f"{title}    每版 {n:,} 次", 18, INK, bold=True)
        c.text(1177, y, f"{b / a - 1:+.2%}", 20, YU if b < a else TRAIN, "end", True)
        for j, (v, col) in enumerate(((a, BASE), (b, YU))):
            c.box(696, y + 20 + 36 * j, v * 18.5, 23, col, 4)
            c.text(707 + v * 18.5, y + 38 + 36 * j, f"{v:.3f}", 17, INK)
    c.text(696, 502, "取第 13、16 步最慢卡的请求，每版各 3 路。", 16, MUTED)
    c.text(696, 534, "按引擎返回的请求数分组，剔除预热与分析区间。", 16, MUTED)
    c.box(30, 595, 1180, 227, r=16)
    c.text(59, 638, "拆分一题四答后，完整 LoRA 梯度有多少元素不一致？", 23, bold=True)
    rows = group(read("gradients"), "tag")
    n = sum(int(t["params"]) for t in rows["grad4"])
    for j, (key, label) in enumerate(
        (
            ("grad2", "只恢复题组行序"),
            ("grad3", "对齐算子形状和掩码"),
            ("grad4", "再恢复权重梯度归约精度"),
        )
    ):
        v = sum(int(t["ordered_mismatch"]) for t in rows[key])
        x = 61 + 383 * j
        c.text(x, 683, label, 18, MUTED)
        c.text(x, 727, f"{v:,}", 31, TRAIN if v else YU, bold=True)
        c.text(x + 302, 726, f"{v / n:.2%}", 20, MUTED, "end")
        c.box(x, 743, 303, 7, FAINT, 3)
        c.box(x, 743, 303 * v / n, 7, TRAIN, 3)
    c.text(
        60,
        793,
        f"每版独立检查 4 个真实题组，共 {n:,} 个元素。在线训练另逐步核对梯度范数和权重文件。",
        17,
        MUTED,
    )
    save(c, "profile")


def comparison():
    runs = {r["name"]: r for r in read("training")}
    pairs = {(r["reference"], r["trial"]): r for r in read("paired")}
    steps = group(read("steps"), "arm")
    c = Chart(
        942,
        "小批量 GEMM 与四卡协作对在线训练的影响",
        "6 × L40S    /    Qwen2.5-7B-Instruct    /    回答上限 2,048    /    每步 24 题 × 4 答    /    每次独立启动 24 步",
    )
    c.box(30, 106, 1180, 318, r=16)
    c.text(60, 148, "首轮消融", 23, bold=True)
    c.text(
        1170,
        148,
        "吞吐按实际生成的回答 token 计，训练循环包含生成到权重发布",
        17,
        MUTED,
        "end",
    )
    cols = [60, 459, 704, 946, 1164]
    for j, label in enumerate(
        (
            "六卡在线配置",
            "生成 token/s",
            "端到端 token/s",
            "平均反传等待 / 秒",
            "P95 步耗时 / 秒",
        )
    ):
        c.text(cols[j], 198, label, 18, MUTED, "end" if j else "start")
    for i, (name, label) in enumerate(
        (
            ("base", "P2-4 基线"),
            ("tile", "只改 GEMM"),
            ("tail", "只改调度"),
            ("both", "P2-5 组合版"),
        )
    ):
        r = runs[name]
        y = 249 + 48 * i
        if i == 3:
            c.box(46, y - 32, 1147, 43, "#E4F5F1", 6)
        else:
            c.box(56, y - 34, 1121, 1, FAINT)
        for j, v in enumerate(
            [label]
            + [
                f"{float(r[k]):.2f}"
                for k in ("gen_tokens_s", "tokens_s", "wait_s", "p95")
            ]
        ):
            c.text(
                cols[j],
                y,
                v,
                20,
                YU if i == 3 else INK,
                "end" if j else "start",
                i == 3,
            )
    c.box(30, 440, 1180, 305, r=16)
    c.text(60, 480, "每步比 P2-4 节省多少秒", 23, bold=True)
    c.key(744, 479, TUNED, "首轮")
    c.key(854, 479, YU, "反序复测")

    series = []
    for suffix in ("", "_b"):
        series.append(
            [
                float(a["seconds"]) - float(b["seconds"])
                for a, b in zip(
                    steps["base" + suffix], steps["both" + suffix], strict=True
                )
            ]
        )
    lo = min(0, floor(min(map(min, series))))
    if lo < 0:
        c.key(1010, 479, TRAIN, "变慢")
    hi = ceil(max(map(max, series)))
    unit = 166 / (hi - lo)
    zero = 525 + hi * unit
    for t in range(lo, hi + 1):
        if t % 2 and t not in (hi, lo):
            continue
        y = zero - unit * t
        c.text(78, y + 5, t, 14, MUTED, "end")
        c.box(90, y, 1085, 1, BASE if t == 0 else FAINT)
    for i in range(24):
        x = 112 + 45 * i
        for j, col in enumerate((TUNED, YU)):
            d = series[j][i]
            c.box(
                x - 15 + j * 16,
                zero - max(d, 0) * unit,
                14,
                abs(d) * unit,
                col if d >= 0 else TRAIN,
                2,
            )
        c.text(x, 721, i + 1, 15, MUTED, "middle")
    c.box(30, 762, 1180, 143, r=16)
    for j, (suffix, label) in enumerate((("", "首轮"), ("_b", "反序复测"))):
        r = pairs["base" + suffix, "both" + suffix]
        x = 60 + j * 580
        c.text(x, 800, label, 19, INK, bold=True)
        c.text(x + 515, 800, f"{r['faster']} / 24 步更快", 18, MUTED, "end")
        c.text(
            x, 846, f"端到端吞吐 {float(r['throughput']) - 1:+.2%}", 23, YU, bold=True
        )
        c.text(
            x + 515, 846, f"P95 {-float(r['p95_reduction']):+.2%}", 23, YU, "end", True
        )
    c.text(
        61,
        884,
        "两轮使用同一种子和相同题序。P95 取每次 24 步升序第 23 个观测。",
        16,
        MUTED,
    )
    save(c, "comparison")


def timeline():
    steps = group(read("steps"), "arm")
    tasks = index(read("timeline"), "arm", "step")
    pivot = sorted(steps["base"], key=lambda r: float(r["seconds"]))[22]["step"]
    timing = {
        n: next(r for r in rows if r["step"] == pivot) for n, rows in steps.items()
    }
    c = Chart(
        854,
        f"基线 P95 所在的第 {pivot} 步，六张卡分别在做什么",
        "首轮同一步对齐    /    横轴为从本步启动算起的秒数    /    R0 至 R5 是逻辑进程编号",
    )
    c.key(65, 135, TUNED, "生成")
    c.key(190, 135, BASE, "单卡整组反传")
    c.key(393, 135, YU, "四卡拆分反传")
    c.key(601, 135, TRAIN, "生成结束")
    c.text(1180, 135, "空白区间未执行图中两类任务", 16, MUTED, "end")
    scale = ceil(max(float(timing[n]["seconds"]) for n in ("base", "both")) / 5) * 5

    def x(t):
        return 128 + 1032 * float(t) / scale

    for j, (name, label) in enumerate((("base", "P2-4 基线"), ("both", "P2-5 组合版"))):
        y = 157 + 314 * j
        c.box(30, y, 1180, 297, r=16)
        s = timing[name]
        c.text(60, y + 40, label, 22, INK, bold=True)
        desc = f"生成 {float(s['gen']):.2f} 秒     反传等待 {float(s['tail']):.2f} 秒     整步 {float(s['seconds']):.2f} 秒"
        c.text(1164, y + 40, desc, 19, INK, "end", True)
        for tick in range(0, scale + 1, 5):
            c.box(x(tick), y + 60, 1, 189, FAINT)
            c.text(x(tick), y + 273, tick, 15, MUTED, "middle")
        for rank in range(6):
            c.text(68, y + 83 + 31 * rank, f"R{rank}", 16, MUTED)
        for row in tasks[name, pivot]:
            color = {"generate": TUNED, "dense": BASE, "split": YU}[row["task"]]
            c.box(
                x(row["start"]),
                y + 67 + int(row["rank"]) * 31,
                x(row["end"]) - x(row["start"]),
                20,
                color,
                3,
            )
        c.box(x(s["gen"]) - 1, y + 60, 2, 189, TRAIN)
    c.text(
        59,
        816,
        "条形表示生成进程和反传任务的墙钟区间。整步还含归约与权重发布，图中未单独绘制。",
        17,
        MUTED,
    )
    save(c, "timeline")


if __name__ == "__main__":
    profile()
    comparison()
    timeline()
