"""Draw the paired 2048 timings from verified CSVs."""

import statistics as st

from experiments.p2_chart import BASE, FAINT, INK, MUTED, TRAIN, YU, Chart
from experiments.p23_verify import OUT, group, read


def save(chart, name):
    (OUT / f"{name}.svg").write_text("\n".join(chart.data + ["</g></svg>", ""]))


def comparison():
    runs = {r["name"]: r for r in read("training")}
    steps = group(read("steps"), "arm")
    pairs = {r["trial"]: r for r in read("paired")}
    chart = Chart(
        960,
        "2,048 token 上限下的在线训练长尾",
        "Qwen2.5-7B-Instruct   /   6 × L40S   /   每次 24 步，固定 576 个题位及 2,304 条请求   /   包含第 1 步",
    )
    chart.box(30, 105, 1180, 315, r=16)
    chart.text(58, 149, "P95 步耗时", 23, bold=True)
    chart.text(247, 149, "越低越好  ·  秒", 17, MUTED)
    chart.key(535, 148, BASE, "P2-2 基线")
    chart.key(700, 148, YU, "本次优化")
    chart.key(864, 148, TRAIN, "目标 52.47 秒")
    for i in range(7):
        chart.box(240 + i * 12 * 10, 197, 1, 202, FAINT)
        chart.text(240 + i * 120, 186, i * 10, 16, MUTED, "middle")
    chart.text(1110, 186, "降幅", 16, MUTED, "middle")
    for j, (name, label) in enumerate(
        [("fast", "首轮"), ("fast_b", "反序复测"), ("trim", "仅跳过无效分支")]
    ):
        p = pairs[name]
        y = 205 + 68 * j
        chart.text(60, y + 30, label, 19, INK, bold=True)
        for i, k in enumerate([p["reference"], name]):
            value = float(runs[k]["p95"])
            chart.box(240, y + i * 25, value * 12, 19, BASE if i == 0 else YU, 4)
            if i == 0:
                chart.text(249 + value * 12, y + 16, f"{value:.2f}", 17, INK)
            else:
                chart.text(
                    230 + value * 12, y + 40, f"{value:.2f}", 16, "white", "end", True
                )
        chart.text(
            1110, y + 29, f"{float(p['p95_reduction']):.2%}", 23, YU, "middle", True
        )
    for i in range(20):
        chart.box(240 + 52.47 * 12, 198 + 10 * i, 2, 6, TRAIN)
    chart.box(30, 440, 1180, 425, r=16)
    chart.text(58, 483, "首轮逐步对照", 23, bold=True)
    chart.text(240, 483, "每一对柱子使用相同题目和采样种子", 17, MUTED)
    chart.text(
        1170,
        483,
        f"优化后更快的步数    {pairs['fast']['faster']} / 24",
        18,
        YU,
        "end",
        True,
    )
    for tick in range(0, 61, 15):
        y = 803 - tick * 4.15
        chart.text(95, y + 5, str(tick), 16, MUTED, "end")
        chart.box(108, y, 1058, 1, FAINT)
    chart.text(76, 524, "秒", 15, MUTED)
    for i, (u, v) in enumerate(zip(steps["base"], steps["fast"])):
        x = 131 + i * 44
        for j, r in enumerate([u, v]):
            h = float(r["seconds"]) * 4.15
            chart.box(x - 14 + 15 * j, 803 - h, 13, h, BASE if not j else YU, 2)
        highlight = i + 1 in (13, 16)
        if highlight:
            chart.text(
                x,
                803 - float(u["seconds"]) * 4.15 - 10,
                f"−{float(u['seconds']) - float(v['seconds']):.1f}s",
                15,
                TRAIN,
                "middle",
                True,
            )
        chart.text(
            x, 832, i + 1, 16, TRAIN if highlight else MUTED, "middle", highlight
        )
    chart.text(
        45,
        904,
        "第 13 和 16 步均有有效回答跑满 2,048 token。固定采样、奖励和提前停止规则，比较生成算子变化后的整步耗时。",
        18,
        MUTED,
    )
    chart.text(
        45,
        934,
        "P95 取 24 步中的第二慢步。反序复测交换优化版和基线的运行顺序，沿用相同种子。",
        17,
        MUTED,
    )
    save(chart, "comparison")


def profile():
    rows = group(read("profiles"), "mode")
    chart = Chart(
        800,
        "单请求解码的耗时降在哪里",
        "分别重放第 13、16 步的慢卡请求。比较两次各 201 个单请求解码调用的平均耗时。",
    )
    chart.box(30, 105, 1180, 384, r=16)
    chart.text(58, 148, "生成引擎每次调用", 22, bold=True)
    chart.text(310, 148, "每次返回 1 个 token  ·  毫秒", 17, MUTED)
    chart.text(1160, 148, "相对基线", 17, MUTED, "end")

    def mean(key, field="elapsed_ms"):
        return st.mean(float(t[field]) for t in rows[key])

    base = mean("base")
    for i, (key, label) in enumerate(
        [
            ("base", "P2-2 基线"),
            ("sample", "只改采样"),
            ("trim", "只跳过无效分支"),
            ("expand", "跳过 + Triton"),
            ("trim_sample", "跳过 + 采样"),
            ("fast", "三项组合"),
        ]
    ):
        y = 174 + i * 50
        v = mean(key)
        color = BASE if key == "base" else (YU if key == "fast" else "#4275AE")
        chart.text(58, y + 21, label, 18, INK, bold=key == "fast")
        chart.box(256, y, v * 28, 26, color, 4)
        chart.text(268 + v * 28, y + 20, f"{v:.3f}", 17, INK)
        chart.text(
            1160,
            y + 20,
            "基线" if key == "base" else f"{v / base - 1:+.2%}",
            18,
            color,
            "end",
            True,
        )
    chart.box(30, 511, 1180, 211, r=16)
    chart.text(58, 551, "Q/V LoRA-B 投影算子", 22, bold=True)
    chart.text(347, 551, "独立 CUDA Graph 中位数，单位为微秒", 17, MUTED)
    for j, r in enumerate(read("operator_median")):
        x = 150 + j * 186
        chart.text(x, 595, f"{r['m']} token", 16, MUTED, "middle")
        chart.text(
            x,
            637,
            f"{float(r['native_us']):.2f} → {float(r['qv_us']):.2f}",
            20,
            INK,
            "middle",
        )
        chart.text(x, 683, f"{float(r['ratio']):.2f}×", 24, YU, "middle", True)
    chart.text(
        45,
        765,
        "上图测量生成引擎，下图只测投影算子。二者均不含训练更新，整步加速以在线 GRPO 实验为准。",
        17,
        MUTED,
    )
    save(chart, "profile")


if __name__ == "__main__":
    comparison()
    profile()
