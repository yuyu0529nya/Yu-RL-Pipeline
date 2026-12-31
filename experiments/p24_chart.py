"""Figures drawn from recorded online jobs and independent decoder probes."""

import statistics as st

from experiments.p2_chart import BASE, FAINT, INK, MUTED, TRAIN, YU, Chart
from experiments.p24_verify import OUT, group, read


def save(chart, key):
    (OUT / f"{key}.svg").write_text("\n".join(chart.data + ["</g></svg>", ""]))


def bars(chart, x, y, label, before, after, width, *, more=False, precision=2):
    gain = (after / before - 1) * (1 if more else -1)
    chart.text(x, y, label, 19, INK, bold=True)
    chart.text(
        x + width,
        y,
        "基本持平"
        if abs(gain) < 0.001
        else ("↑ " if after > before else "↓ ") + f"{abs(gain):.2%}",
        19,
        MUTED if abs(gain) < 0.001 else (YU if gain > 0 else TRAIN),
        "end",
        True,
    )
    for i, (value, color) in enumerate(((before, BASE), (after, YU))):
        chart.box(x, y + 14 + 31 * i, width, 23, "#EEF3F5", 5)
        w = value / max(before, after) * width
        chart.box(x, y + 14 + 31 * i, w, 23, color, 5)
        chart.text(
            x + w - 10,
            y + 32 + 31 * i,
            f"{value:.{precision}f}",
            17,
            "white",
            "end",
            True,
        )


def profile():
    chart = Chart(
        710,
        "单请求解码中，哪些时间省下来了？",
        "Qwen2.5-7B  ·  BF16  ·  L40S  ·  第 13 / 16 步的长尾请求  ·  每组 3 张卡，各 2 × 201 次调用",
    )
    chart.box(30, 105, 1180, 252, r=15)
    chart.text(60, 148, "01    在线重生成窗口", 23, bold=True)
    chart.key(870, 146, BASE, "P2-3")
    chart.key(1010, 146, YU, "P2-4")
    obs = group([r for r in read("profiles") if r["probe"] == "wideprobe"], "variant")
    for i, (key, label) in enumerate(
        [
            ("elapsed_ms", "引擎单次耗时 · ms"),
            ("decoder_ms", "主干解码 · ms"),
            ("head_ms", "输出头 · ms"),
        ]
    ):
        a, b = [st.mean(float(r[key]) for r in obs[m]) for m in ["base", "wide_3"]]
        bars(chart, 60 + i * 385, 202, label, a, b, 340, precision=3)
    chart.text(
        60,
        324,
        "主干与输出头采用 CUDA Event 计时。引擎墙钟时间还包括采样与调度。",
        17,
        MUTED,
    )
    chart.box(30, 378, 1180, 300, r=15)
    chart.text(60, 421, "02    主干 MLP 投影算子", 23, bold=True)
    micro = {
        (r["kind"], r["variant"]): float(r["median_us"])
        for r in read("operator_median")
        if r["m"] == "1"
    }
    for i, (kind, name) in enumerate(
        [
            ("gate", "门控和上投影  ·  37,888 × 3,584  ·  μs"),
            ("down", "下投影  ·  3,584 × 18,944  ·  μs"),
        ]
    ):
        bars(
            chart, 60 + i * 580, 480, name, micro[kind, "native"], micro[kind, "3"], 532
        )
    chart.text(
        60,
        604,
        "同卡交错执行 CUDA Graph，每个配置取 20 次计时的中位数。覆盖第 0、7、14、23、27 层真实权重。",
        17,
        MUTED,
    )
    chart.text(
        60,
        642,
        "仅单请求解码使用无损缓存。多请求、提示词预填充、输出头和训练仍读取原始 BF16 权重。",
        17,
        MUTED,
    )
    save(chart, "profile")


def comparison():
    jobs = {r["name"]: r for r in read("training")}
    steps = group(read("steps"), "arm")
    chart = Chart(
        862,
        "P2-4    六卡在线训练实测",
        "Qwen2.5-7B-Instruct  ·  6 × L40S  ·  每组 24 步  ·  每步 24 题 × 4 答  ·  回答上限 2,048 token",
    )
    chart.box(30, 104, 1180, 217, r=15)
    chart.text(60, 147, "01    首轮端到端对比", 23, bold=True)
    chart.key(875, 144, BASE, "P2-3")
    chart.key(1016, 144, YU, "P2-4")
    for i, (key, label) in enumerate(
        [
            ("gen_tokens_s", "生成吞吐 · token/s"),
            ("tokens_s", "端到端吞吐 · token/s"),
            ("p95", "P95 步耗时 · 秒"),
        ]
    ):
        a, b = [float(jobs[m][key]) for m in ("base", "wide")]
        bars(chart, 60 + i * 385, 205, label, a, b, 340, more=i < 2)
    chart.box(30, 342, 1180, 360, r=15)
    chart.text(60, 384, "02    每个训练步节省的秒数", 23, bold=True)
    chart.key(856, 384, YU, "首轮")
    chart.key(991, 384, "#4674AB", "反序复测")
    values = [
        [float(u["seconds"]) - float(v["seconds"]) for u, v in zip(steps[a], steps[b])]
        for a, b in (("base", "wide"), ("base_b", "wide_b"))
    ]
    top = max(1, int(max(max(v) for v in values)) + 1)
    low = min(0, int(min(min(v) for v in values) - 1))
    unit = 207 / (top - low)
    zero = 432 + top * unit
    for j in range(low, top + 1):
        y = zero - j * unit
        chart.box(102, y, 1060, 1, BASE if j == 0 else FAINT)
        chart.text(85, y + 5, j, 15, MUTED, "end")
    for i in range(24):
        center = 125 + 44 * i
        for h, color in enumerate((YU, "#4674AB")):
            v = values[h][i] * unit
            chart.box(
                center - 15 + 16 * h,
                min(zero, zero - v),
                13,
                abs(v),
                color if v >= 0 else TRAIN,
                2,
            )
        chart.text(center, 669, i + 1, 16, INK, "middle", i + 1 in (13, 16))
    chart.box(30, 723, 1180, 110, r=15)
    chart.text(60, 764, "03    反序复测", 21, bold=True)
    a, b = jobs["base_b"], jobs["wide_b"]
    chart.text(
        290,
        764,
        f"端到端吞吐   {float(a['tokens_s']):.2f} → {float(b['tokens_s']):.2f} token/s",
        20,
        YU,
        bold=True,
    )
    chart.text(
        805,
        764,
        f"P95   {float(a['p95']):.2f} → {float(b['p95']):.2f} 秒",
        20,
        YU,
        bold=True,
    )
    chart.text(
        60,
        804,
        "两轮仅改变执行顺序。相同题序、随机数与训练配置，逐请求核对 token、奖励和停止位置，逐步校验 LoRA 权重。",
        16,
        MUTED,
    )
    save(chart, "comparison")


if __name__ == "__main__":
    profile()
    comparison()
