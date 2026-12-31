"""Generate the six-job comparison and common-checkpoint figures from the audit tables."""

import statistics as st
from math import ceil, floor

from experiments.p2_chart import FAINT, INK, MUTED, TUNED, YU, Chart
from experiments.p26_stats import group, read_csv
from experiments.p26_task import CHECKS, OUT, read


def save(c, name):
    (OUT / f"{name}.svg").write_text("\n".join(c.data + ["</g></svg>", ""]))


def speed():
    c = Chart(
        930,
        "长回答 GRPO 的端到端吞吐与 P95 步耗时",
        "6 × L40S     /     Qwen2.5-7B-Instruct     /     3 个配对种子，每组 200 步     /     自然结束，最多 2,048 token",
    )
    c.box(30, 106, 1180, 401, r=16)
    c.text(60, 151, "逐种子对照", 23, bold=True)
    c.key(880, 149, TUNED, "原生 veRL")
    c.key(1050, 149, YU, "Yu Pipeline")
    rows = read_csv("paired")
    c.text(62, 196, "种子", 17, MUTED)
    c.text(190, 196, "训练吞吐，回答 token/s  ↑", 17, MUTED)
    c.text(706, 196, "P95 步耗时，秒  ↓", 17, MUTED)
    for j, r in enumerate(rows):
        y = 208 + 72 * j
        if j == 3:
            c.box(46, y - 2, 1147, 67, "#E4F5F1", 7)
        else:
            c.box(56, y - 2, 1121, 1, FAINT)
        c.text(62, y + 38, r["seed"] if j < 3 else "合并", 19, INK, bold=True)
        for key, start, width in [("tokens_s", 190, 295), ("p95", 706, 264)]:
            top = max(float(t[a + "_" + key]) for t in rows for a in ("verl", "yu"))
            for i, (arm, color) in enumerate([("verl", TUNED), ("yu", YU)]):
                value = float(r[arm + "_" + key])
                w = width * value / top
                c.box(start, y + 11 + i * 25, w, 17, color, 3)
                c.text(start + w + 10, y + 26 + i * 25, f"{value:,.2f}", 16, INK)
        c.text(654, y + 39, f"{float(r['token_ratio']):.2f}×", 20, YU, "end", True)
        c.text(1168, y + 39, f"{-float(r['p95_drop']):.2%}", 20, YU, "end", True)
    c.box(30, 525, 1180, 240, r=16)
    c.text(60, 570, "平均每一步的时间分配", 23, bold=True)
    c.key(815, 569, "#8099B2", "生成窗口")
    c.key(965, 569, "#D17642", "生成结束至更新完成")
    r = rows[-1]
    scale = 751 / max(float(r[a + "_mean_s"]) for a in ("verl", "yu"))
    for j, arm in enumerate(("verl", "yu")):
        y = 602 + j * 58
        c.text(61, y + 25, ("veRL", "Yu")[j], 19, INK, bold=True)
        gen, post = [float(r[arm + "_" + k]) for k in ["gen_s", "post_s"]]
        c.box(190, y, gen * scale, 32, "#8099B2")
        c.box(190 + gen * scale, y, post * scale, 32, "#D17642")
        c.text(
            1169,
            y + 24,
            f"{gen:.2f} + {post:.2f} = {gen + post:.2f} s",
            18,
            INK,
            "end",
            True,
        )
    c.text(
        60,
        735,
        "Yu 的生成窗口含并行反传。两边每步固定 96 条完整回答，统计包含首步。",
        17,
        MUTED,
    )
    c.box(30, 782, 1180, 116, r=16)
    for j, (k, label) in enumerate(
        [
            ("avg_len", "平均回答长度，token"),
            ("answers_s", "每秒完成回答数"),
            ("gpu_h", "600 步训练 GPU 小时"),
        ]
    ):
        x = 61 + 380 * j
        c.text(x, 820, label, 17, MUTED)
        c.text(
            x,
            866,
            f"{float(r['verl_' + k]):.2f}  →  {float(r['yu_' + k]):.2f}",
            25,
            INK,
            bold=True,
        )
    save(c, "comparison")


def plot(c, x, y, w, h, series, max_tick, min_tick=0, pct=True, hours=None):
    n = len(series[0])
    limit = 6 * ceil(max(map(max, hours)) / 6) if hours else n - 1

    def py(v):
        return y + h * (max_tick - v) / (max_tick - min_tick)

    for j in range(5):
        v = min_tick + j * (max_tick - min_tick) / 4
        c.box(x, py(v), w, 1, FAINT)
        c.text(x - 10, py(v) + 5, f"{v:g}" + ("%" if pct else ""), 14, MUTED, "end")
    ticks = range(7) if hours else range(n)
    for j in ticks:
        label = limit * j // 6 if hours else (50 * j if n == 5 else 25 * (j + 1))
        c.text(x + j * w / (len(ticks) - 1), y + h + 25, label, 15, MUTED, "middle")
    for k, (values, color) in enumerate(zip(series, (TUNED, YU))):
        xs = [x + t * w / limit for t in (hours[k] if hours else range(n))]
        points = " ".join(f"{xs[i]:.2f},{py(v):.2f}" for i, v in enumerate(values))
        c.data.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="3" stroke-linejoin="round" points="{points}"/>'
        )
        for i, v in enumerate(values):
            if color == YU:
                c.data.append(
                    f'<circle cx="{xs[i]:.2f}" cy="{py(v):.2f}" r="4.5" fill="white" stroke="{color}" stroke-width="2.5"/>'
                )
            else:
                c.box(xs[i] - 4.5, py(v) - 4.5, 9, 9, color)


def quality():
    c = Chart(
        1240,
        "留出集表现与训练奖励",
        "固定 424 条航旅前缀，来自 7 个留出任务    /    初始权重相同    /    每 50 步在同一 vLLM 环境贪心生成",
    )
    c.box(30, 106, 1180, 408, r=16)
    c.text(60, 151, "工具名和参数完全匹配率", 23, bold=True)
    c.key(875, 149, TUNED, "原生 veRL")
    c.key(1040, 149, YU, "Yu Pipeline")
    scores = read_csv("curve")

    def val(arm, step, k):
        return st.mean(
            float(r[k])
            for r in scores
            if int(r["step"]) == step and r["arm"] == (arm if step else "initial")
        )

    arms = ["verl", "yu"]
    checks = [0, *CHECKS]
    s = [[100 * val(a, k, "exact") for k in checks] for a in arms]
    low = max(0, floor(min(map(min, s))) - 1)
    high = low + 4 * max(1, ceil((max(map(max, s)) + 0.5 - low) / 4))
    plot(c, 116, 201, 531, 204, s, high, low)
    c.text(384, 464, "更新步数", 16, MUTED, "middle")
    for x, title, align in [
        (730, "步数", "start"),
        (974, "veRL", "end"),
        (1149, "Yu", "end"),
    ]:
        c.text(x, 202, title, 17, MUTED, align)
    for j, k in enumerate(checks):
        y = 246 + j * 47
        c.box(730, y - 30, 422, 1, FAINT)
        c.text(731, y, k, 18, INK, bold=True)
        for i, (x, col) in enumerate([(974, TUNED), (1149, YU)]):
            c.text(x, y, f"{s[i][j]:.2f}%", 19, col, "end", True)
    c.text(731, 480, "初始策略评一次，之后为三种子均值。", 16, MUTED)
    c.box(30, 531, 575, 288, r=16)
    c.box(622, 531, 588, 288, r=16)
    c.text(60, 574, "在线训练奖励，每 25 步均值", 21, bold=True)
    c.text(654, 574, "实际生成长度，每 25 步均值", 21, bold=True)
    windows = group(read_csv("windows"), "arm", "end")
    for x, metric in [(108, "reward"), (711, "avg_len")]:
        ratio = 100 if metric == "reward" else 1
        data = [
            [
                st.mean(float(t[metric]) for t in windows[a, str(j)]) * ratio
                for j in range(25, 201, 25)
            ]
            for a in arms
        ]
        if metric == "reward":
            lo, hi = 0, 4 * ceil(max(map(max, data)) / 4)
        else:
            lo = 10 * floor(min(map(min, data)) / 10)
            hi = lo + 20 * max(1, ceil((max(map(max, data)) - lo) / 20))
        plot(c, x, 604, 450, 145, data, hi, lo, metric == "reward")
    c.text(330, 802, "窗口末步", 15, MUTED, "middle")
    c.text(932, 802, "窗口末步，纵轴为 token", 15, MUTED, "middle")
    windows_all = read_csv("windows")
    hours = [
        [
            sum(
                float(t["gpu_h"])
                for t in windows_all
                if t["arm"] == a and int(t["end"]) <= k
            )
            / len({t["seed"] for t in windows_all if t["arm"] == a})
            for k in checks
        ]
        for a in arms
    ]
    c.box(30, 836, 1180, 242, r=16)
    c.text(60, 879, "留出集完全匹配率与累计训练成本", 21, bold=True)
    plot(c, 108, 907, 650, 115, s, high, low, hours=hours)
    c.text(814, 911, "每个种子完成 200 步的平均成本", 17, MUTED)
    for i, (arm, col) in enumerate([("veRL", TUNED), ("Yu", YU)]):
        c.text(814, 954 + 41 * i, arm, 20, col, bold=True)
        c.text(1147, 954 + 41 * i, f"{hours[i][-1]:.2f} GPU 小时", 20, col, "end", True)
    c.text(814, 1045, "横轴为 GPU 小时，含首步，评测另计。", 16, MUTED)
    ci = read(OUT / "interval.json")
    c.box(30, 1095, 1180, 119, r=16)
    c.text(
        60,
        1137,
        f"第 200 步    Yu − veRL    {ci['pp']:+.2f} 个百分点      配对重采样 95% 区间   [{ci['lo']:+.2f}, {ci['hi']:+.2f}]",
        21,
        INK,
        bold=True,
    )
    c.text(
        60,
        1182,
        "按训练种子和任务 ID 成对重采样。奖励只核对最终工具调用，未评估交接报告正文的事实准确性。",
        17,
        MUTED,
    )
    save(c, "quality")


if __name__ == "__main__":
    speed()
    quality()
