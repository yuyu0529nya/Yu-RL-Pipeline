"""Redraw the P1.5 benchmark from the archived CSVs, using the standard library."""

import csv
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree as et

from experiments.p15_verify import OUT, read

INK = "#142f42"
GRAY = "#495f72"
GREEN = "#007566"
BLUE = "#315caa"
PALE = "#edf3f7"


def draw():
    root = et.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="1320",
        height="960",
        viewBox="0 0 1320 960",
        role="img",
    )
    et.SubElement(
        root, "title"
    ).text = "六卡 7B 在线 GRPO，显存、异步复现与多轮任务的三组对照"

    def text(x, y, s, size=21, color=INK, bold=False, anchor="start"):
        et.SubElement(
            root,
            "text",
            x=str(x),
            y=str(y),
            fill=color,
            style=f"font: {'bold' if bold else 'normal'} {size}px 'PingFang SC','Microsoft YaHei','Noto Sans CJK SC',sans-serif",
            **{"text-anchor": anchor},
        ).text = str(s)

    def rect(x, y, w, h, c, r=0):
        et.SubElement(
            root,
            "rect",
            x=str(x),
            y=str(y),
            width=str(w),
            height=str(h),
            fill=c,
            rx=str(r),
        )

    def band(y, num, title, detail):
        text(48, y, num, 22, GREEN, True)
        text(90, y, title, 25, INK, True)
        text(1270, y, detail, 18, GRAY, False, "end")

    def bar(x, y, v, maxv, w, c, label):
        rect(x, y - 13, w, 14, PALE, 4)
        rect(x, y - 13, w * v / maxv, 14, c, 4)
        text(x + w + 102, y + 1, label, 20, c, True, "end")

    rect(0, 0, 1320, 960, "#ffffff")
    rect(0, 0, 1320, 95, INK)
    text(48, 59, "Yu-RL-Pipeline   /   P1.5", 34, "#ffffff", True)
    text(
        1270,
        57,
        "6 × L40S     ·     Qwen2.5-7B-Instruct     ·     BF16 LoRA r8",
        21,
        "#dfebf6",
        False,
        "end",
    )
    band(
        141,
        "01",
        "加权采样下的显存与吞吐",
        "3 个种子 × 200 步    /    显存取最大观测值，其余取均值",
    )
    with Path("results/r2/p4/training.csv").open() as f:
        base = [r for r in csv.DictReader(f) if r["arm"].startswith("new_")]
    rows = [
        base,
        read("training"),
        [r for r in read("det_training") if r["arm"].startswith("det")],
    ]
    for x, s in (
        (48, "训练配置"),
        (316, "单卡峰值 · GiB"),
        (673, "回答 token/s"),
        (1074, "有效组/秒"),
    ):
        text(x, 182, s, 18, GRAY)
    for i, (name, group, c) in enumerate(
        zip(("双份权重", "共享权重", "共享权重 + 确定性"), rows, (GRAY, BLUE, GREEN))
    ):
        assert len(group) == 3
        y = 222 + 42 * i
        text(48, y, name, 21, c, True)
        peak = max(float(r["peak_GiB"]) for r in group)
        speed = mean(float(r["tokens_s"]) for r in group)
        eff = mean(float(r["mixed_s"]) for r in group)
        bar(316, y, peak, 40, 210, c, f"{peak:.2f}")
        bar(673, y, speed, 2000, 240, c, f"{speed:,.1f}")
        text(1176, y, f"{eff:.4f}", 21, c, True, "end")
    rect(48, 334, 1224, 1, "#c7d5df")
    band(
        379,
        "02",
        "同步与跨卡异步能否复现",
        "逐请求种子 + 固定梯度归约 + Triton LoRA 投影",
    )

    def live(f, label):
        return next(r for r in read(f) if r["label"] == label)

    old = live("order", "live_engine")
    new = live("gemv", "live_seeded")
    cold = read("cold")
    speed = sum(float(r["sync_s"]) for r in cold) / sum(
        float(r["pool_s"]) for r in cold
    )
    count = sum(int(r["diff_seq"]) for r in cold)
    for j, (top, value, note) in enumerate(
        [
            (
                "回答不同 · 共 3,072 条",
                f"{old['diff_seq']} → {new['diff_seq']}",
                "32 个配对起点",
            ),
            (
                "完整梯度一致",
                f"{old['grad_exact']}/32 → {new['grad_exact']}/32",
                "含 AdamW 的状态也达到 32/32",
            ),
            (
                "独立启动 · 同步与异步",
                f"{19200 - count:,} / 19,200",
                "逐 token 一致的回答数",
            ),
            ("异步回答吞吐", f"{speed - 1:+.2%}", "同一训练种子 · 各跑 200 步"),
        ]
    ):
        x = 48 + 309 * j
        rect(x, 403, 296, 124, "#f1f6f8", 9)
        text(x + 16, 432, top, 18, GRAY)
        text(x + 16, 476, value, 30, GREEN, True)
        text(x + 16, 508, note, 16, GRAY)
    band(
        579,
        "03",
        "完整多轮任务成功率",
        "120 个新订单 × 3 种子    /    追加相同的 40 步监督微调",
    )
    quality = {r["arm"]: r for r in read("eval_summary")}
    for x, s in (
        (48, "起始模型"),
        (307, "微调前"),
        (547, "微调后 · 成功率"),
        (985, "成功数"),
        (1120, "训练 GPU 小时"),
    ):
        text(x, 620, s, 18, GRAY)
    for j, (a, label) in enumerate(
        [
            ("initial", "仅监督微调"),
            ("base", "原生 veRL 终点"),
            ("tuned", "调优 veRL 终点"),
            ("mix", "Yu 共享加权"),
            ("det", "Yu 确定性版"),
        ]
    ):
        before = quality[a]
        after = quality["post_" + a]
        c = GREEN if a == "det" else BLUE if a == "mix" else GRAY
        y = 660 + 43 * j
        text(48, y, label, 21, c, a == "det")
        text(382, y, f"{float(before['pct']):.2f}%", 20, c, False, "end")
        bar(547, y, float(after["pct"]), 100, 273, c, f"{float(after['pct']):.2f}%")
        text(1067, y, f"{after['hits']}/{after['n']}", 20, c, True, "end")
        text(1258, y, f"{float(after['train_h']):.3f}", 20, c, True, "end")
    rect(48, 860, 1224, 1, "#c7d5df")
    text(
        48,
        896,
        "训练成本为每个种子的 GRPO 与监督更新之和，单列的仅监督组从初始模型起步，微调前只测一次。",
        18,
        GRAY,
    )
    text(
        48,
        926,
        "各组统一解码，任务为自建航空模拟流程。加权采样会改变题序，成本之比不能当作同题序框架加速。",
        18,
        GRAY,
    )
    et.ElementTree(root).write(
        OUT / "comparison.svg", encoding="utf-8", xml_declaration=True
    )


if __name__ == "__main__":
    draw()
