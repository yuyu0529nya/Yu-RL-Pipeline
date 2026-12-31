"""Rebuild the chart and interactive lane view using only the published tables."""

import json
from pathlib import Path
from xml.etree import ElementTree

from experiments.p2_chart import BASE, FAINT, INK, MUTED, TUNED, YU, Chart
from experiments.p27_task import SEEDS
from experiments.p34_report import OUT
from experiments.p211_data import rows

LABELS = {
    "ref_a": "P3-2 基准",
    "gather_a": "紧凑汇集",
    "overlap_a": "提前交换梯度",
    "train_a": "只改反传",
    "decode_a": "只改生成",
    "combo_a": "生成和反传合用",
    **{f"base_{s}": "P3-2" for s in "abc"},
    **{f"fast_{s}": "P3-4" for s in "abc"},
}


def records(table):
    return rows(table, OUT)


def timeline():
    stats = [r for r in records("performance") if r["job"] in LABELS]
    compact = {
        r["job"]: {
            "label": LABELS[r["job"]],
            "steps": [],
            **{k: float(r[k]) for k in ("tok_s", "p95", "tail", "job_busy")},
        }
        for r in stats
    }
    for r in records("clocks"):
        compact[r["job"]]["steps"].append(
            {
                "lanes": [
                    [round(float(r[f"start{i}"]), 4), round(float(r[f"finish{i}"]), 4)]
                    for i in range(6)
                ],
                "tasks": [],
            }
        )

    def point(r):
        return compact[r["job"]]["steps"][int(r["step"]) - 1]

    for r in records("timeline"):
        point(r).update(
            {k: float(r[k]) for k in ("gen", "seconds", "tail", "groups", "migrated")}
        )
    for r in records("lanes"):
        lane = point(r)["lanes"][int(r["rank"])]
        assert len(lane) == 2
        lane.extend(round(float(r[k]), 4) for k in ("tail_work_s", "tail_gap_s"))
    assert all(
        len(lane) == 4
        for j in compact.values()
        for s in j["steps"]
        for lane in s["lanes"]
    )
    for r in records("tasks"):
        point(r)["tasks"].append(
            [
                int(r["slot"]),
                int(r["rank"]),
                *[round(float(r[k]), 4) for k in ["ready", "begin", "end"]],
                int(r["mlp_width"]),
            ]
        )
    assert len(compact) == 12 and all(len(d["steps"]) == 24 for d in compact.values())
    base = Path(__file__).with_name("p32_timeline.html").read_text()
    labels = [
        ("ref_a", "combo_a", "固定回答 · 两项合用"),
        ("ref_a", "decode_a", "固定回答 · 只改生成"),
        ("ref_a", "train_a", "固定回答 · 只改反传"),
        ("ref_a", "gather_a", "固定回答 · 只交换本卡梯度"),
        ("ref_a", "overlap_a", "固定回答 · 提前交换梯度"),
        *[
            (f"base_{i}", f"fast_{i}", f"主实验 · 种子 {seed}")
            for i, seed in zip("abc", SEEDS, strict=True)
        ],
    ]
    options = "\n".join(
        f'<option value="{a},{b}">{label}</option>' for a, b, label in labels
    )
    base = (
        base[: base.index("<option ")]
        + options
        + "\n"
        + base[base.index("</select>") :]
    )
    base = (
        base.replace("P3-2", "P3-4")
        .replace("同一步里，哪张卡先空下来？", "哪一段计算变快了？")
        .replace("比较调度方式", "比较各项改动")
    )
    return base.replace(
        "/*DATA*/", json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
    )


def overview():
    perf = {r["job"]: r for r in records("performance")}
    quality = {r["job"]: r for r in records("quality")}
    arms = ("verl", "base", "fast")
    labels = ("原生 veRL", "Yu P3-2", "Yu P3-4")
    colors = (BASE, TUNED, YU)

    def value(name, metric):
        return float(perf[name][metric])

    c = Chart(
        1020,
        "六卡在线 GRPO    /    训练吞吐与短程效果",
        "6 × L40S    ·    Qwen2.5-7B-Instruct    ·    每组 3 个种子 × 24 步    ·    每步 24 题 × 4 答    ·    上限 1,280 token",
    )
    for n, (key, title, unit) in enumerate(
        [("tok_s", "训练循环吞吐", "回答 token/s"), ("p95", "P95 步耗时", "秒")]
    ):
        x = 36 + n * 594
        c.box(x, 114, 574, 250, r=14)
        c.text(x + 25, 155, title, 23, bold=True)
        c.text(x + 544, 155, unit, 17, MUTED, "end")
        high = max(value(a, key) for a in arms)
        for j, a in enumerate(arms):
            v = value(a, key)
            y = 205 + 56 * j
            c.text(x + 25, y, labels[j], 18, INK, bold=j == 2)
            c.box(x + 141, y - 16, 285 * v / high, 19, colors[j], 4)
            c.text(x + 544, y, f"{v:,.2f}", 20, colors[j] if j else INK, "end", True)
    c.box(36, 385, 1168, 253, r=14)
    c.text(62, 427, "平均每步时间分配", 23, bold=True)
    c.key(602, 425, TUNED, "生成")
    c.key(739, 425, YU, "生成结束至该步完成")
    c.text(1170, 425, "合计，秒", 17, MUTED, "end")
    scale = 802 / max(value(k, "mean") for k in arms)
    for i, k in enumerate(arms):
        y = 476 + 55 * i
        c.text(63, y, labels[i], 18, bold=i == 2)
        x = 177
        for m, col in (("gen", TUNED), ("after", YU)):
            t = value(k, m)
            c.box(x, y - 23, scale * t, 32, col, 3)
            c.text(x + scale * t / 2, y - 1, f"{t:.2f}", 17, "white", "middle", True)
            x += scale * t
        c.text(1170, y, f"{value(k, 'mean'):.2f}", 20, INK, "end", True)
    c.box(36, 658, 1168, 245, r=14)
    for x, t in [
        (62, "全作业与第 24 步留出评测"),
        (477, "GPU 小时"),
        (656, "GPU 利用率"),
        (824, "峰值 GiB"),
        (1000, "调用命中"),
        (1170, "联合成功"),
    ]:
        c.text(
            x,
            702,
            t,
            20 if x == 62 else 17,
            INK if x == 62 else MUTED,
            "start" if x == 62 else "end",
            x == 62,
        )
    c.box(61, 721, 1110, 1, FAINT)
    for i, k in enumerate(arms):
        y = 762 + 54 * i
        q = quality[k]
        c.text(63, y, labels[i], 19, INK, bold=i == 2)
        for x, t in [
            (477, f"{value(k, 'job_gpu_h'):.3f}"),
            (656, f"{value(k, 'job_busy'):.2f}%"),
            (824, f"{value(k, 'peak_gib'):.2f}"),
            (1000, f"{100 * int(q['call']) / int(q['count']):.2f}%"),
            (1170, f"{100 * int(q['joint']) / int(q['count']):.2f}%"),
        ]:
            c.text(x, y, t, 19, YU if i == 2 else INK, "end", i == 2)
    c.text(
        45,
        946,
        "训练循环包含首步。原生 veRL 与 Yu 使用各自采样实现。三组全作业 GPU 小时都包含启动和保存，均不含独立评测。",
        17,
        MUTED,
    )
    c.text(
        45,
        981,
        "每组留出评测为 770 条前缀 × 3 个种子。联合成功要求工具调用、消息与历史记录、报告结构同时正确。",
        17,
        MUTED,
    )
    svg = "\n".join([*c.data, "</g></svg>", ""])
    ElementTree.fromstring(svg)
    return svg


if __name__ == "__main__":
    (OUT.parent / "comparison.svg").write_text(overview())
    (OUT.parent / "timeline.html").write_text(timeline())
