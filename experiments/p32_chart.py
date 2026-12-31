"""Render the comparison and interactive six-rank timeline with no network dependencies."""

import json
from pathlib import Path
from xml.etree import ElementTree

from experiments.p2_chart import FAINT, INK, MUTED, TRAIN, TUNED, YU, Chart
from experiments.p32_plan import OUT, PRIMARY, ROOT
from experiments.p211_data import rows

LABELS = {
    "ref": "旧调度",
    "queue": "只改派发",
    "trim": "只减填充",
    "dynamic": "两项合用",
    "fixed": "各卡只算自己的题",
    "barrier": "全卡生成完再训练",
    "early": "同卡提前反传",
    "ref_r": "旧调度复测",
    "dynamic_r": "两项合用复测",
    **{
        name: ("原版" if name.startswith("base") else "优化版")
        for pair in PRIMARY
        for name in pair
    },
}


def records(table):
    return rows(table, OUT)


def overview():
    raw = records("pooled") + records("training")
    stats = {
        r["job"]: {
            k: float(r[k])
            for k in (
                "tok_s",
                "p95",
                "tail",
                "job_busy",
                "mean",
                "gen",
                "job_gpu_h",
                "loop_busy",
            )
        }
        for r in raw
    }
    a, b = stats["base"], stats["pool"]
    c = Chart(
        1120,
        "P3-2    /    六卡训练与推理重叠",
        "Qwen2.5-7B-Instruct    ·    6 × L40S    ·    每步 24 题 × 4 答    ·    回答上限 1,280 token",
    )
    c.text(46, 136, "三种子在线对照", 22, bold=True)
    c.text(1190, 136, "每个种子训练 24 步，按两版各 72 步汇总", 17, MUTED, "end")
    for i, (k, label, fmt, unit) in enumerate(
        [
            ("tok_s", "回答吞吐", ",.0f", "token/s"),
            ("p95", "P95 步耗时", ".2f", "秒"),
            ("tail", "反传等待", ".2f", "秒"),
            ("job_busy", "全作业 GPU 利用率", ".2f", "%"),
        ]
    ):
        x = 40 + i * 294
        c.box(x, 162, 278, 144, r=13)
        c.text(x + 19, 199, label, 18, MUTED)
        c.text(
            x + 19, 239, format(a[k], fmt) + " → " + format(b[k], fmt), 26, bold=True
        )
        d = (
            f"{b[k] - a[k]:+.2f} 个百分点"
            if k == "job_busy"
            else f"{b[k] / a[k] - 1:+.2%}"
        )
        c.text(x + 19, 280, d, 19, YU, bold=True)
        c.text(x + 254, 280, unit, 15, MUTED, "end")
    c.box(40, 328, 1160, 238, r=14)
    c.text(66, 370, "每步时间花在哪里", 20, bold=True)
    c.key(670, 370, TUNED, "生成窗口")
    c.key(822, 370, YU, "生成结束后等反传")
    c.key(1038, 370, TRAIN, "归约与发布")
    for i, z in enumerate([a, b]):
        y = 396 + 66 * i
        c.text(65, y + 30, ["原版", "优化版"][i], 18, INK, bold=True)
        x = 155
        for v, color in [
            (z["gen"], TUNED),
            (z["tail"], YU),
            (z["mean"] - z["gen"] - z["tail"], TRAIN),
        ]:
            width = 885 * v / max(a["mean"], b["mean"])
            c.box(x, y, width, 44, color)
            if width > 90:
                c.text(
                    x + width / 2, y + 29, f"{v:.2f} 秒", 18, "white", "middle", True
                )
            x += width
        c.text(x + 15, y + 29, f"{z['mean']:.2f} 秒", 19, INK, bold=True)
    c.text(
        65,
        542,
        "生成窗口已包含提前启动的反传。两项相加后再计入归约与发布，得到训练步耗时。",
        16,
        MUTED,
    )
    c.box(40, 590, 1160, 406, r=14)
    c.text(66, 634, "相同回答下拆分收益", 21, bold=True)
    c.text(1170, 634, "单种子独立重跑，使用固定归约顺序的 LoRA 投影", 16, MUTED, "end")
    cols = [
        (410, "回答 token/s", "tok_s", ",.1f"),
        (585, "生成，秒", "gen", ".2f"),
        (775, "反传等待，秒", "tail", ".2f"),
        (936, "P95，秒", "p95", ".2f"),
        (1160, "全作业利用率", "job_busy", ".2f"),
    ]
    c.text(66, 679, "调度与计算方式", 17, MUTED)
    for x, label, _, _ in cols:
        c.text(x, 679, label, 17, MUTED, "end")
    for i, tag in enumerate(
        ("ref", "queue", "trim", "dynamic", "fixed", "barrier", "early")
    ):
        y = 716 + i * 40
        c.box(65, y - 25, 1095, 1, FAINT)
        clr = YU if tag == "dynamic" else INK
        c.text(66, y, LABELS[tag], 18, clr, bold=tag == "dynamic")
        for x, _, key, fmt in cols:
            c.text(
                x,
                y,
                format(stats[tag][key], fmt) + ("%" if key == "job_busy" else ""),
                18,
                clr,
                "end",
                tag == "dynamic",
            )
    c.text(
        46,
        1037,
        "上表主对照使用原有 vLLM 采样路径。下表独立控制生成结果，用于区分调度和计算改动。",
        17,
        MUTED,
    )
    c.text(
        46,
        1070,
        "回答吞吐按训练循环计时。全作业利用率包含启动与保存，来自每 200 毫秒的显卡采样。",
        17,
        MUTED,
    )
    svg = "\n".join([*c.data, "</g></svg>", ""])
    ElementTree.fromstring(svg)
    return svg


def timeline():
    stats = records("training")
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
    assert len(compact) == 15 and all(len(d["steps"]) == 24 for d in compact.values())
    base = Path(__file__).with_name("p32_timeline.html").read_text()
    return base.replace(
        "/*DATA*/", json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
    )


def main():
    (ROOT / "comparison.svg").write_text(overview())
    (ROOT / "timeline.html").write_text(timeline())


if __name__ == "__main__":
    main()
