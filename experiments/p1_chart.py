"""Generate a portable comparison chart from the checked-in aggregates."""

import statistics as st
from xml.etree import ElementTree as ET

from experiments.p1_stats import CONTROL, EXPORT, read_csv

LABELS = {
    "initial": "初始模型",
    "base": "原生 veRL",
    "tuned": "调优 veRL",
    "yu": "Yu 均匀",
    "ipc": "Yu 共享",
    "new": "Yu 加权",
}
INK = "#10293d"
MUTED = "#455f73"
BLUE = "#2b61b4"
GREEN = "#006e61"


def render():
    rows = read_csv(CONTROL / "training.csv") + read_csv(EXPORT / "training.csv")
    air = {r["arm"]: r for r in read_csv(EXPORT / "air_summary.csv")}
    doc = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="1260",
        height="888",
        viewBox="0 0 1260 888",
        role="img",
    )
    ET.SubElement(doc, "title").text = "同题序训练的显存、吞吐与全流程航空任务结果"
    g = ET.SubElement(
        doc,
        "g",
        {
            "font-family": "Inter, Arial, PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif"
        },
    )

    def box(x, y, w, h, color, r=0):
        ET.SubElement(
            g,
            "rect",
            x=str(x),
            y=str(y),
            width=str(round(w, 2)),
            height=str(h),
            fill=color,
            rx=str(r),
        )

    def text(x, y, value, size=18, color=INK, strong=False, at="start"):
        ET.SubElement(
            g,
            "text",
            x=str(x),
            y=str(y),
            fill=color,
            **{
                "font-size": str(size),
                "font-weight": "700" if strong else "400",
                "text-anchor": at,
            },
        ).text = str(value)

    def bar(x, y, w, f, color):
        box(x, y - 12, w, 11, "#e8eff5", 4)
        box(x, y - 12, w * f, 11, color, 4)

    box(0, 0, 1260, 888, "#f3f6fa")
    text(42, 55, "7B 在线 GRPO  /  权重共享与多轮任务表现", 30, INK, True)
    text(
        44,
        91,
        "Qwen2.5-7B-Instruct   ·   6 × L40S   ·   3 个训练种子   ·   每次 200 步   ·   LoRA rank 8",
        18,
        MUTED,
    )
    box(32, 116, 1196, 310, "white", 14)
    text(60, 159, "01    相同题序的在线训练", 22, INK, True)
    for x, title in [
        (60, "配置"),
        (255, "整卡峰值 / GiB"),
        (635, "回答吞吐 / token·s⁻¹"),
        (1184, "训练 GPU 小时"),
    ]:
        text(x, 198, title, 16, MUTED, False, "end" if x > 1000 else "start")
    for i, a in enumerate(("base", "tuned", "yu", "ipc")):
        data = [r for r in rows if r["arm"].startswith(a)]
        assert len(data) == 3
        speed = st.mean(float(r["tokens_s"]) for r in data)
        hours = st.mean(float(r["seconds"]) for r in data) / 600
        peak = max(float(r["peak_GiB"]) for r in data)
        y = 246 + i * 48
        color = {"ipc": GREEN, "yu": BLUE}.get(a, "#57738d")
        text(60, y, LABELS[a], 19, color, True)
        bar(255, y, 232, peak / 40, color)
        text(559, y, f"{peak:.2f}", 18, INK, True, "end")
        bar(635, y, 232, speed / 2000, color)
        text(966, y, f"{speed:,.1f}", 18, INK, True, "end")
        text(1184, y, f"{hours:.2f}", 18, INK, True, "end")
    box(32, 446, 1196, 351, "white", 14)
    text(60, 487, "02    完整多轮任务成功率", 22, INK, True)
    text(
        1184,
        486,
        "240 个独立订单   ·   五类各 48 个   ·   单位 %",
        16,
        MUTED,
        False,
        "end",
    )
    fields = [
        ("pct", "整体"),
        ("route", "行程查询"),
        ("cancel", "退票"),
        ("rename", "改名"),
        ("bag", "加行李"),
        ("decline", "撤回请求"),
    ]
    text(60, 530, "配置", 16, MUTED)
    for j, (_, title) in enumerate(fields):
        text(292 + j * 163, 530, title, 16, MUTED, False, "middle")
    for i, a in enumerate(("initial", "base", "tuned", "yu", "ipc", "new")):
        y = 563 + i * 40
        text(60, y + 5, LABELS[a], 18, {"ipc": GREEN, "yu": BLUE}.get(a, MUTED), True)
        for j, (key, _) in enumerate(fields):
            x = 292 + j * 163
            pct = float(air[a][key])
            rgb = tuple(
                round(245 * (1 - pct / 100) + v * pct / 100) for v in (5, 104, 97)
            )
            box(x - 78, y - 19, 156, 35, "#{:02x}{:02x}{:02x}".format(*rgb), 4)
            text(
                x,
                y + 5,
                f"{pct:.1f}",
                18,
                "white" if pct >= 61 else INK,
                j == 0,
                "middle",
            )
    text(
        43,
        832,
        "峰值取三次训练的最高值，吞吐与成本按种子求均值。下表固定使用训练终点，初始模型只评一次，加权版改变了训练题序。",
        16,
        MUTED,
    )
    text(
        43,
        862,
        "多轮任务由脚本用户与本地 τ² 航空工具交互，按确认流程、订单终态及最终答复计分。颜色越深表示成功率越高。",
        16,
        MUTED,
    )
    ET.ElementTree(doc).write(
        EXPORT / "comparison.svg", encoding="utf-8", xml_declaration=True
    )


if __name__ == "__main__":
    render()
