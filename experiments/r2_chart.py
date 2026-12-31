"""Two views of the same 301 evaluations. Plot the arithmetic mean across seeds."""

import csv
import math
import statistics as st
from pathlib import Path
from xml.etree import ElementTree as ET

P = Path("results/r2/p4")
ARMS = {
    "base": ("原生 veRL", "#334966"),
    "tuned": ("调优 veRL", "#906022"),
    "yu": ("Yu 均匀", "#1566bf"),
    "new": ("Yu 加权", "#008364"),
}
INK = "#172e43"
GRAY = "#485f74"


def rows(f):
    with (P / f).open() as stream:
        return list(csv.DictReader(stream))


def main():
    train = rows("training.csv")
    qual = rows("quality.csv")
    curves = rows("curves.csv")
    draw(train, qual, curves, ARMS, P / "quality.svg", "加权版改变选题分布。")


def draw(train, qual, curves, arms, path, note):
    assert len(curves) == 312 and len(arms) == 4

    def select(data, key):
        return [r for r in data if r["arm"].startswith(key + "_")]

    def mean(data, metric):
        assert len(data) == 3
        return st.mean(float(r[metric]) for r in data)

    lines = {}
    for key in arms:
        data = select(curves, key)
        points = []
        for k in range(0, 201, 8):
            sl = [r for r in data if int(r["step"]) == k]
            points.append((k, mean(sl, "gpu_hours"), mean(sl, "accuracy")))
        lines[key] = points
    low = math.floor(min(z for data in lines.values() for x, y, z in data) - 0.2)
    high = math.ceil(max(z for data in lines.values() for x, y, z in data) + 0.2)
    doc = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        viewBox="0 0 1320 906",
        width="1320",
        height="906",
        role="img",
    )
    ET.SubElement(
        doc, "title"
    ).text = "7B 在线 GRPO · 训练步数、GPU 小时与留出首调用准确率"
    g = ET.SubElement(
        doc, "g", {"font-family": "system-ui, PingFang SC, Microsoft YaHei, sans-serif"}
    )

    def rect(x, y, w, h, c, r=0):
        ET.SubElement(
            g,
            "rect",
            x=str(x),
            y=str(y),
            width=str(w),
            height=str(h),
            fill=c,
            rx=str(r),
        )

    def label(x, y, t, sz=16, fill=INK, anchor="start", bold=False):
        ET.SubElement(
            g,
            "text",
            x=str(x),
            y=str(y),
            fill=fill,
            **{
                "font-size": str(sz),
                "font-weight": "700" if bold else "400",
                "text-anchor": anchor,
            },
        ).text = str(t)

    def line(x1, y1, x2, y2, c="#dae5ee", w=1, dash="none"):
        ET.SubElement(
            g,
            "line",
            x1=str(x1),
            y1=str(y1),
            x2=str(x2),
            y2=str(y2),
            stroke=c,
            **{"stroke-width": str(w), "stroke-dasharray": dash},
        )

    rect(0, 0, 1320, 906, "#f1f6fa")
    label(44, 55, "六卡在线 GRPO   /   达到相同准确率的训练成本", 30, INK, bold=True)
    label(
        45,
        90,
        "Qwen2.5-7B-Instruct  ·  6 × L40S  ·  3 个种子  ·  200 步  ·  424 条留出前缀  ·  每 8 步评测",
        17,
        GRAY,
    )
    for i, (name, color) in enumerate(arms.values()):
        x = 48 + 197 * i
        line(x, 125, x + 30, 125, color, 4)
        label(x + 40, 131, name, 17, color, bold=True)
    line(900, 125, 940, 125, GRAY, 1.7, "6 4")
    label(951, 131, "预设目标 178 / 424（41.98%）", 16, GRAY)
    for side in (0, 1):
        left = 38 + 631 * side
        rect(left, 153, 613, 386, "#ffffff", 14)
        label(
            left + 24,
            190,
            ("按训练步数", "按六卡累计 GPU 小时")[side],
            20,
            INK,
            bold=True,
        )
        label(left + 585, 190, "首调用准确率", 15, GRAY, "end")
        x0, y0, w, h = left + 67, 218, 510, 264

        def sy(v, y0=y0, h=h):
            return y0 + h * (high - v) / (high - low)

        for tick in range(low, high + 1, max(1, math.ceil((high - low) / 7))):
            y = sy(tick)
            line(x0, y, x0 + w, y)
            label(x0 - 10, y + 5, str(tick) + "%", 14, GRAY, "end")
        for t in range(0, 201, 40) if side == 0 else range(0, 13, 2):
            x = x0 + w * t / (200 if side == 0 else 12)
            label(x, y0 + h + 29, t, 14, GRAY, "middle")
        y = sy(17800 / 424)
        line(x0, y, x0 + w, y, "#75899b", 1.5, "7 5")
        for key, (_, c) in arms.items():
            p = [
                (x0 + w * t[side] / (200 if side == 0 else 12), sy(t[2]))
                for t in lines[key]
            ]
            ET.SubElement(
                g,
                "polyline",
                points=" ".join(f"{x:.2f},{y:.2f}" for x, y in p),
                fill="none",
                stroke=c,
                **{"stroke-width": "2.7", "stroke-linejoin": "round"},
            )
            for x, y in p[1:]:
                ET.SubElement(g, "circle", cx=str(x), cy=str(y), r="2.7", fill=c)
    rect(38, 555, 1244, 263, "#fff", 14)
    xs = [66, 406, 620, 847, 1045, 1249]
    for i, t in enumerate(
        [
            "训练配置",
            "秒 / 步",
            "有效组 / 秒",
            "终点准确率",
            "达标种子",
            "达标 GPU 小时",
        ]
    ):
        label(xs[i], 593, t, 16, GRAY, "end" if i else "start", True)
    line(62, 608, 1256, 608)
    for i, (key, (name, c)) in enumerate(arms.items()):
        data = select(train, key)
        q = select(qual, key)
        ok = [float(r["gpu_hours_to_target"]) for r in q if r["gpu_hours_to_target"]]
        cost = f"{st.median(ok):.3f}" if len(ok) == 3 else "—"
        vals = [
            name,
            f"{mean(data, 's_step'):.2f}",
            f"{mean(data, 'mixed_s'):.3f}",
            f"{mean(q, 'hits') / 4.24:.2f}%",
            f"{len(ok)} / 3",
            cost,
        ]
        for j, t in enumerate(vals):
            label(
                xs[j],
                642 + i * 48,
                t,
                18,
                INK if j else c,
                "end" if j else "start",
                j in (0, 5),
            )
        if i != 3:
            line(62, 657 + i * 48, 1256, 657 + i * 48, "#edf2f6")
    label(
        45,
        852,
        "曲线为三个种子在相同步号的均值，点间连线仅辅助阅读。右图横轴为累计训练秒数 × 6 ÷ 3,600。",
        16,
        GRAY,
    )
    label(
        45,
        881,
        "单个种子连续两次达到目标才确认达标，取第二次的成本。三次均达标才列出中位成本。"
        + note,
        16,
        GRAY,
    )
    ET.ElementTree(doc).write(path, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    main()
