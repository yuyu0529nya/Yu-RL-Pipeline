"""Build P2 figures directly from the portable reports, using only the standard library."""

from html import escape
from math import ceil

from experiments.p2_verify import OUT, by, read

INK = "#152D42"
MUTED = "#485E72"
FAINT = "#D9E4E9"
BASE = "#7891A8"
TUNED = "#315CAC"
YU = "#007B71"
TRAIN = "#B84B1F"


class Chart:
    def __init__(self, height, title, description):
        self.data = [
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="{height}" '
                f'viewBox="0 0 1240 {height}" role="img" aria-labelledby="title desc">'
            ),
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(description)}</desc>',
            '<g font-family="Arial, PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif">',
        ]
        self.box(0, 0, 1240, height, "#F1F6F8")
        self.text(46, 47, title, 30, bold=True)
        self.text(47, 82, description, 18, MUTED)

    def box(self, x, y, w, h, color="white", r=0):
        self.data.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{r}" fill="{color}"/>'
        )

    def text(self, x, y, value, size=18, fill=INK, align="start", bold=False):
        self.data.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{align}" font-weight="{700 if bold else 400}">{escape(str(value))}</text>'
        )

    def key(self, x, y, color, label):
        self.box(x, y - 13, 15, 15, color, 3)
        self.text(x + 23, y, label, 17, MUTED)

    def save(self, name):
        (OUT / f"{name}.svg").write_text("\n".join(self.data + ["</g></svg>", ""]))


def comparison():
    chart = Chart(
        936,
        "回答上限越长，生成拖尾越明显",
        "Qwen2.5-7B-Instruct  ·  6 × L40S  ·  每组 24 步  ·  每步 24 题 × 4 答  ·  均匀题序",
    )
    chart.box(30, 108, 1180, 405, r=16)
    chart.text(60, 151, "01   同一停止规则下的回答吞吐", 23, bold=True)
    chart.key(696, 150, BASE, "原生 veRL")
    chart.key(849, 150, TUNED, "调优 veRL *")
    chart.key(1017, 150, YU, "Yu 原版")
    chart.text(62, 192, "上限", 16, MUTED)
    chart.text(947, 192, "Yu / 原生", 16, MUTED, "middle")
    chart.text(1095, 192, "Yu / 调优", 16, MUTED, "middle")
    for tick in range(0, 1601, 400):
        x = 170 + tick * 0.4
        chart.box(x, 204, 1, 249, FAINT)
        chart.text(x, 192, f"{tick:,}", 16, MUTED, "middle")
    runs = {r["name"]: float(r["tokens_s"]) for r in read("training")}
    for i, cap in enumerate([256, 512, 1024, 2048]):
        y = 206 + i * 64
        chart.text(62, y + 32, f"{cap:,}", 20, bold=True)
        methods = ["base", "mesh" if f"mesh_{cap}" in runs else "tuned", "yu"]
        values = [runs[f"{m}_{cap}"] for m in methods]
        for j, (v, color) in enumerate(zip(values, (BASE, TUNED, YU))):
            chart.box(170, y + 18 * j, v * 0.4, 13, color, 3)
            chart.text(178 + v * 0.4, y + 12 + 18 * j, f"{v:,.1f}", 15, MUTED)
        for j in range(2):
            chart.text(
                947 + j * 148,
                y + 33,
                f"{values[2] / values[j]:.2f}×",
                22,
                INK,
                "middle",
                True,
            )
    chart.text(
        60,
        489,
        "单位为回答 token/s，计入在线生成到权重发布。* 2,048 档的调优微批从 8 降至 4，原配置触发显存保护。",
        17,
        MUTED,
    )
    chart.box(30, 532, 1180, 328, r=16)
    chart.text(60, 576, "02   只对比 Yu 调度改动", 23, bold=True)
    chart.text(
        60,
        611,
        "同一题四答中有对有错才计为有效组。提前停止会减少生成量，因此这里看每秒有效组和整步耗时。",
        18,
        MUTED,
    )
    columns = [60, 390, 611, 838, 1028, 1163]
    for i, label in enumerate(
        ["回答上限", "有效组/秒", "变化", "P95 步耗时（秒）", "变化", "一致性"]
    ):
        chart.text(columns[i], 658, label, 17, MUTED, "start" if not i else "end")
    rows = {r["name"]: r for r in read("sched_training")}
    pairs = {p["candidate"]: p for p in read("sched_pairs")}
    variants = [
        ("safe_1024", "1,024  首轮"),
        ("safe_b_1024", "1,024  反序"),
        ("safe_fix_1024", "1,024  修复后"),
        ("safe_2048", "2,048  复测"),
    ]
    selected = [item for item in variants if item[0] in pairs]
    for j, (name, label) in enumerate(selected):
        p = pairs[name]
        ref = rows[p["reference"]]
        trial = rows[name]
        y = 704 + j * (44 if len(selected) == 4 else 57)
        chart.box(59, y - 30, 1120, 1, FAINT)
        chart.text(60, y, label, 19, bold=True)
        for i, (key, fmt) in enumerate([("mixed_s", ".4f"), ("p95", ".2f")]):
            a, b = float(ref[key]), float(trial[key])
            chart.text(columns[1 + i * 2], y, f"{a:{fmt}} → {b:{fmt}}", 19, INK, "end")
            chart.text(
                columns[2 + i * 2],
                y,
                f"{b / a - 1:+.2%}",
                21,
                YU if (a < b) != bool(i) else TRAIN,
                "end",
                True,
            )
        chart.text(
            columns[-1], y, "通过" if int(p["identical"]) else "有差异", 18, INK, "end"
        )
    chart.text(
        46,
        903,
        "反序只交换两次作业的运行顺序，种子相同。一致性核对奖励、有效组回答、其余回答或前缀、梯度范数与逐步权重。",
        17,
        MUTED,
    )
    chart.save("comparison")


def timeline():
    data = by(read("timeline"), "name")
    steps = by(read("sched_steps"), "arm")
    names = ["yu_1024", "safe_1024"]
    duration = [float(steps[k][0]["seconds"]) for k in names]
    limit = ceil(max(duration) / 6) * 6
    scale = 1020 / limit
    chart = Chart(
        846,
        "同卡先生成后反传，跨卡继续并行",
        "回答上限 1,024  ·  首轮第 1 步  ·  每行表示一张卡  ·  横坐标为从训练步开始算起的秒数",
    )
    chart.key(799, 46, YU, "生成")
    chart.key(907, 46, TRAIN, "反传")
    chart.key(1016, 46, INK, "整步结束")
    for idx, name in enumerate(names):
        top = 110 + idx * 329
        chart.box(30, top, 1180, 310, r=16)
        chart.text(
            59, top + 39, ["原版调度", "按卡提前停止 + 空闲卡反传"][idx], 22, bold=True
        )
        common = sum(float(r["same_gpu_s"]) for r in data[name] if r["step"] == "1")
        chart.text(
            1172,
            top + 39,
            f"同卡重叠 {common:.2f} 卡秒    /    整步 {duration[idx]:.2f} 秒",
            19,
            MUTED,
            "end",
        )
        for tick in range(7):
            x = 147 + tick * 170
            chart.box(x, top + 61, 1, 207, FAINT)
            chart.text(x, top + 292, f"{tick * limit / 6:g}", 16, MUTED, "middle")
        for device in range(6):
            y = top + 67 + 34 * device
            chart.text(59, y + 16, f"卡 {device}", 16, MUTED)
            chart.box(147, y + 10, 1020, 1, FAINT)
        for r in data[name]:
            if r["step"] != "1":
                continue
            a, b = float(r["start"]), float(r["end"])
            decode = r["work"] == "decode"
            y = top + 67 + 34 * int(r["device"])
            chart.box(
                147 + a * scale,
                y if decode else y + 12,
                (b - a) * scale,
                10,
                YU if decode else TRAIN,
                2,
            )
        chart.box(147 + duration[idx] * scale, top + 61, 2, 207, INK)
    chart.text(
        46,
        792,
        "纵向对齐的两条色带表示同一张卡上两个任务的时间区间重叠。记录基于进程时钟，不能反映每个 GPU 内核的占用。",
        17,
        MUTED,
    )
    totals = [sum(float(r["same_gpu_s"]) for r in data[n]) for n in names]
    chart.text(
        46,
        823,
        f"24 步六卡累计同卡重叠时间从 {totals[0]:.2f} 降至 {totals[1]:.2f} 卡秒。并行区间会重复计时，不能直接折算成训练节省时间。",
        17,
        MUTED,
    )
    chart.save("timeline")


if __name__ == "__main__":
    comparison()
    timeline()
