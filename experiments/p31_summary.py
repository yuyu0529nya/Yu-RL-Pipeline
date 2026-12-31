"""Strong scaling on a fixed 24 × 4 online batch, using portable P3-1 tables.

summarize() returns ready-to-write CSV rows. Empty values are unavailable,
never extrapolated. Run python3 -m experiments.p31_summary for the SVG.
"""

import csv
import math
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree

from experiments.p2_chart import FAINT, INK, MUTED, TRAIN, TUNED, YU, Chart

ROOT = Path("results/p31")
WORLDS = (1, 2, 4, 6, 8)
ARMS = ("verl", "yu")
SEED = 271000
STEPS = 24
WINDOWS = (("scaling", "full", 1), ("warm", "warm", 3))
LOOP = (
    "steps",
    "groups",
    "answers",
    "tokens",
    "length",
    "seconds",
    "gpu_h",
    "tok_s",
    "tok_s_gpu",
    "steps_s",
    "answers_s",
    "mixed",
    "effective",
    "effective_s",
    "mean",
    "p95",
    "gen",
    "after",
    "gen_tok_s",
)
MONITOR = ("monitor_s", "job_gpu_h", "job_tok_s", "job_busy", "peak_gib")
RELATIVE = ("speedup", "efficiency", "step_speedup", "step_efficiency")
LABELS = {"verl": "原生 veRL", "yu": "Yu"}
COLORS = {"verl": TUNED, "yu": YU}


def _key(row):
    world, arm = int(row["world"]), row["arm"]
    if world not in WORLDS or arm not in ARMS or int(row["seed"]) != SEED:
        raise ValueError(f"Unexpected P3-1 run: {world}, {arm}, {row['seed']}")
    return world, arm


def _window(records, start):
    part = [records[i] for i in range(start, STEPS + 1)]
    n = len(part)
    durations = [float(r["seconds"]) for r in part]
    generation = [float(r["gen"]) for r in part]
    tokens = [int(r["tokens"]) for r in part]
    effective = [int(r["mixed"]) for r in part]
    for seconds, gen, count, mixed in zip(durations, generation, tokens, effective):
        if not (
            0 < gen <= seconds < math.inf
            and 96 <= count <= 96 * 1280
            and 0 <= mixed <= 24
        ):
            raise ValueError("Invalid time, response length or effective count")
    wall, gen, count, mixed = map(sum, (durations, generation, tokens, effective))
    world = int(part[0]["world"])
    return {
        "steps": n,
        "groups": 24 * n,
        "answers": 96 * n,
        "tokens": count,
        "length": count / (96 * n),
        "seconds": wall,
        "gpu_h": world * wall / 3600,
        "tok_s": count / wall,
        "tok_s_gpu": count / wall / world,
        "steps_s": n / wall,
        "answers_s": 96 * n / wall,
        "mixed": mixed,
        "effective": mixed / (24 * n),
        "effective_s": mixed / wall,
        "mean": wall / n,
        "p95": sorted(durations)[math.ceil(0.95 * n) - 1],
        "gen": gen / n,
        "after": (wall - gen) / n,
        "gen_tok_s": count / gen,
    }


def _monitor(job, full):
    wall, busy, peak = (float(job[k]) for k in ("monitor_s", "job_busy", "peak_gib"))
    if not (
        full["seconds"] <= wall < math.inf and 0 <= busy <= 100 and 0 < peak < math.inf
    ):
        raise ValueError("Invalid whole-job GPU monitor")
    for key in ("steps", "answers", "tokens", "mixed", "seconds"):
        if job.get(key, "") != "" and not math.isclose(
            float(job[key]), full[key], rel_tol=1e-7
        ):
            raise ValueError(f"Job and step totals differ for {key}")
    return {
        "monitor_s": wall,
        "job_gpu_h": wall * full["world"] / 3600,
        "job_tok_s": full["tokens"] / wall,
        "job_busy": busy,
        "peak_gib": peak,
    }


def _status(job, records):
    if job is None and not records:
        return "missing"
    if job is not None:
        state = str(job.get("status", "")).lower()
        if state in ("oom", "failed", "error", "missing", "incomplete"):
            return state
    if job is None or len(records) != STEPS:
        return "incomplete"
    return "ok"


def _summaries(steps, jobs, start):
    result = {}
    for world in WORLDS:
        for arm in ARMS:
            key = world, arm
            records = steps.get(key, {})
            job = jobs.get(key)
            status = _status(job, records)
            r = {
                "world": world,
                "arm": arm,
                "seed": SEED,
                "status": status,
                "observed_steps": len(records),
                "start": start,
                "end": STEPS,
                **dict.fromkeys(LOOP + MONITOR + RELATIVE, ""),
            }
            result[key] = r
            if status != "ok":
                continue
            r.update(_window(records, start))
            if start == 1:
                r.update(_monitor(job, r))
            base = result[1, arm]
            if base["status"] == "ok":
                r["speedup"] = r["tok_s"] / base["tok_s"]
                r["efficiency"] = r["speedup"] / world
                r["step_speedup"] = r["steps_s"] / base["steps_s"]
                r["step_efficiency"] = r["step_speedup"] / world
    return result


def _paired(scope, a, b):
    """Reference is native veRL. Speedups are ratios, savings are fractions."""
    ok = a["status"] == b["status"] == "ok"

    def ratio(key):
        return b[key] / a[key] if ok and a[key] else ""

    def savings(key):
        return 1 - ratio(key) if ok and a[key] else ""

    def delta(key, mult=1):
        return (b[key] - a[key]) * mult if ok and a[key] != "" else ""

    return {
        "world": a["world"],
        "seed": SEED,
        "scope": scope,
        "status": "ok" if ok else "unpaired",
        "verl_status": a["status"],
        "yu_status": b["status"],
        "tok_speedup": ratio("tok_s"),
        "step_speedup": ratio("steps_s"),
        "effective_speedup": ratio("effective_s"),
        "effective_pp": delta("effective", 100),
        "length_delta": delta("length"),
        "p95_reduction": savings("p95"),
        "gen_reduction": savings("gen"),
        "after_reduction": savings("after"),
        "gpu_savings": savings("gpu_h"),
        "job_gpu_savings": savings("job_gpu_h"),
        "job_tok_speedup": ratio("job_tok_s"),
        "job_busy_pp": delta("job_busy"),
        "peak_delta_gib": delta("peak_gib"),
    }


def summarize(steps, jobs):
    """Both inputs may contain string CSV fields. Missing or partial runs stay explicit.

    GPU utilization and peak memory are supplied only over entire jobs. The warm
    window has its own same-arm one-card reference and no job-level telemetry.
    """
    blocks = defaultdict(dict)
    for row in steps:
        key = _key(row)
        k = int(row["step"])
        if k not in range(1, STEPS + 1) or k in blocks[key]:
            raise ValueError(f"Invalid or duplicate step {k} for {key}")
        blocks[key][k] = row
    runs = {}
    for row in jobs:
        key = _key(row)
        if key in runs:
            raise ValueError(f"Duplicate job {key}")
        runs[key] = row
    tables = {}
    paired = []
    for name, scope, start in WINDOWS:
        values = _summaries(blocks, runs, start)
        tables[name] = list(values.values())
        paired.extend(
            _paired(scope, values[w, "verl"], values[w, "yu"]) for w in WORLDS
        )
    return {**tables, "paired": paired}


def _plot(c, data, left, key, title):
    c.box(left, 110, 580, 341, r=16)
    c.text(left + 26, 151, title, 21, bold=True)
    efficiency = key == "efficiency"
    values = [r[key] for r in data.values() if r[key] != ""]
    maximum = max([1.0, *values])
    if efficiency:
        tick = math.ceil(maximum * 5) / 20
    else:
        unit = 10 ** math.floor(math.log10(maximum / 4))
        tick = max(1, math.ceil(maximum / 4 / unit) * unit)

    def x(w):
        return left + 92 + (w - 1) * 63

    def y(value):
        return 377 - 184 * value / (tick * 4)

    for j in range(5):
        value = tick * j
        c.box(x(1), y(value), 441, 1, FAINT)
        label = f"{value:.0%}" if efficiency else f"{value:,.0f}"
        c.text(x(1) - 12, y(value) + 5, label, 15, MUTED, "end")
    for w in WORLDS:
        c.text(x(w), 405, w, 16, MUTED, "middle")
    c.text(left + 314, 434, "GPU 数量", 16, MUTED, "middle")
    for arm in ARMS:
        color = COLORS[arm]
        prev = None
        for w in WORLDS:
            value = data[w, arm][key]
            if value == "":
                prev = None
                continue
            u, v = x(w), y(value)
            if prev:
                dash = ' stroke-dasharray="7 4"' if arm == "verl" else ""
                c.data.append(
                    f'<path d="M{prev[0]} {prev[1]:.2f} L{u} {v:.2f}" stroke="{color}" stroke-width="3"{dash}/>'
                )
            prev = u, v
            if arm == "verl":
                c.data.append(
                    f'<circle cx="{u}" cy="{v:.2f}" r="6" fill="white" stroke="{color}" stroke-width="2.5"/>'
                )
            else:
                c.box(u - 4, v - 4, 8, 8, color, 1)
    if efficiency:
        missing = [LABELS[a] for a in ARMS if data[1, a]["status"] != "ok"]
        if missing:
            c.text(
                left + 552, 151, "、".join(missing) + " 缺单卡基准", 16, TRAIN, "end"
            )
    if not values:
        c.text(left + 312, 277, "暂无完整记录", 17, MUTED, "middle")


def _num(value, fmt):
    return "—" if value == "" else format(value, fmt)


def _table(c, data, warm):
    c.box(30, 468, 1180, 518, r=16)
    c.text(56, 508, "逐作业实测", 21, bold=True)
    c.text(
        1180,
        507,
        "吞吐按回答 token/s 统计，末三列使用完整作业监测记录",
        16,
        MUTED,
        "end",
    )
    columns = [
        (309, "吞吐", "tok_s", ",.0f"),
        (411, "去前两步", "warm", ",.0f"),
        (509, "扩展效率", "efficiency", ".1%"),
        (604, "有效组/s", "effective_s", ".3f"),
        (693, "生成 s", "gen", ".2f"),
        (781, "后段 s", "after", ".2f"),
        (863, "P95 s", "p95", ".2f"),
        (960, "利用率", "job_busy", ".1f"),
        (1068, "峰值 GiB", "peak_gib", ".2f"),
        (1180, "GPU 小时", "job_gpu_h", ".2f"),
    ]
    c.text(56, 551, "卡数", 16, MUTED)
    c.text(126, 551, "框架", 16, MUTED)
    for x, title, _, _ in columns:
        c.text(x, 551, title, 16, MUTED, "end")
    for i, w in enumerate(WORLDS):
        y = 587 + i * 82
        c.box(55, y - 24, 1125, 1, FAINT)
        c.text(73, y + 18, w, 20, INK, "middle", True)
        for j, arm in enumerate(ARMS):
            row = data[w, arm]
            v = y + j * 37
            c.text(126, v, LABELS[arm], 16, COLORS[arm], bold=True)
            if row["status"] != "ok":
                label = {
                    "oom": "显存不足",
                    "failed": "作业失败",
                    "error": "作业失败",
                    "missing": "缺测",
                }.get(row["status"], "记录不完整")
                c.text(
                    267,
                    v,
                    f"{label}    ·    已记录 {row['observed_steps']} / 24 步",
                    16,
                    TRAIN,
                )
                continue
            for x, _, key, fmt in columns:
                value = warm[w, arm]["tok_s"] if key == "warm" else row[key]
                text = _num(value, fmt) + ("%" if key == "job_busy" else "")
                c.text(
                    x,
                    v,
                    text,
                    16,
                    COLORS[arm] if key == "tok_s" else INK,
                    "end",
                    key == "tok_s",
                )


def _pairs(c, paired):
    c.box(30, 1004, 1180, 343, r=16)
    c.text(56, 1044, "同卡数对比", 21, bold=True)
    c.text(
        1180,
        1043,
        "倍数为 Yu / 原生 veRL，降幅为相对原生 veRL 节省的比例",
        16,
        MUTED,
        "end",
    )
    columns = [
        (244, "吞吐倍数", "full", "tok_speedup"),
        (400, "去前两步倍数", "warm", "tok_speedup"),
        (560, "步数/s 倍数", "full", "step_speedup"),
        (719, "有效组/s 倍数", "full", "effective_speedup"),
        (869, "P95 降幅", "full", "p95_reduction"),
        (1026, "循环成本降幅", "full", "gpu_savings"),
        (1180, "作业成本降幅", "full", "job_gpu_savings"),
    ]
    c.text(56, 1088, "卡数", 16, MUTED)
    for x, title, _, _ in columns:
        c.text(x, 1088, title, 16, MUTED, "end")
    for i, w in enumerate(WORLDS):
        y = 1129 + i * 46
        c.box(55, y - 26, 1125, 1, FAINT)
        c.text(72, y, w, 18, INK, "middle", True)
        if paired[w, "full"]["status"] != "ok":
            c.text(172, y, "缺少完整配对", 16, TRAIN)
            continue
        for x, _, scope, key in columns:
            value = paired[w, scope][key]
            if key.endswith("speedup"):
                label = f"{value:.2f}×" if value != "" else "—"
            else:
                label = _num(value, ".2%")
            c.text(
                x,
                y,
                label,
                17,
                YU if key in ("tok_speedup", "job_gpu_savings") else INK,
                "end",
                True,
            )


def chart(tables):
    """Render only actual observations. Never join a line across missing runs."""
    data, warm = (
        {(r["world"], r["arm"]): r for r in tables[key]} for key in ("scaling", "warm")
    )
    paired = {(r["world"], r["scope"]): r for r in tables["paired"]}
    c = Chart(
        1480,
        "P3-1    /    固定批量下的强扩展",
        "Qwen2.5-7B-Instruct    ·    L40S    ·    每步 24 题 × 4 答    ·    24 步    ·    训练种子 271000",
    )
    c.key(907, 47, TUNED, "原生 veRL")
    c.key(1062, 47, YU, "Yu")
    _plot(c, data, 30, "tok_s", "训练循环吞吐    /    回答 token/s")
    _plot(c, data, 630, "efficiency", "相对各自单卡的扩展效率")
    _table(c, data, warm)
    _pairs(c, paired)
    c.text(
        47,
        1385,
        "扩展效率 = 本框架多卡吞吐 /（卡数 × 本框架单卡吞吐）。缺少单卡基准时效率留空。去前两步只统计第 3–24 步。",
        16,
        MUTED,
    )
    c.text(
        47,
        1418,
        "生成和后段均为每步平均秒数，后段从最后一个回答生成完毕算到本步结束。P95 使用全部 24 步的最近秩。",
        16,
        MUTED,
    )
    c.text(
        47,
        1451,
        "有效组指四答奖励有差异。作业成本含启动、保存与退出。回答长度随采样变化，吞吐和步速需结合解读。",
        16,
        MUTED,
    )
    svg = "\n".join(c.data + ["</g></svg>", ""])
    ElementTree.fromstring(svg)
    return svg


if __name__ == "__main__":

    def read(name):
        with (ROOT / "report" / f"{name}.csv").open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    target = ROOT / "scaling.svg"
    target.write_text(
        chart(summarize(read("steps"), read("training"))), encoding="utf-8"
    )
    print(target)
