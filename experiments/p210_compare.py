"""Draw the P2-10 decision and the two within-framework P2-9 comparisons.

Run after the P2-10 portable verification and the P2-9 four-answer rescore.
Only read anonymized report tables. Do not derive count errors from reward.
"""

import csv
import json
import math
from pathlib import Path
from xml.etree import ElementTree

from experiments.p2_chart import FAINT, INK, MUTED, TRAIN, TUNED, YU, Chart
from experiments.p29_metrics import PRIMARY, verdict

OLD = Path("results/p29/report")
NEW = Path("results/p210/report")
ARMS = (("verl", "原生 veRL", TUNED), ("yu", "Yu Pipeline", YU))
QUALITY = (("joint", "联合成功"), ("call", "精确调用"), ("count", "计数准确率"))
COSTS = (("steps", "训练循环"), ("job", "完整作业"))
GROUPS = 3 * 200 * 24
LATE = 161


def rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def one(table, **selector):
    match = [r for r in table if all(r[k] == str(v) for k, v in selector.items())]
    if len(match) != 1:
        raise ValueError(f"Expected one row for {selector}, got {len(match)}")
    return match[0]


def ratio(row, key, denominator):
    good, n = int(row[key]), int(row[denominator])
    assert 0 <= good <= n and n > 0
    return good, n


def diagnostics(folder, signal_path):
    """Return the original integer numerators and denominators, never mean rates."""
    endpoint = rows(folder / "by_count.csv")
    signal = rows(signal_path)
    pooled = rows(folder / "pooled.csv")
    n_held = 3 * sum(
        r["split"] in ("old", "new") and int(r["turns"]) >= 4
        for r in rows(folder / "cases.csv")
    )
    assert n_held == 198
    results = {}
    for a in PRIMARY:
        # P2-9 has pooled counts only. P2-10 adds per-seed rows.
        held = one(
            [r for r in endpoint if r.get("seed", "all") == "all"], arm=a, turns="4+"
        )
        assert int(held["n"]) == n_held
        full = one(pooled, arm=a)
        assert int(full["answers"]) == 4 * GROUPS
        assert math.isclose(int(full["mixed"]) / GROUPS, float(full["effective"]))
        total, late = [
            one(signal, arm=a, seed="all", turns="4+", start=k, end=200)
            for k in (1, LATE)
        ]
        for r in (total, late):
            assert int(r["groups"]) * 4 == int(r["answers"])
            assert int(r["groups"]) == int(r["flat"]) + int(r["effective"])
            assert 0 <= int(r["flat_all_wrong"]) <= int(r["flat"])
        results[a] = [
            ratio(held, "correct", "n"),
            (int(full["mixed"]), GROUPS),
            ratio(total, "effective", "groups"),
            ratio(late, "count_hits", "answers"),
            ratio(late, "effective", "groups"),
            ratio(late, "flat", "groups"),
            ratio(late, "flat_all_wrong", "groups"),
        ]
    # Both frameworks see the same prompts, while the two studies can differ.
    assert [n for _, n in results["verl"]] == [n for _, n in results["yu"]]
    return results


def inputs():
    d = json.loads((NEW / "verdict.json").read_text())
    p = json.loads((NEW / "protocol.json").read_text())
    assert (p["steps"], p["draws"], p["margin_pp"], p["target"]) == (
        200,
        20000,
        2.0,
        0.5,
    )
    tests, costs, repeats = [
        rows(NEW / f"{key}.csv") for key in ("intervals", "cost", "determinism")
    ]
    assert d == verdict(tests, costs, repeats)
    metrics = [
        one(tests, metric=key, split="all", reference="verl") for key, _ in QUALITY
    ]
    for r in metrics:
        n, x, y = map(int, (r["n"], r["ref_hits"], r["yu_hits"]))
        assert n == 2310 and int(r["draws"]) == p["draws"]
        assert math.isclose(100 * (y - x) / n, float(r["pp"]))
    budget = [one(costs, scope=key, seed="all", reference="verl") for key, _ in COSTS]
    for r in budget:
        x, y = map(float, (r["ref_gpu_h"], r["yu_gpu_h"]))
        assert math.isclose(x - y, float(r["saved_h"])) and math.isclose(
            1 - y / x, float(r["fraction"])
        )
    cold = [ratio(one(repeats, arm=a, seed="all"), "equal", "n") for a in PRIMARY]
    comparisons = [
        diagnostics(OLD, OLD.parent / "diagnosis210" / "train_signal.csv"),
        diagnostics(NEW, NEW / "train_signal.csv"),
    ]
    return d, metrics, budget, cold, comparisons


def badge(c, x, y, label, ok, width=158):
    c.box(x, y, width, 35, "#E4F4F0" if ok else "#FCEDE5", 8)
    c.text(
        x + width / 2,
        y + 24,
        label + ("通过" if ok else "未通过"),
        17,
        YU if ok else TRAIN,
        "middle",
        True,
    )


def quality_panel(c, metrics, d):
    c.box(30, 110, 1180, 354, r=16)
    c.text(58, 153, "第 200 步的留出集表现", 22, bold=True)
    c.text(356, 152, "每边 770 题 × 3 个种子，共 2,310 次预测", 17, MUTED)
    badge(c, 1026, 128, "非劣检验", d["noninferior"])
    for x, label, col in [
        (290, "原生 veRL", TUNED),
        (450, "Yu Pipeline", YU),
        (727, "Yu 减 veRL（百分点）", INK),
        (1040, "差值与 95% 配对区间", INK),
    ]:
        c.text(x, 194, label, 17, col, "middle", True)
    low = min(
        -5, math.floor(min(float(r[k]) for r in metrics for k in ("lo", "pp"))) - 1
    )
    high = max(
        4, math.ceil(max(float(r[k]) for r in metrics for k in ("hi", "pp"))) + 1
    )

    def scale(v):
        return 555 + 340 * (v - low) / (high - low)

    for tick in (low, 0, high):
        c.box(scale(tick), 210, 1, 164, FAINT if tick else "#95ACBD")
        c.text(scale(tick), 396, f"{tick:+d}" if tick else "0", 15, MUTED, "middle")
    c.data.append(
        f'<path d="M{scale(-2)} 210v164" stroke="{TRAIN}" stroke-width="2" stroke-dasharray="5 5"/>'
    )
    for i, (r, (_, label)) in enumerate(zip(metrics, QUALITY)):
        y = 231 + 61 * i
        c.text(58, y + 4, label, 19, bold=True)
        if i == 2:
            c.text(58, y + 24, "仅作诊断", 15, MUTED)
        for x, field, col in ((290, "ref_hits", TUNED), (450, "yu_hits", YU)):
            hit = int(r[field])
            c.text(x, y + 1, f"{hit / int(r['n']):.2%}", 21, col, "middle", True)
            c.text(x, y + 21, f"{hit:,} 次正确", 15, MUTED, "middle")
        lo, mid, hi = [float(r[k]) for k in ("lo", "pp", "hi")]
        col = MUTED if i == 2 else YU if lo > -2 else TRAIN
        c.box(scale(lo), y - 1, scale(hi) - scale(lo), 3, col)
        for v in (lo, hi):
            c.box(scale(v) - 1, y - 7, 2, 15, col)
        c.data.append(f'<circle cx="{scale(mid)}" cy="{y}" r="5.5" fill="{col}"/>')
        c.text(1040, y + 1, f"{mid:+.2f}", 21, col, "middle", True)
        lower = f"{lo:+.4f}" if abs(lo + 2) < 0.005 else f"{lo:+.2f}"
        c.text(1040, y + 22, f"[ {lower}, {hi:+.2f} ]", 16, MUTED, "middle")
    c.text(
        58,
        435,
        "联合成功、精确调用的区间下界均须高于 −2 个百分点（橙色虚线）。按 19 个任务与 3 个配对种子交叉重采样 20,000 次。",
        17,
        MUTED,
    )


def cost_panel(c, budget, cold, d):
    c.box(30, 480, 1180, 276, r=16)
    c.text(58, 522, "三个种子累计 GPU 小时", 22, bold=True)
    c.key(422, 521, TUNED, "原生 veRL")
    c.key(575, 521, YU, "Yu Pipeline")
    c.text(997, 521, "两项均须节省至少 50%", 17, MUTED, "end")
    badge(c, 1026, 497, "成本", d["halved"])
    width = 455 / max(float(r[k]) for r in budget for k in ("ref_gpu_h", "yu_gpu_h"))
    for i, (r, (_, title)) in enumerate(zip(budget, COSTS)):
        y = 547 + i * 63
        c.text(58, y + 27, title, 19, bold=True)
        for j, (key, col) in enumerate((("ref_gpu_h", TUNED), ("yu_gpu_h", YU))):
            value = float(r[key])
            c.box(203, y + 24 * j, value * width, 16, col, 3)
            c.text(
                215 + value * width, y + 14 + 24 * j, f"{value:.2f}", 17, col, bold=True
            )
        fraction = float(r["fraction"])
        c.text(
            955,
            y + 27,
            f"{'少用' if fraction >= 0 else '多用'} {abs(float(r['saved_h'])):.2f} GPU 小时",
            18,
            MUTED,
            "end",
        )
        c.text(
            1170,
            y + 27,
            f"{'节省' if fraction >= 0 else '增加'} {abs(fraction):.2%}",
            21,
            YU if fraction >= 0.5 else TRAIN,
            "end",
            True,
        )
    c.text(
        58, 678, "完整作业含启动、保存与退出。两种口径都排除公共离线评测。", 16, MUTED
    )
    c.box(58, 695, 1124, 1, FAINT)
    c.text(58, 732, "冷启动复评", 19, bold=True)
    c.text(210, 732, "反序加载终点权重，要求每条回答的 token 序列完全相同。", 17, MUTED)
    for j, (hits, n) in enumerate(cold):
        c.text(
            826 + 155 * j,
            732,
            f"{'veRL' if not j else 'Yu'}  {hits:,}/{n:,}",
            17,
            ARMS[j][2],
            "middle",
            True,
        )
    badge(c, 1070, 707, "", d["deterministic"], 110)


def diagnosis_panel(c, comparisons):
    c.box(30, 772, 1180, 591, r=16)
    c.text(58, 815, "各框架相对 P2-9 的变化", 22, bold=True)
    c.text(
        1175,
        814,
        "4+ 指至少四条用户消息。差值为 P2-10 减 P2-9，单位为百分点。",
        17,
        MUTED,
        "end",
    )
    for j, (_, title, col) in enumerate(ARMS):
        x = 313 + 438 * j
        c.box(x, 835, 428, 35, "#EAF0FB" if not j else "#E2F3EF", 6)
        c.text(x + 214, 859, title, 19, col, "middle", True)
        for pos, label in ((80, "P2-9"), (236, "P2-10"), (368, "变化")):
            c.text(x + pos, 895, label, 16, MUTED, "middle", True)
    c.text(58, 895, "指标与统计范围", 16, MUTED, bold=True)
    labels = [
        "留出集 4+ 计数命中率",
        "全程有效组占比",
        "全程 4+ 有效组占比",
        "末 40 步 4+ 计数命中率",
        "末 40 步 4+ 有效组占比",
        "末 40 步 4+ 零优势组占比",
        "末 40 步 4+ 同分且计数全错",
    ]
    for i, title in enumerate(labels):
        y = 924 + i * 51
        if i in (0, 6):
            c.box(46, y - 21, 1148, 49, "#F1F6F8", 6)
        else:
            c.box(56, y - 22, 1125, 1, FAINT)
        c.text(58, y + 10, title, 17, bold=i in (0, 6))
        for j, (a, _, col) in enumerate(ARMS):
            x = 313 + 438 * j
            rates = []
            for idx, stage in enumerate(comparisons):
                hit, n = stage[a][i]
                v = hit / n
                rates.append(v)
                center = x + 80 + 156 * idx
                c.text(
                    center, y + 1, f"{v:.2%}", 18, col if idx else INK, "middle", True
                )
                c.text(center, y + 21, f"{hit:,} / {n:,}", 15, MUTED, "middle")
            c.text(
                x + 368,
                y + 10,
                f"{100 * (rates[1] - rates[0]):+.2f}",
                18,
                INK,
                "middle",
                True,
            )
    c.text(
        58,
        1304,
        "计数命中按回答统计。每题四答，奖励有差异为有效组，同分为零优势组。末 40 步对应第 161–200 步。",
        16,
        MUTED,
    )
    c.text(
        58,
        1334,
        "末行分母是同期全部 4+ 题组，分子为奖励同分且计数全错的组数。跨轮比较用于诊断，不进入主判定。",
        16,
        MUTED,
    )


def chart(d, metrics, budget, cold, comparisons):
    c = Chart(
        1390,
        "P2-10   /   成本减半与终点质量的联合验收",
        "Qwen2.5-7B-Instruct    ·    6 × L40S    ·    3 个种子各 200 步    ·    原生 veRL 0.6.1 与 Yu",
    )
    badge(c, 982, 26, "综合验收", d["passed"], 196)
    quality_panel(c, metrics, d)
    cost_panel(c, budget, cold, d)
    diagnosis_panel(c, comparisons)
    return "\n".join(c.data + ["</g></svg>", ""])


if __name__ == "__main__":
    assert __debug__
    svg = chart(*inputs())
    ElementTree.fromstring(svg)
    target = NEW.parent / "comparison.svg"
    target.write_text(svg, encoding="utf-8")
    print(target)
