"""Offline training-input coverage and P2-9 replay only, no model projections."""

from experiments.p2_chart import BASE, FAINT, INK, MUTED, TRAIN, YU, Chart
from experiments.p210_plan import OUT, PREV, rows, verify_inputs
from experiments.r2_stats import save


def coverage():
    result = []
    for name, z in (("P2-9", rows("mix", PREV)), ("P2-10", rows("mix"))):
        for kind in ("as_recorded", "projection", "split"):

            def mode(x):
                if x["mode"] == "split":
                    return "split"
                return "projection" if x["mode"] == "project_long" else "as_recorded"

            part = [t for t in z if int(t["turns"]) >= 4 and mode(t) == kind]
            result.append(
                {
                    "stage": name,
                    "kind": kind,
                    "slots": len(part),
                    "prefixes": len({r["history"] for r in part}),
                    "tasks": len({r["task"] for r in part}),
                }
            )
    return result


def chart(data):
    c = Chart(
        769,
        "P2-10    /    同样 4,800 个训练位置，哪些值得替换？",
        "训练输入与 P2-9 日志回放    ·    选题依据与训练预算    ·    评测集与奖励保持不变",
    )
    c.box(30, 110, 1180, 258, r=16)
    c.text(57, 151, "至少 4 条用户消息的训练位置", 22, bold=True)
    c.key(502, 151, BASE, "原始对话")
    c.key(678, 151, YU, "仅精简工具返回")
    c.key(928, 151, "#C4D2E9", "人工拆分用户消息")
    for j, name in enumerate(("P2-9", "P2-10")):
        y = 183 + 62 * j
        c.text(60, y + 27, name, 18, bold=True)
        x = 160
        for t, col, fg in zip(
            [z for z in data if z["stage"] == name],
            (BASE, YU, "#C4D2E9"),
            ("white", "white", INK),
        ):
            n = t["slots"]
            if n:
                c.box(x, y, n * 1.53, 40, col, 4)
                c.text(x + n * 1.53 / 2, y + 27, str(n), 18, fg, "middle", True)
                x += n * 1.53
        c.text(x + 15, y + 27, f"{round((x - 160) / 1.53)} 个", 18, INK, bold=True)
    c.text(
        59,
        335,
        "排除人工拆分后，真实用户消息边界覆盖 9 → 50 条不同前缀，涉及 2 → 6 个训练任务。",
        18,
        MUTED,
    )
    c.box(30, 386, 1180, 300, r=16)
    c.text(57, 427, "回看旧训练，选中的位置有多少四答全对？", 22, bold=True)
    c.text(
        58,
        465,
        "种子 271000 提供筛选信息。另两个种子分别回放原生 veRL 和 Yu 的历史分数，每种方法共 844 组。",
        17,
        MUTED,
    )
    replay = {r["plan"]: r for r in rows("replay") if r["arm"] == r["seed"] == "all"}
    for j, (k, name, color) in enumerate(
        [("repeat", "只按重复次数", BASE), ("selected", "重复且两边已答对", YU)]
    ):
        y = 497 + 62 * j
        c.text(58, y + 26, name, 18, bold=True)
        c.box(244, y, 685, 37, FAINT, 5)
        rate = float(replay[k]["perfect_rate"])
        c.box(244, y, rate * 685, 37, color, 5)
        c.text(
            955,
            y + 26,
            f"{replay[k]['perfect']} / {replay[k]['n']}   {rate:.2%}",
            20,
            INK,
            bold=True,
        )
    c.text(
        59,
        651,
        "这项回放衡量对已学会题组的识别能力。替换后的有效组占比、模型效果和 GPU 小时见六卡实测。",
        17,
        TRAIN,
    )
    c.text(
        48,
        733,
        "共同预算    /    每种子 200 步 × 24 题 × 4 答，P2-10 每轮最多更换 10 题，另对短样本做相同的工具字段精简。",
        17,
        MUTED,
    )
    return "\n".join(c.data + ["</g></svg>", ""])


if __name__ == "__main__":
    verify_inputs()
    data = coverage()
    save(OUT.parent / "coverage.csv", data)
    (OUT.parent / "selection.svg").write_text(chart(data))
