"""Render 7B ablations with baselines grouped by the actual DDP ordering."""

import csv
import sys
from pathlib import Path


def chart(folder):
    with (folder / "summary.csv").open() as stream:
        data = {r["arm"]: r for r in csv.DictReader(stream)}
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="612" viewBox="0 0 1120 612" role="img" aria-label="7B 变长 GRPO 更新路径对比">',
        '<rect width="1120" height="612" rx="18" fill="#f5f8fc"/>',
        '<g font-family="Inter,Arial,PingFang SC,Noto Sans CJK SC,sans-serif">',
    ]

    def text(x, y, value, size=16, weight=400, color="#183146", align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{align}">{value}</text>'
        )

    def rect(x, y, w, h, c):
        svg.append(
            f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{c}" rx="3"/>'
        )

    text(30, 45, "变长工具调用的 GRPO 更新耗时", 26, 700)
    text(
        30,
        76,
        "Qwen2.5-7B-Instruct    /    6 × L40S    /    每轮 11,800 个有效回答 token    /    三轮平均",
        17,
        400,
        "#50657a",
    )
    for x, label in [
        (30, "实现与训练设置"),
        (296, "每轮耗时，越短越好"),
        (803, "秒"),
        (947, "token/s"),
        (1084, "峰值 GiB/卡"),
    ]:
        text(x, 120, label, 16, 600, "#496175", "start" if x < 300 else "end")
    rows = [
        ("verl4", "veRL Actor"),
        ("selected", "仅投影回答附近位置"),
        ("padded", "共享历史，保留填充"),
        ("packed", "共享历史，去除填充"),
        ("fast", "去除填充，关闭重算"),
        ("verl-bucket4", "veRL Actor"),
        ("trie-ckpt", "前缀树，开启重算"),
        ("bucket", "去除填充，关闭重算"),
        ("trie", "前缀树，关闭重算"),
    ]
    scale = 425 / max(float(data[k]["seconds"]) for k, _ in rows)
    for index, (key, label) in enumerate(rows):
        y = 181 + 38 * index + (44 if index >= 5 else 0)
        if index in (0, 5):
            rect(26, y - 45, 1067, 29, "#e3ebf4")
            text(
                37,
                y - 25,
                "按种子随机分组" if index == 0 else "按长度分组，各方法共用逐卡顺序",
                15,
                600,
                "#2b4764",
            )
        d = data[key]
        text(33, y + 12, label, 16)
        rect(
            296,
            y - 4,
            scale * float(d["seconds"]),
            21,
            "#6685aa" if key.startswith("verl") else "#078478",
        )
        for x, v in [
            (803, format(float(d["seconds"]), ".2f")),
            (947, format(float(d["tps"]), ",.0f")),
            (1084, format(float(d["peak_mib"]) / 1024, ".2f")),
        ]:
            text(x, y + 12, v, 17, 600, "#183146", "end")
    text(
        30,
        584,
        "每卡微批 4。未标注的路径开启激活重算。用同一份冻结采样记录，计时不含生成、预热和验证。",
        16,
        400,
        "#50657a",
    )
    (folder / "comparison.svg").write_text("\n".join(svg + ["</g></svg>"]) + "\n")


if __name__ == "__main__":
    chart(Path(sys.argv[1]))
