"""Generate a read-only status page from completed steps and audit caches."""

import json
import re
from datetime import datetime, timedelta, timezone
from html import escape

from experiments.p29_plan import EVALS, JOBS, LOG, ROOT, evaluations

LABELS = {
    "yu": "Yu 主方案",
    "verl": "原生 veRL",
    "data": "恢复原训练集",
    "lr": "固定学习率",
    "stock": "原生采样器",
}
NAMES = (
    "主评测",
    "重启引擎复评",
    "计数配对检查",
    "中间检查点",
    "P2-8 权重复评",
    "消融评测",
    "消融复评",
    "消融计数检查",
)


def read(path):
    return path.read_text().strip() if path.exists() else ""


def nsteps(name):
    path = ROOT / name / "steps.jsonl"
    if path.exists():
        with path.open("rb") as f:
            return sum(line.endswith(b"\n") for line in f)
    steps = re.findall(r"training/global_step:(\d+)", read(LOG / f"{name}.log"))
    return int(steps[-1]) if steps else 0


def main():
    now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")
    events = re.findall(r"^START (\S+)", read(LOG / "queue.log"), re.MULTILINE)
    run = events[-1] if events else ""
    final = read(LOG / "queue.exit")
    status = (
        "队列结束，另见验收报告"
        if final == "0"
        else "检查作业日志"
        if final
        else "队列已启动"
    )
    cells = []
    active = ""
    done = steps = 0
    parts = [0, 0]
    for j, (arm, s) in enumerate(JOBS):
        name = f"{arm}_{s}"
        rc = read(LOG / f"{name}.exit")
        k = 200 if rc == "0" else nsteps(name)
        cache = LOG / f"{name}_audit/cache.json"
        perf = hours = tail = "—"
        if cache.exists():
            r = json.loads(cache.read_text())["data"]["training"][0]
            perf, tail, hours = (
                f"{r['tok_s']:,.0f}",
                f"{r['p95']:.2f}",
                f"{r['monitor_s'] / 600:.2f}",
            )
        done += int(rc == "0")
        parts[int(j >= 6)] += int(rc == "0")
        steps += k
        flag = (
            "已复核"
            if cache.exists()
            else "完成"
            if rc == "0"
            else "需检查"
            if rc
            else "进行中"
            if run == name
            else "等待"
        )
        if flag == "进行中":
            active = f"{LABELS[arm]} · {s}　已完成 {k} / 200 步"
        cells.append(
            f'<tr class="{"active" if flag == "进行中" else ""}"><td>{LABELS[arm]}</td><td>{s}</td><td>{k}/200</td><td>{flag}</td><td>{perf}</td><td>{tail}</td><td>{hours}</td></tr>'
        )
    for m, title in zip(EVALS, NAMES):
        if m == run and not final:
            n = 0
            for path in (ROOT / m).glob("*.jsonl"):
                with path.open("rb") as f:
                    n += sum(line.endswith(b"\n") for line in f)
            active = f"{title}　已完成 {n} / {len(evaluations(m)) * 6} 个分片"
    if final:
        active = ""
    css = """
    *{box-sizing:border-box}body{background:#f1f6f8;margin:0 auto;max-width:1100px;color:#172f43;font:16px/1.6 system-ui,sans-serif;padding:30px}
    h1{font-size:26px}h2{font-size:20px;color:#007b71}small,p{color:#52677a}
    section{background:white;padding:20px 28px;margin:16px 0;border-radius:16px;overflow:auto}
    table{width:100%;border-collapse:collapse;font-size:15px;font-variant-numeric:tabular-nums;white-space:nowrap}
    th,td{border-bottom:1px solid #e0e9ee;text-align:right;padding:7px 10px}td:first-child,th:first-child{text-align:left}
    .active{color:#007569;background:#e0f4ef;font-weight:700}progress{width:100%;height:16px;accent-color:#007b71}
    """
    refresh = "" if final else '<meta http-equiv="refresh" content="90">'
    print(f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">{refresh}<meta name="viewport" content="width=device-width,initial-scale=1"><title>P2-9 训练进度</title><style>{css}</style></head>
    <body><small>P2-9　·　6 × L40S　·　Qwen2.5-7B-Instruct　·　北京时间 {now}</small>
    <h1>{escape(active or status)}</h1>
    <section><b>主对照 {parts[0]} / 6　　 消融 {parts[1]} / 9　　 已完成训练 {steps:,} / 3,000 步</b><progress max="3000" value="{steps}"></progress>
    <p>进度条只统计训练。评测另行排队。表中数值在每个作业完成并通过复核后显示。</p></section>
    <section><h2>逐作业实测</h2><table><thead><tr><th>训练组</th><th>种子</th><th>步数</th><th>状态</th><th>回答 token/s</th><th>P95 秒</th><th>全作业 GPU 小时</th></tr></thead>
    <tbody>{"".join(cells)}</tbody></table></section>
    <p>主检验使用第 200 步原始 770 条留出题。终点联合成功与工具调用的配对区间下界均需高于 −2 个百分点，并通过冷启动复评。完整成本和循环成本都需至少节省 50%。</p>
    <small>{"训练与评测队列已结束。本页保留最后一次快照。" if final else "正常连接时约三分钟同步一次。以顶部时间为准，六分钟以上未更新可能是连接中断。"}</small></body></html>""")


if __name__ == "__main__":
    main()
