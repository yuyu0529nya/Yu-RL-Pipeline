"""Render the verified December comparison as a standalone, offline HTML snapshot."""

from base64 import b64encode
from html import escape
from xml.etree import ElementTree

from experiments.p210_plan import OUT, PREV, read, rows
from experiments.p210_verify import verify_files

ROOT = OUT.parent
PROBE = ROOT.parent / "p210_probe"


def chart(name, alt):
    raw = (ROOT / f"{name}.svg").read_bytes()
    ElementTree.fromstring(raw)
    return f'<div class="chart"><img alt="{escape(alt)}" src="data:image/svg+xml;base64,{b64encode(raw).decode()}"></div>'


def table(header, body):
    columns = "".join(f"<th>{escape(h)}</th>" for h in header)
    lines = "".join(
        "<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in line) + "</tr>"
        for line in body
    )
    return f'<div class="scroll"><table><thead><tr>{columns}</tr></thead><tbody>{lines}</tbody></table></div>'


def ablations():
    labels = {
        "verl": "原生 veRL",
        "yu": "Yu 主方案",
        "data": "恢复原训练数据",
        "lr": "恒定学习率",
        "stock": "恢复原生采样器",
    }
    r = {(z["arm"], z["turns"]): z for z in rows("by_count", PREV)}
    jobs = {z["arm"]: float(z["gpu_h"]) for z in rows("full_jobs", PREV)}
    b = {
        z["arm"]: z["both"] for z in rows("stress_summary", PREV) if z["seed"] == "all"
    }
    body = []
    for a, name in labels.items():
        z = r[a, "all"]
        body.append(
            [
                name,
                f"{jobs[a]:.2f}",
                z["joint"],
                z["call"],
                z["correct"],
                r[a, "4+"]["correct"],
                b[a],
            ]
        )
    return table(
        [
            "配置",
            "GPU 小时",
            "联合成功",
            "精确调用",
            "计数",
            "4+ 计数",
            "拆分前后均数对",
        ],
        body,
    )


def probe():
    b = {
        (r["arm"], r["turns"], r["mode"]): r
        for r in rows("replay_summary", PROBE)
        if r["seed"] == "all"
    }
    body = []
    for arm, band, title in [
        ("verl", "all", "veRL"),
        ("yu", "all", "Yu"),
        ("yu", "1", "Yu · 单条消息"),
        ("yu", "4+", "Yu · 至少 4 条"),
    ]:
        x, y = [b[arm, band, m] for m in ("iid", "strata")]
        body.append(
            [
                title,
                x["groups"],
                *[
                    x[k] + " → " + y[k]
                    for k in (
                        "effective",
                        "flat_all_wrong",
                        "mixed_count",
                        "joint_hits",
                    )
                ],
            ]
        )
    return table(
        [
            "权重来源",
            "总组数",
            "有效组",
            "同分计数全错",
            "计数有对有错",
            "联合通过回答",
        ],
        body,
    )


def main():
    verify_files(OUT)
    d = read(OUT / "verdict.json")
    assert d["halved"] and d["deterministic"] and not d["noninferior"]
    assert round(d["savings"]["job"] * 100, 2) == 53.32
    assert round(d["lower_pp"]["joint"], 2) == -6.25
    brief = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>在线 GRPO｜六卡对照与八卡采样实验</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#eff4f6;color:#153148;font:16px/1.75 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}}
main{{max-width:1100px;margin:auto;padding:30px 20px 55px}}header,section{{padding:clamp(18px,3vw,34px);background:white;border-radius:19px;margin:0 0 19px}}header{{background:#112d42;color:white}}
small{{font-size:14px;letter-spacing:.05em;color:#6cdad0}}h1{{font-size:clamp(25px,3.8vw,40px);line-height:1.35;margin:14px 0}}h2{{margin:4px 0 12px;font-size:23px;line-height:1.5}}p{{margin:10px 0}}header p{{color:#d3e5ed}}
nav{{display:flex;flex-wrap:wrap;gap:10px 24px;margin:18px 0 0}}a{{color:#86e3d9;text-decoration:underline;text-underline-offset:5px}}
.scroll,.chart{{overflow:auto}}table{{border-collapse:collapse;text-align:right;font-size:15px;width:100%;white-space:nowrap}}td,th{{padding:10px 14px;border-bottom:1px solid #dae3ea}}th{{background:#eff5f6}}td:first-child,th:first-child{{text-align:left}}tr:nth-child(2) td{{color:#007667;font-weight:650}}.chart img{{width:100%;min-width:800px;display:block}}.note{{color:#466076;font-size:14px}}b{{color:#086c63}}footer{{color:#546a80;font-size:14px}}
@media print{{nav{{display:none}}body{{background:white}}.chart{{break-before:page}}.chart img{{min-width:0;max-height:94vh;object-fit:contain}}section{{break-inside:avoid}}}}
</style></head><body><main><header><small>YU-RL-PIPELINE　／　2026.12.29　／　QWEN2.5-7B-INSTRUCT</small>
<h1>固定步数省下 53.32% GPU 小时<br>终点质量未通过非劣检验</h1>
<p>六卡在线 GRPO，原生 veRL 0.6.1 和 Yu 各 3 个种子 × 200 步。Yu 三个种子的联合成功数分别少 33、13、5 条。现有结果无法证明达到相同效果能省下一半 GPU 小时。</p>
<nav><a href="#gate">六卡验收</a><a href="#curve">收敛与误差</a><a href="#extra">八卡采样</a><a href="#controls">P2-9 消融</a></nav></header>
<section id="gate"><h2>六卡同条件训练</h2>
{table(["训练指标", "原生 veRL", "Yu", "变化"], [["全作业 GPU 小时", "73.995", "34.544", "−53.32%"], ["训练回答 token/s", "1,073", "2,201", "2.05 倍"], ["P95 步耗时", "77.06 秒", "40.66 秒", "−47.24%"], ["每秒非零优势组", "0.1586", "0.3317", "2.09 倍"], ["平均回答长度", "821.24", "784.14", "−4.52%"], ["峰值显存 / 卡", "24.55 GiB", "38.49 GiB", "+13.94 GiB"], ["平均 GPU 利用率", "93.34%", "83.88%", "−9.46 个百分点"]])}
<p>每步 24 题 × 4 答。Yu 回答较短，按每百万回答 token 计费，全作业仍节省 51.11%。固定生成预算下，每秒有效组更多，但每批有效组占比从 48.55% 降到 47.26%。</p>
<p class="note">全作业含启动、训练、保存和退出，未计入共享的历史选题材料、试跑、公共评测和附加实验。若双方从零准备相同题序、各自加上 35.24 GPU 小时，成本节省约为 36.12%。</p></section>
{chart("comparison", "非劣检验、成本及相对上一轮的训练统计")}
<section id="curve"><h2>多消息更准，短对话退步</h2>
<p><b>对齐上一轮的 219 个多消息训练位置，</b>Yu 末 40 步四答计数全错且同分的组从 115 降到 36。但全程所有题中，这类组从 1,632 增至 1,801。单消息题在最后 80 步计数命中 0/1,032。</p>
<p>第 200 步，Yu 相对同轮 veRL 在一条和两条用户消息的题上分别少通过 28、47 条，在三条及以上分别多通过 13、11 条。联合成功总计少 51 条。联合成功要求精确调用及参数、历史消息数及工具列表、正文长度和十段结构全部过关。</p></section>
{chart("convergence", "七个检查点的联合通过率和分桶计数命中率")}
<section id="extra"><h2>八卡附加实验　独立采样 → 分层采样</h2>
<p>在六份固定终点权重上各取相同 210 个训练前缀，每题四答，合计 10,080 条完整回答。两种方法均固定 JSON 开头，并在 0–9 的数字条件分布上抽样。分层方法从随机起点等间隔取四个位置，降低抽到重复数字的机会。</p>
{probe()}
<p>Yu 有效组占比从 32.54% 提高到 38.41%，但单条消息时计数仍为 0/252。只在数字相同的成对位置复用同一整条回答，以独立采样或分层采样作为共同来源，Yu 的有效组分别为 205 → 249 和 204 → 242。</p>
<p class="note">固定终点回放单独使用 2.95 GPU 小时，含两卡概率探针及重试。未更新权重，不能推断新采样方式的最终模型质量。四答相关性可能改变 GRPO 梯度。</p></section>
<section id="controls"><h2>P2-9　恢复后的三项消融</h2>
{ablations()}
<p class="note">联合成功、精确调用与计数的分母均为 2,310，至少四条消息的计数分母为 198，拆分前后均答对的分母为 2,244。五组独立训练完成，三项消融相对主方案的联合差值区间均跨零。</p></section>
<footer>数据来自本地复核后的 P2-9、P2-10 及独立抽样实验。19 个留出任务此前已用于诊断。各轮使用同一留出集，不重复累加样本量。</footer></main></body></html>"""
    (ROOT / "summary.html").write_text(brief, encoding="utf-8")


if __name__ == "__main__":
    main()
