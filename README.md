# Yu-RL-Pipeline

用 **Ray、vLLM 和 PyTorch** 在单机多卡上训练工具调用模型。在 GRPO 训练中，先完成生成的 GPU 可以接手其他卡的反向传播。项目测量这套调度能节省多少等待时间，并用独立留出集检查训练提速后的模型效果。

[架构与技术报告](docs/system.md) · [P5 断点恢复](docs/p5.md) · [六卡性能实测](docs/p34.md) · [通信诊断](docs/p33.md) · [六卡调度实验](docs/p32.md) · [与 veRL 的扩展性对比](docs/p31.md) · [八卡收敛评测](docs/p211.md) · [完整实验索引](docs/experiments.md) · [研究进度](docs/plan.md)

## 最新结果 · 六卡长回答在线 GRPO

在同一台 **6 × NVIDIA L40S** 上运行 Qwen2.5-7B-Instruct、BF16、Q/V LoRA rank 8。三组各跑 **3 个种子 × 24 步**，每步 24 题 × 4 答，回答上限 1,280 token，实测均长约 650 token。每个种子固定初始权重、题序、奖励、学习率日程和停止规则。原生 veRL 和 Yu 采用各自的采样与更新实现。

| 指标 | 原生 veRL | 上一版 Yu | 当前 Yu |
|---|---:|---:|---:|
| 训练循环吞吐，回答 token/s | 872.03 | 1,848.41 | **2,075.22** |
| P95 步耗时，秒 | 78.63 | 36.54 | **32.63** |
| 每秒有效题组 | 0.2875 | 0.6080 | **0.6824** |
| 全作业 GPU 小时 | 9.006 | 4.406 | **3.946** |
| 全作业 GPU 利用率 | 90.72% | 84.35% | 84.27% |
| 单卡峰值显存，GiB | 24.55 | 38.38 | 35.20 |
| 第 24 步留出联合成功率 | 10.65% | 11.30% | 12.16% |

**相对本轮重跑的上一版，训练吞吐提升 12.27%，P95 缩短 10.71%。** 使用长回答的有效位置缩小注意力和前馈计算范围，保留共享的 Q/K/V 输入、LoRA 梯度归约次序和完整损失分母。生成结束后的反传等待从 12.72 降到 8.78 秒。独立回放 477 个真实题组，12.04 亿个 LoRA 梯度元素全部一致。

固定回答后，单改生成提高吞吐 1.20%，单改反传提高 10.28%。三种子主实验里，平均生成窗口从 21.05 增至 21.20 秒。生成仍是最大瓶颈。[此前的动态调度实验](docs/p32.md)和[同步消融](docs/p33.md)分别记录了跨卡接手的收益和提前通信的代价。

**相对原生 veRL，训练吞吐为 2.38 倍，固定步数全作业少用 56.18% GPU 小时。** 单卡峰值显存多 10.65 GiB。第 24 步用 770 条留出题 × 3 种子评测，联合成功率差 +1.52 个百分点，95% 区间 [−0.48, +3.46]。这是短程训练对照，未证明长期质量非劣或等质量成本节省。

[完整报告与限制](docs/p34.md) · [逐作业指标](results/p34/report/performance.csv) · [配对与消融](results/p34/report/pairs.csv) · [留出复评](results/p34/report/held_pairs.csv) · [六卡交互时间线](results/p34/timeline.html)

下载 `timeline.html` 后可离线查看 8 组对照，每组 24 个训练步。点选任务查看来源、就绪时刻和耗时。

![六卡在线训练吞吐、步耗时与留出评测](results/p34/comparison.svg)

## P5 · 训练中断后能否接着跑

在 6 × L40S 上用 7B 模型和确定性投影做单种子对照。连续组跑满 6 步，中断组在第 4 步提交前模拟故障，从第 3 步恢复，只重算未提交的第 4 步。**恢复后的 288 条回答及奖励全部一致**，全程 6 步裁剪后 LoRA 梯度、参数、AdamW 和采样随机流摘要全部匹配。从故障到重新提交用了 109.56 秒，连续组每步额外检查和保存状态平均用时 0.149 秒。

[恢复实验与适用范围](docs/p5.md) · [逐步证据](results/p5/report/steps.jsonl) · [实测成本](results/p5/report/summary.json)

## 与原生 veRL 的对比

下列各行是独立实验。吞吐均为训练循环内的回答 token/s，含生成、打分、反传、更新和权重发布。不同实验的加速比不能相乘。上面的六卡主实验重新运行了三组训练。

| 工作负载 | 原生 veRL 0.6.1 | Yu | 对比结果 |
|---|---:|---:|---|
| [六卡短回答](docs/p1.md) · 上限 256 token，3 种子各 200 步 | 452.5 | 1,815.9 | 共享版相对原生 **4.02×**，相对调优 veRL **2.53×**，均取逐种子倍率中位数 |
| [单卡至六卡扩展](docs/p31.md) · 固定全局批量，每档 24 步 | 873.00 | 1,683.55 | 六卡吞吐 **1.93×**，相对各自单卡的扩展效率 48.2% → **71.9%** |
| [八卡长回答](docs/p211.md) · 上限 1,280 token，3 种子各 200 步 | 1,357.64 | 2,330.54 | 分层采样版 P95 步耗时 59.99 → 37.75 秒，全作业 GPU 小时减少 **41.20%** |

**模型效果与资源成本。** 八卡长回答实验中，留出集联合成功率为原生 veRL 53.59%、普通 Yu 58.53%、分层 Yu 54.76%。预先选定的分层版相对 veRL 的差值为 +1.17 个百分点，95% 区间为 [−3.03, +5.01]，下界低于预设的 −2 个百分点。该实验未证明最终质量非劣，单卡峰值显存也从 23.34 增至 38.45 GiB。按固定步数节省的 GPU 小时不能解释为达到同等效果的成本节省。

[八卡逐项质量与成本](docs/p211.md) · [早期 veRL、slime 适配版与 Yu 三方对照](docs/framework24.md) · [所有实验及适用范围](docs/experiments.md)

## 代码导览

| 主题 | 实现与验证 |
|---|---|
| 可靠性 | [可恢复训练](experiments/p5_online.py) · [原子提交与恢复](experiments/p5_checkpoint.py) · [进度监控](experiments/p5_monitor.py) · [故障注入与核验](docs/p5.md) |
| 在线 GRPO | [训练入口](experiments/p34_yu.py) · [跨层缩窗](experiments/p34_span.py) · [跨卡任务队列](experiments/p32_route.py) · [按实际长度计算前馈层](experiments/p32_compact.py) |
| 显存复用 | [CUDA IPC 共享冻结权重](experiments/p1_share.py) · [双份与共享对照](docs/p1.md)，单卡峰值 37.84 → 27.28 GiB |
| 解码算子 | [Triton 投影](experiments/p23_expand.py) · [CUDA GEMV](experiments/p24_gemv.cu) · [小批量 GEMM](experiments/p25_mma.cu) · [16 请求投影](experiments/p34_gate.cu) · [词表投影](experiments/p34_vocab.cu) · [在线消融](docs/p25.md) |
| 数值与采样 | [有序梯度归约](experiments/p15_order.py) · [同步与异步逐步核验](docs/p15.md) · [分层抽样](experiments/p211_sampler.py) · [固定批次梯度检查](experiments/p34_probe.py) |
| 评测与复算 | [训练与评测协议](results/p34/report/protocol.json) · [逐组任务](results/p34/report/tasks.csv) · [复算脚本](experiments/p34_report.py) · [测试](tests/) |

## 快速核验

在仓库根目录用 Python 3.12 一次完成校验清单检查、文档本地文件链接检查和 P5、P3、P2-11 的指标复算。只用标准库，无需 GPU、模型或 API 密钥。加 `--quick` 可以跳过 P2 和 P3 的历史指标复算。

```bash
python3.12 scripts/verify_release.py
```

完整单元测试需要安装项目依赖。GPU 重跑另需模型、原始训练输入和对应版本的运行环境，详见[六卡重跑说明](docs/p34.md#复核与重跑)和[历史实验复现入口](docs/experiments.md)。

```bash
python3 -m pip install -e '.[bench,dev]'
python3 -m unittest discover -s tests
```

## 来源与许可

基于 [Jarrod Barnes 的 Tau2-RL-Pipeline](https://github.com/jbarnes850/Tau2-RL-Pipeline/tree/c0d434b453719e149aac70452325f6e04ac086cf) 扩展，沿用 [Apache-2.0](LICENSE)。保留上游的 slime、Megatron、SGLang 接口。本文报告的 Yu 实验使用独立的 PyTorch、Transformers、PEFT 和 vLLM 训练路径。上游原始模型和实验结果见[原项目说明](https://github.com/jbarnes850/Tau2-RL-Pipeline#results)。
