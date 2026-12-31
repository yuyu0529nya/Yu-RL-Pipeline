# Yu-RL-Pipeline

用 **Ray、vLLM 和 PyTorch** 在单机多卡上训练工具调用模型。在 GRPO 训练中，先完成生成的 GPU 可以接手其他卡的反向传播。项目测量这套调度能节省多少等待时间，并用独立留出集检查训练提速后的模型效果。

[六卡调度实验](docs/p32.md) · [与 veRL 的扩展性对比](docs/p31.md) · [八卡收敛评测](docs/p211.md) · [完整实验索引](docs/experiments.md) · [研究进度](docs/plan.md)

## 最新结果 · 六卡动态调度

在同一台 **6 × NVIDIA L40S** 上运行 Qwen2.5-7B-Instruct、BF16、Q/V LoRA。新旧两版 Yu 各运行 **3 个种子 × 24 步**，每步 24 题、每题生成 4 条回答，回答上限 1,280 token。两版均从同一权重启动，每个种子固定题序、奖励、采样方式和学习率日程。

| 指标 | 重新运行的上一版 | 动态调度 + 减少填充 | 变化 |
|---|---:|---:|---:|
| 训练循环吞吐，回答 token/s | 1,628.80 | **1,825.51** | **+12.08%** |
| P95 步耗时 | 41.16 秒 | **36.47 秒** | **−11.39%** |
| 生成结束后的反传等待 | 16.92 秒 | **12.92 秒** | **−23.59%** |
| 全作业 GPU 利用率 | 80.78% | **84.22%** | **+3.44 个百分点** |
| 单卡峰值显存 | 38.38 GiB | 38.38 GiB | 持平 |
| 三个种子的全作业 GPU 小时 | 4.936 | 4.423 | −10.39% |

**收益来自哪里？** 旧版会提前把剩余任务分到各张卡，先做完的卡无法再接手其他卡的排队任务。新版让空闲卡每次从全局队列领取一组反传，同时根据实际回答长度跳过冻结前馈层的填充计算。六个推理副本都确认新权重后，下一步才开始采样。

在逐 token 相同的独立对照中，只改调度提高吞吐 4.55%，只减少填充提高 6.93%。如果在同一张卡上提前反传，等待还能降至 7.93 秒，但生成多花 3.86 秒，吞吐反而比跨卡接手低 1.33%。因此保留跨卡接手方案。

[查看三种子数据](results/p32/report/pooled.csv) · [逐项消融](results/p32/report/comparison.csv) · [每卡监控](results/p32/report/gpu.csv) · [下载交互时间线](results/p32/timeline.html)

在 GitHub 文件页下载 `timeline.html` 后用浏览器打开。可离线切换 12 组对照及每组 24 个训练步，点选任务查看就绪时间、来源和耗时。

![六卡动态调度的三种子结果、时间分解和逐项消融](results/p32/comparison.svg)

## 与原生 veRL 的对比

下列各行是独立实验。吞吐均为训练循环内的回答 token/s，含生成、打分、反传、更新和权重发布。不同实验的加速比不能相乘。上面的六卡调度实验单独复测了两版 Yu。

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
| 在线 GRPO | [训练入口](experiments/p32_yu.py) · [跨卡任务队列](experiments/p32_route.py) · [按实际长度计算前馈层](experiments/p32_compact.py) |
| 显存复用 | [CUDA IPC 共享冻结权重](experiments/p1_share.py) · [双份与共享对照](docs/p1.md)，单卡峰值 37.84 → 27.28 GiB |
| 解码算子 | [Triton 投影](experiments/p23_expand.py) · [CUDA GEMV](experiments/p24_gemv.cu) · [小批量 GEMM](experiments/p25_mma.cu) · [在线消融](docs/p25.md) |
| 数值与采样 | [有序梯度归约](experiments/p15_order.py) · [同步与异步逐步核验](docs/p15.md) · [分层抽样](experiments/p211_sampler.py) · [固定批次梯度检查](experiments/p32_probe.py) |
| 评测与复算 | [训练与评测协议](results/p32/report/protocol.json) · [逐组任务](results/p32/report/tasks.csv) · [复算脚本](experiments/p32_report.py) · [测试](tests/) |

## 快速核验

在仓库根目录用 Python 3.12 复算已发布的汇总数据。这三条命令只用标准库，无需 GPU、模型权重或 API 密钥。

```bash
python3 -m experiments.p32_report --verify
python3 -m experiments.p211_report p31 --verify
python3 -m experiments.p211_report p211 --verify
```

完整单元测试需要安装项目依赖。GPU 重跑另需模型、原始训练输入和对应版本的运行环境，详见[六卡重跑说明](docs/p32.md#如何复核和重跑)和[历史实验复现入口](docs/experiments.md)。

```bash
python3 -m pip install -e '.[bench,dev]'
python3 -m unittest discover -s tests
```

## 来源与许可

基于 [Jarrod Barnes 的 Tau2-RL-Pipeline](https://github.com/jbarnes850/Tau2-RL-Pipeline/tree/c0d434b453719e149aac70452325f6e04ac086cf) 扩展，沿用 [Apache-2.0](LICENSE)。保留上游的 slime、Megatron、SGLang 接口。本文报告的 Yu 实验使用独立的 PyTorch、Transformers、PEFT 和 vLLM 训练路径。上游原始模型和实验结果见[原项目说明](https://github.com/jbarnes850/Tau2-RL-Pipeline#results)。
