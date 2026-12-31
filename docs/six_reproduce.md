# 六卡实验复验

## 在已有记录上重算

在 Yu-RL-Pipeline 根目录执行。Python 3.10+ 即可，汇总与绘图只用标准库。保持 assert 开启。

```bash
python3 experiments/six_report.py results/six
python3 experiments/six_chart.py results/six
```

[汇总程序](../experiments/six_report.py) 要求每组包含全部进程并完成三轮。相同物理卡数核对提示词摘要。每轮同一采样器逐一比对实际生成、旧 logprob、命中数和混合组数。跨路径和不同卡数比对重排后训练输入、旧 logprob、优势三份张量摘要。仅在同一训练运行内要求不同 GPU 的参数变化摘要相同。三种子重复只衡量当前短程任务，不能据此声称多步 RL 收敛。

- sampling 和 batch 记录 Transformers 与共享前缀实现。native 对应离线 vLLM。rank 文件保留生成 ID、二元分数及 tensor 摘要。原始提示词来自同一编码库，未写入 GPU 日志。
- cycle 是六卡同步采集至策略更新。scale1、scale2、scale3 改变卡数，固定全局工作量。每个 rank 的 start、generated、middle、end 分别为起点、生成和评分完成、重排训练输入完成、最后更新完成。使用相同主机时钟，取各卡最早开始与最晚结束。logprob 从抽样分布取得，生成耗时含取出目标 logprob、文本打分和数据整理。
- 时间戳以 UTC 对齐 gpu.csv。每次试验的 GPU 忙碌率为先按卡平均、再对各卡取平均。更新阶段常短于一秒，单独看 update_busy_pct 容易受驱动时间窗影响。peak_mib 在训练记录中只测更新阶段，max_collect_mib 单列采集峰值。vLLM 预分配 KV 池，未把其整卡驻留量与 PyTorch 峰值分配混比。
- 一次采样处理固定的 192 个历史，按顺序复制三份后连续分卡，每份独立取样。每轮种子偏移 10,000，HF 各批种子随全局批起点变化。vLLM 每个提示单独派生种子。不同引擎不保证逐字一致。旧策略对数概率、有效训练组的配对只在同采样器下成立。
- 输出表格中的 mean_s 是三轮墙钟均值，mean_gpu_s 为卡数乘均值，train_tps 和 sample_tps 分别是所有轮次的有效训练回答 token 和生成 token 除以对应总秒数。mixed_per_s 是混合组数除以采集时间。effective_per_s 是混合组数除以整轮时间。GPU 计时包含阶段边界同步。

## 重新采集

先按[数据与环境准备](reproduce.md)和[上游 Actor 版本](actor_benchmark.md)准备模型、适配器、依赖与固定版本源码。核对[输入哈希](../results/six/inputs.sha256)和[训练环境](../results/six/runtime.txt)。模型输入文件在 MODEL 下。BASE 下需要 encoded.json 和 results/dual-balanced-137/adapter。若沿用 run.sh 的目录布局，将其产出的 dual-balanced-137 放在 BASE/results/ 下。vLLM 使用独立的 0.10.1.1 运行环境。训练与离线推理都使用 Transformers 4.57.6、PyTorch 2.7.1+cu126、PEFT 0.18.0。复跑应当使用新的输出目录。

```bash
export MODEL=/path/to/Qwen2.5-1.5B-Instruct BASE=/path/to/bench-1219
export VERL_SRC=/path/to/verl-v0.6.1 SLIME_SRC=/path/to/slime-v0.2.0
export OUT=outputs/six-rerun CUDA_VISIBLE_DEVICES=0,1,3,4,5,7
export TZ=UTC
bash experiments/run_six.sh sampling six_rollout
bash experiments/run_six.sh cycle six_cycle
CUDA_VISIBLE_DEVICES=0 bash experiments/run_six.sh scale1 six_cycle --paths tree-4/shared-16
CUDA_VISIBLE_DEVICES=1,3 bash experiments/run_six.sh scale2 six_cycle --paths tree-4/shared-16
CUDA_VISIBLE_DEVICES=4,5,7 bash experiments/run_six.sh scale3 six_cycle --paths tree-4/shared-16
bash experiments/run_six.sh batch six_rollout --arms shared-32,shared-48,shared-96
# 在 vLLM 环境下执行以下命令，保留同样的模型、BASE、OUT 和六卡设置
bash experiments/run_six_vllm.sh
python3 experiments/six_report.py "$OUT"
python3 experiments/six_chart.py "$OUT"
```

原实验三条 scale 命令在独立设备上并发，以上命令默认顺序复跑。脚本在启动前连续检查三次空闲显存，任一卡低于 44,000 MiB 时退出。运行中如果低于 5,500 MiB，只停止本次作业的进程组。vLLM 每个进程独占一张卡、TP=1、本地加载同一 LoRA、开启自动前缀缓存、eager 模式、最大并发序列 128、调度 token 预算 16,384。每轮每个测试条件前清缓存，提交 16 或 96 个提示词，n=4，返回采样 token 的 logprob。未测试在线排队和模型权重热更新。

[分布式采集训练](../experiments/six_cycle.py) · [采样与基线](../experiments/six_rollout.py) · [原生 vLLM](../experiments/six_vllm.py) · [尾批补偿与梯度累积](../tau2_rl_pipeline/group_batch.py)
