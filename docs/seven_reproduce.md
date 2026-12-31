# 如何复验 7B 变长 GRPO 实验

## 本地核验

在仓库根目录执行下列命令，使用 Python 3.10 及以上即可，不需要 GPU 或模型。不要传 -O，校验使用 assert。

```bash
python3 -m experiments.seven_report results/seven
python3 -m experiments.seven_chart results/seven
```

[汇总脚本](../experiments/seven_report.py) 检查 576 个训练提示、96 个留出提示、任务隔离、4 条分支、目标长度与旧策略概率的对齐。逐轮检查 6 个 rank 的初始权重、采样文件哈希、样本覆盖、逐步分配和更新后参数变化摘要。不同实现允许 BF16 数值差异。每个训练 epoch 的 66 个有效组均参与一次。三个 epoch 各自从相同初值重新训练。第一次运行得到的结果均已保存在 [results/seven](../results/seven/)。

| 文件 | 用途 |
|---|---|
| calls/requests.json | 公共对话的源行、位置、任务、提示 token 和参考工具调用 |
| calls/rank*.json | 原生 vLLM 采样 ID、每个 token 的旧 logprob、三种打分 |
| update/ 和 compare/ | 每卡逐次计时、实际训练顺序、留出集评估、显存和 GPU 采样 |
| audit.json | 训练集统计、文件校验值、训练前验证指标与路径间参数变化余弦 |
| groups.csv | 有效组 ID、各分支长度、不同实现的实际输入位置数 |
| runs.csv 和 summary.csv | 每次运行与三轮汇总，时间单位为秒，step 指标为毫秒 |
| verification.txt | 在模型环境中从编码库重建提示、逐条重新评分的核验输出 |

## 冻结采样后重新训练

先按[六卡环境说明](six_reproduce.md)准备 veRL v0.6.1、slime v0.2.0 和训练环境。切换到 Qwen2.5-7B-Instruct，检查[模型哈希](../results/seven/model.sha256)。7B 从基座新建 LoRA，无需 1.5B 的 SFT 适配器。通用启动器仍传入 1.5B 的 adapter 路径占位，seven.py 不读取它。使用新目录，保留原始运行。单机六张空闲 L40S，按本机分配修改卡号时需一并更新报告的物理卡核验。监控脚本每 200 ms 读取 nvidia-smi，准备阶段要求连续三次至少 44,000 MiB 空闲，运行中低于 5,500 MiB 会停止当前进程组。

```bash
export MODEL=/path/to/Qwen2.5-7B-Instruct
export BASE=/path/to/bench-1219
export VERL_SRC=/path/to/verl-v0.6.1 SLIME_SRC=/path/to/slime-v0.2.0
export OUT=outputs/seven-rerun CUDA_VISIBLE_DEVICES=0,1,3,4,5,7 TZ=UTC
mkdir -p "$OUT"
cp -R results/seven/calls "$OUT/"
python3 -m experiments.verify_calls "$OUT/calls"
bash experiments/run_six.sh update seven --calls "$OUT/calls"
bash experiments/run_six.sh compare seven --calls "$OUT/calls" \
  --arms verl-bucket4,trie-ckpt,trie,verl-fast1,slime-bucket1
python3 -m experiments.seven_report "$OUT"
python3 -m experiments.seven_chart "$OUT"
```

要重新生成样本，使用独立的 vLLM 0.10.1.1 环境，以上复制 calls 的步骤替换为以下命令，完成后切回训练环境。每个进程仅可见一张 GPU，TP=1，开启前缀缓存和 eager 模式，最大序列 1,792，调度 token 预算 8,192，最大并发 96。离线输入已经分词。HF 与 vLLM 环境的分词器、权重和公开数据必须一致。

```bash
bash experiments/run_six_vllm.sh calls tool_calls
```

[生成程序](../experiments/tool_calls.py) 读取公开航空对话的 encoded.json，SHA-256 为 2e6b290af0613c8f4dc9591f6ffb7c79adc0e58b0a1e49e788f98d22d7b800e7。采样随机性可能改变混合组数量，若新采样组数不能被 6 整除，训练程序只使用前面完整的六组批次，报告会区分 available_mixed 与 used。发表的这次运行没有舍弃混合组。

## 如何理解时间和显存

- 采样只有一次。6 份模型各自处理 96 个提示，预热后清空前缀缓存，时间覆盖批量生成、获取旧 logprob、解码和打分，排除加载与分词。之后所有训练重放这一次采样，不执行在线权重发布。不能把两阶段秒数相加宣称整套系统加速。
- 每轮训练计时包含输入布局和掩码构建、模型前后向、求损失、DDP 梯度通信、裁剪、AdamW 和同步。原始训练张量已经放在 GPU。排除分词、排序计划、两步预热、重置、离线验证和写文件。记录各卡 start 的最小值到 end 的最大值，step P95 使用每步最晚完成时刻之差的最近秩。
- 训练吞吐分子只计混合组中有效回答 token。每条回答先按真实长度对 token 损失求均值，再按回答平均。显存取各卡各轮 PyTorch max_memory_allocated 的最大值，含模型和训练张量，不含缓存保留与驱动。GPU 秒为卡数乘墙钟秒。GPU 忙碌率按卡、轮依次平均 utilization.gpu，不等于 MFU。
- 已执行的校验包括 [test_policy.py](../tests/test_policy.py) 中的小模型概率与梯度对照。运行 CUDA_VISIBLE_DEVICES='' python3 -m unittest discover -s tests -v 可在训练环境复测。训练数据不同于验证参考答案，验证只用教师强制下的下一个 token。
