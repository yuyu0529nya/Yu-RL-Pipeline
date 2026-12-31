# 7B 在线 GRPO 复验

## 从已有记录重算

运行下列命令前，先切到项目根目录，使用 Python 3.10 或更高版本并保持断言开启。重算只用标准库。每一行 8 步结果后跟同一次运行的第 3–8 步，后者用于检查首轮影响。每步 24 题、每题 4 条。命中率分母是回答数，混合率分母是题数，吞吐分母是各步总秒数。

```bash
python3 -m experiments.long_report verl yu slime2 slime_sleep serial stream
python3 -m experiments.long_pair
python3 -m experiments.long_chart
```

- [输入指纹](../results/long/inputs.sha256)和[模型指纹](../results/seven/model.sha256)用于检查数据与初始权重。192 个不同的训练前缀按原始次序切批，另存 48 个按任务隔离的前缀，不参与训练，只用于训练结束后的贪心评测。任务来自[航空工具调用数据](../experiments/tool_calls.py)。长对话只保留工具名开头前的最后 768 个 token，包含工具调用起始模板。
- [奖励实现](../experiments/long_data.py)拼回固定开头，解析第一个闭合的工具调用并比较整个 JSON 对象。缺字段、参数不符、未闭合或 JSON 无法解析都算错。闭合后的内容仍参与生成与优化。模型按 EOS 停止或到 256 token。日志中达到上限的回答可能恰好在该位置结束。
- veRL 的时间取框架内部的 timing_s/step，生成时间含角色切换，更新包含优化器。原始文本留在服务器，导出时复算每条奖励，保留索引、奖励和文本 SHA-256。汇总用框架记录的有效长度还原 token 数。逐条文本摘要无法还原原始 token 序列。
- 端到端时间指热启动后的每个在线训练步，从当前策略采样一直到更新及对应权重切换。包含首步，排除 Ray 启动、模型加载和作业退出。显存和利用率来自每 200 ms 采样的 nvidia-smi，取整个进程生命周期的六卡单卡最大值与所有观测平均值，包含初始化和退出。窗口均值 window_busy_pct 只对估计的训练时段求平均，以最后一个 steps.jsonl 写入时间减去各步用时定位。veRL 改用最后一次奖励落盘时间，加上末步总耗时减生成时间估计结束点，可能存在亚秒级偏差。作业均值 job_busy_pct 含加载与退出。采样峰值可能漏掉短暂分配。利用率不可当作 MFU，旧版 veRL 的 MFU 估算也无法反映树形打包实际执行的计算量。

## 服务器复跑

依赖沿用[六卡在线实验](online_reproduce.md)。PyTorch 2.7.1+cu126、Transformers 4.57.6、PEFT 0.18.0、Ray 2.49.2、vLLM 0.10.1.1 V0。在独立目录运行，保留 results/seven/calls/requests.json 和 results/long/rows.json，先将已有各项输出移到单独的归档目录，启动器会拒绝覆盖。一次只运行一个作业。请按实际设备填写 CUDA_VISIBLE_DEVICES，并对应调整报告中的卡号检查。守护进程在启动前连续检查三次每卡至少 44,000 MiB 可用，运行中低于 5,500 MiB 时终止本次作业。

```bash
export MODEL=/path/to/Qwen2.5-7B-Instruct
export VERL_SRC=/path/to/verl-v0.6.1 SLIME_SRC=/path/to/slime-v0.2.0
export CUDA_VISIBLE_DEVICES=0,1,3,4,5,7
export PYTHONPATH="$PWD:$VERL_SRC:$SLIME_SRC:${PYTHONPATH:-}"
mkdir -p long results/long
CUDA_VISIBLE_DEVICES='' python3 -m experiments.long_data
sha256sum -c results/long/inputs.sha256
bash experiments/run_verl_long.sh results/long/verl
python3 experiments/long_verl.py "$VERL_SRC" long/yu-src
PYTHONPATH="$PWD/long/yu-src:$PYTHONPATH" bash experiments/run_verl_long.sh results/long/yu
for arm in verl yu; do
  CUDA_VISIBLE_DEVICES='' python3 -m experiments.long_export results/long/$arm
done
```

[原生 veRL](https://github.com/volcengine/verl/blob/d62da4950573d7a4b7ef2362337952e7ab59e78d/verl/trainer/main_ppo.py)与 Yu 使用相同启动参数。脚本仅在私有副本中替换两处逻辑，先校验上游源码摘要。单次 on-policy 更新中，原生 actor 直接以本次 log prob 的 detach 值作为旧策略，旧策略重算仅提供额外诊断。优化路径去掉该重算及相应熵诊断，保留打分、优势和更新。关闭 KL、熵正则、重要性修正，仅 1 个 minibatch、1 个 epoch，才能使用这个简化。多轮 PPO、跨版本采样、含辅助损失的配置需重新推导。

[更新实现](../experiments/long_update.py)在六卡交换 token、长度和优势后，将混合奖励组按轮转分配。单组用前缀树和四维因果掩码隔离不同分支，按回答先求 token 平均；局部求和除以 16，再由 FSDP 六卡平均，分母等于原始 96 条。各卡前后向调用次数以零权重组补齐，全零步也执行 AdamW。不能把保留样本数作为新分母。

## slime 与独立 Yu 运行路径

[slime 0.2.0](https://github.com/THUDM/slime/blob/91acef0f8b47816c984be30f99ee48bb4e48d167/train.py)使用私有副本。保留 train.py 的同步循环、Ray placement group、RolloutManager、组内奖励标准化、FSDPTrainRayActor、原生序列打包与旧策略重算、PPO 损失、AdamW 和权重更新调用。[适配脚本](../experiments/long_slime_patch.py)替换依赖 SGLang 的启动配置、路由、权重传递及未用的可选依赖。每张卡一个 vLLM 引擎，一个 FSDP2 训练进程，DP 6、CP 1。训练时按分段位置构造块对角因果掩码，避免 SDPA 打包序列互相看见。LoRA 以 FP32 单独分片，基础模型 BF16。禁用选择性 log-softmax 的编译，跳过除以 1，熵系数为零的诊断分块计算。首次未分块运行在旧概率计算期间触发 5,500 MiB 保护阈值，不计入比较。

[权重发布](../experiments/long_slime.py)在所有训练 rank 收集可训练张量，rank 0 写入 PEFT 格式，六个引擎逐版本清除前缀缓存并热加载。首次发布逐张量对照初始权重，后续每次等待六个确认。计时从 generate 调用前开始，到该轮完成训练、清理、发布后结束，包含最后一次发布。slime 保留完整的控制流与 FSDP 更新，推理后端和 LoRA 支持已改动，结论不能外推到原版 SGLang 或 Megatron。

[独立 Yu](../experiments/long_live.py)复用相同 vLLM 引擎。每卡常驻一份 BF16 基础模型，仅归约可训练的 2,523,136 个 LoRA 参数梯度。同步版等待所有引擎完成后才开始处理，异步版按返回顺序在本卡启动前后向。两版均等六卡梯度求和、AdamW、权重摘要核对、保存和六个推理进程完成发布后才开始下一步。按同一主机单调时钟计算六张卡生成区间并集与有效前后向区间并集的交集，包含 CPU 工作，不代表 GPU 内核同时运行。训练列为最后一批返回后的训练尾部加梯度归约与更新，前段重叠时间已计入生成窗口。

```bash
python3 experiments/long_slime_patch.py "$SLIME_SRC" "$SLIME_SRC/train.py" long/current-s
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SLIME_MICRO=2 bash experiments/run_slime_long.sh results/long/slime2
bash experiments/run_live_long.sh results/long/stream stream
LONG_EVAL=stream,slime2,serial bash experiments/run_live_long.sh results/long/serial serial
unset PYTORCH_CUDA_ALLOC_CONF
SLIME_SLEEP=1 SLIME_MICRO=4 SLIME_EVAL=1 bash experiments/run_slime_long.sh results/long/slime_sleep
python3 experiments/long_trace.py verl yu slime2 slime_sleep serial stream
```

第二次尝试仍用每卡微批 4，分块熵计算后旧策略重算用时 8 秒，训练反传时观测到单卡占用 41,139 MiB，触发同一保护。常驻推理的 slime 运行每卡微批设为 2，梯度累积后仍是全局 96 条。GPU 采样文件含作业全程，控制台、逐条明文及版本权重只放在服务器。原生 veRL 每卡微批 4，FSDP 分片组大小 3；slime 使用六卡 FSDP2。所有运行都在同一台服务器串行执行，不能将框架、分片和常驻策略的综合差值全部归因于单一优化。

微批 4 的 slime_sleep 配置采用 vLLM level 1 休眠。生成后将模型权重搬到 CPU 并释放 KV 缓存，发布时唤醒。休眠计入生成，唤醒计入发布。旧概率时间取训练端 rank 0 的 perf/log_probs_time，从驱动测得的 train 中扣除该时间，余下包括实际更新及少量调度时间。

附加留出验证放在同步版及微批 4 版的训练循环结束后。使用相同的 48 个留出前缀、贪心解码、最大长度 256 和同一 JSON 奖励。验证不进入训练步计时，若在同一作业中执行则 GPU 作业全程采样包括验证。训练步期间的温度为 1，二者不能混为同一准确率。
