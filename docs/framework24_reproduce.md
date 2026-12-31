# 7B 六卡、24 步框架对照的复验方法

## 从训练记录重建

在仓库根目录运行，Python 3.10+，无需 GPU，不要用 -O 关闭断言。

```bash
python3 -m experiments.framework_report
python3 -m experiments.framework_chart
```

[题序生成器](../experiments/framework_plan.py)用上轮 pool 的已完成奖励重放选题，检查每个槽位，从 [192 题原始数据](../results/long/rows.json)重建 576 个题位。只写出题目、固定输入和标准答案。三套训练不会读取上轮生成的回答或梯度，也不从上轮终点继续训练。[顺序文件](../results/framework24/order.json)保留原始题号，位置从 0 起算。为避免重复保存大文件，生成的 results/framework24/rows.json 不随仓库提交。

[汇总程序](../experiments/framework_report.py)核对数据、题序、初始 LoRA 和逐答记录的 SHA-256，验证每步的题序、样本数、梯度范数、训练耗时及设备号。slime 还检查版本 0–24 的摘要。Yu 另检查每组的实际分派、反传数、每次更新摘要和生成区间。veRL 使用原始控制台记录核对每步平均奖励、有效长度和更新。未导出 veRL 每步的参数权重，无法跨框架验证逐参数一致。

## 服务器重训

使用[上一轮框架环境](long_reproduce.md)中的 vLLM 0.10.1.1 V0、PyTorch 2.7.1+cu126、Transformers 4.57.6、PEFT 0.18.0、Ray 2.49.2，并按原方法准备 long/adapter。固定 [veRL 0.6.1](https://github.com/volcengine/verl/tree/d62da4950573d7a4b7ef2362337952e7ab59e78d) 与 [slime 0.2.0](https://github.com/THUDM/slime/tree/91acef0f8b47816c984be30f99ee48bb4e48d167)。运行目录要有输入文件与上轮 pool 的 config.json、steps.jsonl。使用独立的新输出目录，已有结果先归档。启动器拒绝覆盖同名作业。一次只运行一组。

```bash
export MODEL=/path/to/Qwen2.5-7B-Instruct
export VERL_SRC=/path/to/verl-v0.6.1
export SLIME_SRC=/path/to/slime-v0.2.0
export SLIME_TRAIN="$SLIME_SRC/train.py"
export CUDA_VISIBLE_DEVICES=0,1,3,4,5,7
export PYTHONPATH="$PWD:$VERL_SRC:$SLIME_SRC:${PYTHONPATH:-}"
sha256sum -c results/long/inputs.sha256
for arm in verl slime yu; do
  bash experiments/run_framework24.sh "$arm" || exit 1
  CUDA_VISIBLE_DEVICES='' python3 -m experiments.framework_export "$arm" || exit 1
done
python3 -m experiments.framework_report
python3 -m experiments.framework_chart
```

[统一启动器](../experiments/run_framework24.sh)先调用模型输入校验和题序校验。六张卡均预检空闲显存，作业运行中触发低显存保护时只终止本轮子进程。六卡编号也是汇总程序的复核条件，换主机要对应调整。复跑应比较吞吐区间与各项分母，不应要求不同硬件或不同 GPU 执行路径逐 token 一致。

## 配置和计时

- Qwen2.5-7B-Instruct，BF16，Q/V LoRA rank 8、alpha 16，2,523,136 个可训练参数。24 步，每步 24 题各 4 答，96 条回答对应一次 AdamW 更新，学习率 1e-5、权重衰减 0、梯度裁剪 1。按回答先对 token 求均值，再按全局 96 条取均值。无 KL、熵正则。组内二元奖励减均值并除以样本标准差加 1e-6。
- 六路 vLLM TP1、CUDA Graph、前缀缓存与分块预填充，显存预算参数 0.42，每引擎最多 32 个并发序列，每步实际提交 16 个。768 token 输入，温度 1，top-p 1，禁用 top-k，生成到 EOS 或 256 token。沿用 vLLM 引擎种子 0，无逐请求 seed 覆盖。输入从航空轨迹截取，奖励要求第一个闭合工具调用的名称和参数与目标 JSON 相等，不执行工具。闭合后的生成也计入预算。
- [veRL 启动参数](../results/framework24/verl/overrides.yaml)调用官方 main_ppo，使用 Ray、FSDP 分片组 3、vLLM 同步采样，每卡微批 4。仅通过数据集和奖励接口提供任务。耗时直接取 timing_s/step。gen 包括角色切换与生成前权重同步，old 和 train 分别取 old_log_prob 和 update_actor。最后一次更新后没有额外强制下一轮生成。发布列的 0 表示未独立计时。
- [slime 适配](../experiments/long_slime_patch.py)在项目私有目录中核对上游源码指纹，接入 [LoRA、vLLM 和适配器热更新](../experiments/long_slime.py)。保留 train.py 同步循环、Ray 放置组、RolloutManager、奖励归一化、FSDP2 Actor、打包、旧概率、PPO 损失、优化器和逐轮权重更新。采用单机六卡 FSDP2、每卡微批 4。适配中另有 SDPA 块对角掩码、独立 LoRA 分片、分块统计熵和可选依赖处理。每轮从生成前到权重发布后计时。生成含 vLLM level 1 休眠，发布含唤醒。旧概率取 rank 0 的 perf/log_probs_time，训练列为其余训练与调度时间。
- [Yu](../experiments/dispatch.py)每卡常驻一个推理引擎与一个训练副本，按同题四答分组。每个有效组作为一个训练任务，按未完成队列负载跨卡分派。树形注意力共享前缀，跳过零优势组前后向，保留原始全局分母。每步只做一次同策略更新，因此旧概率用本次 log prob 的 detach 值，不能直接用于多轮 PPO 或跨版本采样。训练列为生成结束后的等待和归约更新，已重叠的前后向不重复加和。每步包括六个引擎确认 LoRA 新版本。
- 排除模型加载、CUDA Graph 捕获、程序退出与额外评估。吞吐分母为全部 24 步累计时间，分子为实际回答 token、回答数或有效组数。time_ratio 为基线总秒数除以 Yu 总秒数，tokens_ratio 和 mixed_ratio 则为 Yu 吞吐除以基线吞吐。gpu_hours 为训练秒数乘 6 再除 3600。job_peak_MiB 为 200 ms 轮询可见的单卡峰值，包含初始化与退出。window_busy_pct 为按训练时间窗口估计的六卡平均忙碌率，不代表 MFU。窗口末端取末步日志修改时间，veRL 用最后一次奖励落盘时间加末步剩余时间估计，存在采样误差。
- [独立复核](../experiments/framework_export.py)在服务器上重新解析工具调用。veRL 以奖励回调拿到的文本为准，slime 和 Yu 重新解码生成 token。audit.jsonl 每条依次保存题位、命中、回答长度、文本摘要和原始题号。veRL 的逐答长度为空，按框架记录的每步平均有效长度乘 96 还原总 token。原始日志和权重保留在服务器，仓库的逐答摘要用于查配对关系，无法由摘要反推出原文。
