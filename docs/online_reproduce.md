# 在线 GRPO 与有效采样实验复验

## 从原始记录重算

在仓库根目录使用 Python 3.10+，保持断言开启。以下命令只需标准库。

```bash
python3 -m experiments.online_report results/online
python3 -m experiments.online_chart results/online
```

[汇总程序](../experiments/online_report.py) 从 veRL 的逐步指标和逐条奖励重建命中率、混合组和各阶段耗时，并检查六卡运行的训练版本、分组顺序、跨进程数据、更新后参数摘要以及配对结果。[时间线](../experiments/online_chart.py) 选取每种调度第一轮第 3 步，使用同步 CUDA 后的主机时间戳。图中不同卡的区间不能相加当作墙钟时间。

- 每个 v 开头的结果目录中，overrides.yaml 保存实际传入的 Hydra 覆盖项，steps.txt 是 Ray 控制台每步输出，engine.txt 摘录初始化和进度，scores.jsonl 逐行记录训练提示索引与二元奖励。gpu.csv 是完整进程生命周期内每约 200 ms 的整卡读数，含加载与空闲。上游可能重复输出日志，汇总必须恰好 8 步和 1,536 条打分。
- paired/rank*.jsonl 和 focus/rank*.jsonl 记录每卡每步。batch 的每条记录由提示索引、4×8 个生成 ID 和 4 个奖励组成。before、after 是展平后的可训练参数 SHA-256。发送端与接收端均记一份，统计生成只计发送端。rollout 含生成、打分、发起非阻塞发送，backward 含前后向，reduce_step 含梯度与有效 token 数归约、裁剪和优化器。publish_barrier 只取最后一个进程准备完到所有进程同步结束的尾部。检查摘要、验证和写日志都在步计时之后。
- budget/ 下保存 7B 新采样的每条回答、旧策略 logprob、工具名、解析和完整 JSON 奖励。排序只使用 [先导采样](../results/seven/calls/) 及各自已完成轮次的得分。重新逐轮演算采样计划并核对实际分卡 ID，核实计划可由历史分数重建。采样中间传递得分的 .feedback 文件可以由 JSON 恢复，不需要提交。
- [验证程序](../experiments/verify_online.py) 使用本地模型分词器重新打分自研路径的全部输出。veRL 的原始 token 未导出，独立校验范围仅为样本索引、分数和控制台均值。

## 在训练服务器重跑

按[原六卡环境](six_reproduce.md)准备模型、LoRA、encoded.json、veRL 0.6.1 和 slime 0.2.0 源码路径。1.5B 权重及训练数据的 SHA-256 见 [inputs.sha256](../results/six/inputs.sha256)，7B 见 [model.sha256](../results/seven/model.sha256)。6 张空闲 L40S 单机运行，按实际卡号相应修改汇总脚本中的 CARDS。原实验使用 PyTorch 2.7.1+cu126、Transformers 4.57.6、PEFT 0.18.0、Ray 2.49.2、vLLM 0.10.1.1。完整 veRL 进程需要在同一环境可导入 vLLM、Ray 和 veRL，额外装有 torchdata 0.11.0、grpcio 1.74.0、xxhash 3.5.0、tabulate 0.9.0。禁用外部日志上报。Ray 使用本地实例，不能占用其他用户的集群。

在新的实验目录中运行，所有命令均从仓库根目录执行。保留 results/seven/calls 和 results/online/rows.json。输出目录已存在时启动器拒绝覆盖。以下环境变量按实际路径设置。自研实现使用预分词的同一训练集，可用 `BENCH_ROWS=/tmp/rebuilt.json python3 -m experiments.online_data` 重建，并和 rows.json 比对。

```bash
export BASE=/path/to/bench-1219
export VERL_SRC=/path/to/verl-v0.6.1 SLIME_SRC=/path/to/slime-v0.2.0
export MODEL=/path/to/Qwen2.5-1.5B-Instruct SEVEN_MODEL=/path/to/Qwen2.5-7B-Instruct
export PYTHONPATH="$PWD:$VERL_SRC:$SLIME_SRC:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0,1,3,4,5,7 TZ=UTC
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false TORCH_COMPILE_DISABLE=1
export HF_HUB_OFFLINE=1 OUT=outputs/online
mkdir -p "$OUT"
cp results/online/rows.json "$OUT/"

# 在 veRL + vLLM 环境按顺序运行，各次启动新的本地 Ray
run_verl() {
    local tag=$1
    shift
    bash experiments/run_verl_online.sh "$OUT/$tag" "$@" > "$OUT/$tag.log" 2>&1 || return 1
}
run_verl v2
resident=(actor_rollout_ref.rollout.load_format=safetensors
          actor_rollout_ref.rollout.layered_summon=true
          actor_rollout_ref.rollout.free_cache_engine=false
          actor_rollout_ref.actor.fsdp_config.fsdp_size=2
          actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8
          actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8)
run_verl v4 "${resident[@]}"
python3 experiments/verl_temperature.py "$VERL_SRC" "$OUT/compat-src"
VERL_SRC="$PWD/$OUT/compat-src" PYTHONPATH="$PWD/$OUT/compat-src:$PYTHONPATH" run_verl v7 "${resident[@]}" \
    actor_rollout_ref.rollout.calculate_log_probs=true \
    algorithm.rollout_correction.bypass_mode=true \
    actor_rollout_ref.actor.policy_loss._target_=experiments.verl_config.BypassPolicyLossConfig \
    +actor_rollout_ref.actor.policy_loss.rollout_correction=null

# 在训练环境中运行
bash experiments/run_six.sh paired live
bash experiments/run_six.sh focus live --adaptive --arms serial,overlap,colocate

# 在 vLLM 环境中运行，六个 TP=1 离线引擎
MODEL="$SEVEN_MODEL" bash experiments/run_six_vllm.sh budget budget

python3 -m experiments.online_report "$OUT"
python3 -m experiments.online_chart "$OUT"
CUDA_VISIBLE_DEVICES='' python3 -m unittest discover -s tests -v
```

含模型的逐条复核默认读取 results/online。复核自定义输出时用 `python3 -c 'from pathlib import Path; from experiments.verify_online import check; check(Path("outputs/online"))'`。复跑只应要求同一程序内的调度配对一致，跨次运行的底层库和不同采样引擎不保证产生相同序列。

## 计时与正确性

每轮 8 次真实更新，每次从当前参数采样。veRL 用 timing_s/step，自研用所有进程最早的同步后起点和最晚的同步后终点。两者均包含生成、奖励、策略更新和模型切换或权重发布，排除进程启动、模型加载、外部环境交互、检查点和验证。保留全程均值，主表另列相同的第 3–8 步，避免一次性 CUDA 初始化和编译影响。两边生成器、训练并行方式、微批和计时边界有差别，不能推导算法收益或长期收敛。

自研与 veRL 在单轮单 minibatch 路径均以当前训练 logprob 的 detach 为旧概率计算裁剪比值。仅适用于整批前模型版本不变、单次优化的场景。训练损失按全局有效回答 token 数归一，不因过滤零优势组而改变分母。答案包含首个 EOS，忽略之后的 token。对空微批也参加通信和优化器步骤。生成与训练由 Gloo 点对点传输，NCCL 对训练卡梯度求和，并将展平后的 LoRA 广播给全部副本。不允许跨更新的策略滞后。

## 实验中的失败和修正

- v1 在预训练适配器之外重复指定了列表形式的 target_modules，OmegaConf 字段需要字符串。移除覆盖项后由适配器配置决定 Q/V。v2 完整运行，但 dummy 加载时首步会先同步基座，不能保证首个 rollout 已带入适配器。v2 只用于瓶颈分析。
- v3 使用 fsdp_size=1，PyTorch 退化到 NO_SHARD，上游 compute_log_prob 调用 reshard 断言失败。v4 改为每组两张卡并在 vLLM 开始前加载 safetensors。失败的运行都没有参与汇总。
- 早期 3+3 调试时发现非连续切片不能直接 view，已改为 reshape。后续试跑里即使给定相同种子和首批生成，BF16 参数摘要仍然不同。正式对比统一开启 torch.use_deterministic_algorithms 和 CUBLAS_WORKSPACE_CONFIG，严格比较同一调度实验各步的生成、奖励和参数。启用确定性计算有性能开销，早期试跑的数据未纳入主表。
- v5 使用原版 bypass_mode 时，apply_rollout_correction 在打分后向 PolicyLossConfig 写入缺失字段，触发 ConfigKeyError。v6 通过 [Hydra 配置子类](../experiments/verl_config.py) 把该字段加入结构，不修改计算函数。启动器已补充逐步日志提取，实际记录用相同字段从 Ray 日志提取。
- v6 通过了打分，但跳过重算时缺少 Actor 所需的温度，报 KeyError。v7 只对私有副本的 ray_trainer.py 增加一行，将配置的温度 1 传给该分支的 batch.meta_info。原始 SHA-256 为 423b50445817f6d788fd1a6a3894f448d951f09e3aea8f7db71f8c1dc64b836b，修改后为 a24fee3f7ccc1a60c155c74e8630bf29a8f02e24ac15aa99df5e3fba67e12415。该对照与原版 v4 分列。
