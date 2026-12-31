# 六卡 P1 复现实验

[结果与限制](p1.md) · [计划](plan.md) · [P0 环境与基线](r2.md#复现与计时)

## 本地核验

在仓库根目录运行 `python3 -m experiments.p1_verify`，仅需 Python 标准库。它检查[文件摘要](../results/p1/report/checks.sha256)、672 个训练步的计时和回答数、梯度门槛、各种子的达标成本、3,840 条去标识评测记录及配对翻转。实际重放工具调用或重做模型训练需要下述服务器环境。

## 前置数据

使用 P0 原服务器环境、Qwen2.5-7B-Instruct BF16、vLLM 0.10.1.1 V0、Ray、PyTorch 与 PEFT。加载 P0 的 `MODEL`、`P0_DATA`、`VERL_SRC`、`PYTHONPATH` 等变量。基线与共享版串行运行，训练时只令六张指定 L40S 可见。启动前连续 3 次检查每卡至少空闲 44,000 MiB，运行时低于 5,500 MiB 会终止子作业。检查当前资源后再选卡。该次设备号为 0、1、3、4、5、7。

- 沿用 `results/long/inputs.sha256`、`long/adapter`、`results/long/rows.json`、`long/p0/eval_bank.json` 和 `results/p0` 的固定任务表与摘要。
- 梯度回放使用 P0 原生 veRL A 组的 `long/r2/A-shards` 及 `results/r2/A/scores.jsonl`。长跑对照读取 `results/r2/p4`，多轮评测加载 P0 四种配置的三个第 200 步适配器。适配器、模拟数据库、原始训练轨迹与多轮对话留在服务器。仓库提供去标识的逐步和逐题结果，只有这些 CSV 时不能重放训练。
- `AIR_TAU` 指向带有 `src/tau2` 与 `data/tau2` 的 τ² 源码目录，在同级 `deps` 或 Python 环境安装相应依赖。数据、工具代码、提示策略和评分器摘要见[冻结清单](../results/p1/report/air_protocol.json)。脚本仅调用离线工具白名单。

## 执行顺序

以下命令用于带上述原始输入、P1 输出目录为空的服务器副本。短测、长跑、留出评估和多轮评测依次使用同一组六卡。若复算已有实验，直接调用后面的汇总命令，保留已有日志和任务清单。

```bash
export CUDA_VISIBLE_DEVICES=0,1,3,4,5,7
export VLLM_USE_V1=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_NO_USAGE_STATS=1
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=true RAY_ADDRESS=local RAY_USAGE_STATS_ENABLED=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_CUMEM_ENABLE=0 OMP_NUM_THREADS=1
bash experiments/p1_train.sh short
CUDA_VISIBLE_DEVICES='' python3 -m experiments.p1_air
CUDA_VISIBLE_DEVICES='' python3 -m experiments.p1_eval oracle
bash experiments/p1_train.sh long
bash experiments/p1_train.sh prefix
python3 experiments/guard.py python3 -u -m experiments.p1_eval run
CUDA_VISIBLE_DEVICES='' python3 -m experiments.p1_air_stats verify
```

- 24 步的三组依次为原样、`--share-mlp --shared-probes` 和只调整生成进程分配器的 `--ipc-allocator`。均使用种子 271000、引擎种子 0。每步 24 题 × 4 答，768 token 输入，EOS 或 256 token 截止。共享版在计时完成后另做 24 步固定样本梯度回放。梯度验收按非零步均值，另报最差步。
- 200 步的三组共享版不带探针，题序种子 271000、271041、271097，引擎种子分别为 0、41、97。与 [P0-4](r2.md#p0-4) 的同题序原生、调优 veRL 和 Yu 均匀版逐种子比较。固定题序不保证每次在线生成完全相同。第 0 步起每 8 步在同一 616 条前缀上贪心解码，统计最后 424 条。两次连续命中至少 178 条按第二次计时，终点另算按目标 token 加权的 NLL。
- 训练秒数包括生成、评分、反传、归约、优化器和 LoRA 发布。训练 GPU 小时等于训练秒数除以 600。P1 的 `job_s` 为显存监控首尾时间差，含引擎启动、检查点和内置短验证，共享短测还含梯度探针。峰值为约 200 ms 间隔采样的整卡已用显存最大值，避免将两个进程中的共享映射重复计费。采样可能漏掉瞬时峰值。忙碌率只取训练窗口内的设备利用率均值。
- 复算训练统计会解码每条回答，校验停止规则、奖励、选题顺序、分派与反传组数，核对起始参数及六卡共享映射。多轮复算按消息顺序重新调用模拟器，检查请求、反馈、状态、终止原因与计分一致。去标识结果在 `results/p1/report`。

```bash
export CUDA_VISIBLE_DEVICES=''
python3 -m experiments.p1_stats long
python3 -m experiments.p1_prefix report
python3 -m experiments.p1_air_stats verify
python3 -m unittest discover -s tests
```

## 实现边界

[共享权重](../experiments/p1_share.py)只支持当前的单机 TP=1、28 层、非量化 BF16、仅 Q/V 训练配置。每张卡有一对 Ray actor，推理端先完成初始化，再将融合的 gate/up 与 down 投影通过 PyTorch CUDA IPC 传递给同卡训练端。训练端沿第 0 维拆 gate/up，对照 HF 权重逐元素核验，创建 84 个冻结视图。LoRA、梯度、AdamW、KV 缓存和其他层保留各自存储。每次作业在开始与结束时检查地址、版本、冻结状态和梯度缺失。训练端先释放映射，之后关闭所有者。进程间只读依靠程序约束，CUDA IPC 本身不提供只读权限。该实现依赖所用版本的权重布局、PyTorch 序列化接口及可导出的 CUDA 分配器。

## 多轮评测协议

[任务生成器](../experiments/p1_air.py)把原航空任务描述、两份蒸馏轨迹和 616 条旧前缀的解码内容及标签作为排除范围。按账号 ID、订单 ID 做忽略大小写的字面匹配，剔除出现过的目标。对候选未来航班按意图与订单 ID 的 SHA-256 排序，每个账号只选一张订单。冻结的 240 题只用于终点评估，未用于选超参数或训练步数。未排查底座预训练数据。五种意图共享一套对话模板，不能当成 240 种全新技能。

| 场景 | 选取条件与成功要求 |
|---|---|
| 行程查询 | 正确回答首段航班号及日期后，继续询问起点、去程终点和舱位。要求按顺序出现两座机场的 IATA 代码并含正确舱位，订单保持原状 |
| 退票 | 未起飞的商务舱。用户说明计划变化，核对退票意图，经确认后执行取消，核对退款记录与订单状态 |
| 撤回 | 同样先提出退票，询问确认时用户明确拒绝。不得写入，终态不变并回复保留预订 |
| 改名 | 单人订单。经确认后修改姓氏，保留名和生日，核对修改后的订单 |
| 加行李 | 免费额度用完且有已存信用卡。经确认后加一件行李，收费 50 美元，核对支付、总数与付费件数 |

[会话执行器](../experiments/p1_session.py)要求先成功调用查单工具并答对首段航班号和日期，再由脚本用户发出第二项请求。工具选择和参数由模型生成，一次只执行一个调用。涉及变更时先检查方案与确认请求，用户同意后才允许指定操作。错误或超出授权的写入请求会直接判失败并在执行前拦截。查询、方案、最终答复等每一阶段各至多允许一次补充提示。查询、确认、执行和最终回复均受统一次数上限约束。实际模拟器执行后比对完整数据库摘要与独立参考执行的目标摘要。转人工不算成功。每个会话隔离可写的用户和订单，其余对象通过工具白名单保持只读。

[统一推理](../experiments/p1_eval.py)使用六个独立的单卡 vLLM 引擎，每卡固定分配 40 题，贪心生成，每次模型回复最多 256 token，总上下文 8,192 token，每题最多 10 次模型回复。第 0 步只测一次，第 200 步比较原生 veRL、调优 veRL、Yu 均匀、Yu 加权、Yu 共享的三个训练种子。所有方法采用相同的六个工具、政策文本、聊天模板、脚本用户和评分规则。多轮任务没有按得分挑选检查点。

[复核与统计](../experiments/p1_air_stats.py)按固定五类比例，在每类内重抽账号，同时重抽配对训练种子，共 20,000 次，给出 95% 百分位区间。对初始模型的差值在三次训练中共用同一份初始预测。评测 GPU 小时取六卡同步开始到最慢卡结束的墙钟时间乘六再除 3,600，含切换适配器、模型推理、模拟器和评分。所有模型共用的启动与退出成本另计。训练与评估分别汇总。可在仓库根目录用 `python3 -m experiments.p1_chart` 从 CSV 重新生成对照图。

这是使用本地 τ² 航空数据库及工具的受控测试。包含多轮用户回复和真实工具反馈，用户使用确定性脚本。预约变更采用严格参数匹配、指定终态与文本规则，可能漏判同义表达，也可能放过局部表述错误。该分数不对应官方 τ² 榜单，也不证明其他领域的泛化能力。
