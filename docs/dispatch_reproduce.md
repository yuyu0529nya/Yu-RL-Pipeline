# 六卡调度与有效采样复验

## 已有数据

在仓库根目录使用 Python 3.10+ 和标准库，可从逐组 token ID、奖励和计时重新生成 CSV 与 SVG。保持断言开启。

```bash
python3 -m experiments.dispatch_report eager graph priority async pool
python3 -m experiments.dispatch_chart
```

[汇总程序](../experiments/dispatch_report.py)逐步回放采样决策，核对输入指纹、每步分组、前后向次数、梯度有效性、模型摘要、回答摘要及六卡时间窗口。[交叉核对](../results/dispatch/checks.json)列出两两同位置前缀、生成序列、奖励、更新后权重相同的数量。若选题不同，同位置匹配数只表示轨迹是否一致。留出题用同一输入和贪心解码，按索引记录训练前后正确数、救回和带错的题。

## 从模型重新跑

复用[7B 在线环境](long_reproduce.md)中确定的模型、PEFT 初始适配器、results/long/rows.json 和软件版本。需要一台有 6 张空闲 L40S 的服务器，实验使用第 0、1、3、4、5、7 号卡。换设备编号时同步更新汇总程序的卡号检查。选用本地独立 Ray 实例。请在无同名输出的目录中按顺序启动，驱动不会覆盖已有目录。

```bash
export MODEL=/path/to/Qwen2.5-7B-Instruct
export CUDA_VISIBLE_DEVICES=0,1,3,4,5,7
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
sha256sum -c results/long/inputs.sha256
bash experiments/run_dispatch.sh eager --logs
bash experiments/run_dispatch.sh graph --graphs --logs
bash experiments/run_dispatch.sh priority --graphs --logs --adaptive
bash experiments/run_dispatch.sh async --graphs --logs --adaptive --mode async
bash experiments/run_dispatch.sh pool --graphs --logs --adaptive --mode pool
CUDA_VISIBLE_DEVICES='' python3 -m experiments.verify_dispatch eager graph priority async pool
```

[独立复评分](../experiments/verify_dispatch.py)用 Qwen 的 tokenizer 重新解码每条生成序列，补回固定开头，要求第一个工具调用闭合且解析后与目标 JSON 对象完全一致。验证后再运行上面的标准库汇总。服务器保留每次更新的适配器，复算无需复制这些权重。

一次异步作业初始化时遇到共享卡被占用，KV 缓存分配失败，未产生训练步。四卡备用作业在初始化期间停止。正式结果均来自六卡完整运行，启动失败与中断的目录不参与汇总。运行脚本先连续检查显存，低于每卡 5,500 MiB 可用时终止本作业。

## 比较口径

- 每组固定 4 条不同种子的回答。输入截取到工具名起始模板，768 token。温度 1、top-p 1、禁用 top-k、EOS 自然结束或达到 256 token。即使奖励已经可判定也不提前截断。vLLM 0.10.1.1 V0、TP1、每卡 16 个请求，固定 KV 缓存预算参数 0.42、前缀缓存、分块预填充和采样 logprobs=0。用 seed + 步号 × 10000 + 题号 × 4 + 分支号派生随机种子，步号从零开始。打开 PyTorch 确定性算法，实际是否一致以逐步摘要为准。
- 模型为 Qwen2.5-7B-Instruct，BF16 基础模型，Q/V LoRA 秩 8、alpha 16，训练参数 2,523,136。每步 24 组共 96 条，学习率 1e-5、AdamW，按回答先对有效 token 求均值，再对原始 96 条求均值。单次同策略更新，组内奖励减均值再除样本标准差加 1e-6。无 KL、熵正则和跨步旧样本。跳过零优势组反传，每步仍执行梯度求和、裁剪、更新，六个副本权重摘要一致后发布新版本。所有引擎确认版本后再进行下一步。
- [在线选题](../tau2_rl_pipeline/online_plan.py)前 8 步依次使用 192 个不同训练前缀。均匀对照每 8 步重新打乱一次，每题总计 3 次。优先复采使用已完成的二元奖励，将平滑命中概率估计为 p = (累计命中数 + 0.5) / (累计回答数 + 1)。用 1 − p⁴ − (1 − p)⁴ 排序，这只是独立抽样假设下的组内混合概率估计。每步 4 个名额留给访问最少的题，另 20 个按上述分数选取。同一步不重复，同题最多访问 12 次。每次重新生成回答，历史只用于选题。所有配置的独立题目总覆盖相同，题目频率与实际输出长度可以不同。
- [调度实现](../experiments/dispatch.py)使用 vLLM 逐次推进解码，通过 Ray 流式返回每个已完成的四答组。同步路径等所有组结束再提交训练。本卡异步一旦组内奖励有差异便提交给配对训练进程。跨卡异步按尚未完成的训练任务总成本分配，估计成本为 768 加该组四条回答的有效长度之和，同等负载优先本卡。每步最后等所有任务完成再同步梯度。
- 每步计时从选题开始，经过生成、解码、奖励、训练、AllReduce、AdamW 和全引擎权重发布，不含模型初始化、日志落盘和留出验证。gen_s 是提交采样至最后一组结果接收结束的时间，含调度开销。tail_s 是其后等待训练完成的时间。overlap_ms 是六个引擎生成区间并集与有效组前后向区间并集的交集，用同一主机单调时钟计量，包含主机调度，不等于 GPU 内核并发，也不可从整步耗时再减一次。
- 每个配置汇总三行，分别为 1–24、1–8、9–24 步。mixed_pct 分母为全部题组数，mixed_s 分母为总训练秒数。mixed_tokens_s 只统计混合组的回答 token。unique_mixed 是至少产生过一个混合组的不同前缀数。top10_mixed 是贡献排名前十的题目产生的有效组总数。mixed_last_decile 统计在生成窗口最后 10% 内完成的有效组数量，median_lead_ms 是有效组完成到生成窗口结束的中位毫秒数。peak_MiB、busy_pct 基于训练窗口内每 200 毫秒 nvidia-smi 轮询，取单卡最大显存和跨卡平均忙碌率。该利用率不等于 MFU。前三次同步实验的驱动只支持六卡，配置未单列 world 字段，按六组生成区间、训练进程和 GPU 监控卡号复核。

## 同一步反复实跑三种调度

先按上面的步骤生成 priority 对照。使用同一个环境与输入，在服务器上执行以下命令。

```bash
bash experiments/run_dispatch.sh paired --graphs --logs --adaptive --paired
CUDA_VISIBLE_DEVICES='' python3 -m experiments.verify_dispatch paired
python3 -m experiments.dispatch_trial_report
python3 -m experiments.dispatch_timeline
```

[配对驱动](../experiments/dispatch_pair.py)先跑 8 步同步训练。从第 9 步起，每步保存六个训练副本的 LoRA 和 AdamW 状态，并核对六卡摘要一致。三条路径分别重新生成、核分、反传、归约、更新和发布。后两个分支开始前恢复训练快照，校验参数、优化器步数、一阶和二阶矩的摘要，回退推理端 LoRA 并重置前缀缓存。输入题目、随机种子和选题历史固定，计时不含快照和回退。按六种排列循环调整执行顺序，只让预定的最后一个分支进入下一步，未按速度或奖励挑选。

24 个保留步写入 steps.jsonl，16 个三路配对写入 trials.jsonl。两者共享最后分支。独立复评分分别核验 2,304 条保留回答和 3,072 条未保留回答。[配对汇总](../experiments/dispatch_trial_report.py)可以在已有这些文件、config.json、verified.json、shadow_verified.json 及 priority/config.json 的本机只用标准库复算。trials.csv 的 order 从 1 开始，match_sequences 和 match_rewards 的每行分母为 96，match_weights 表示该步更新后的参数摘要与同一步同步版相同。trials.json 中 all 是全部配对，same_answers 只保留该路径与同步版全部 96 条生成序列完全相同的步，same_rewards 只要求全部奖励相同。两个子集仅为诊断。节省比例以同步版总耗时为分母。
