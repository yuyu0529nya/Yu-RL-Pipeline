# 104 步在线 GRPO 验证方案

主比较为原生 veRL 和 Yu 使用同一均匀题序，192 个不同训练前缀各访问 13 次。每步 24 题，每题 4 答。沿用上一轮 7B LoRA、256 token 回答上限、首个闭合工具调用 JSON 精确匹配奖励和 6 × L40S。两端都从初始适配器开始，训练时独立生成。另做优先复采和概率校正对照，永不根据留出成绩选择检查点。

## 主要判据

- 系统效率按 104 步真实训练耗时和实际回答 token 量计算。吞吐达到 veRL 的 4 倍为目标。保留首步，外部评估与启动单独执行。
- 效果以第 104 步、按任务隔离的全部留出前缀贪心首调用准确率为主。原 48 条另列。用相同前缀配对，按任务整体重抽计算 95% 百分位区间。把最多下降 2 个百分点作为此次工程判断的暂定容忍度，非用户指定。只有差值区间下界高于 −2 个百分点才认为在这个容忍度下有支持证据。任务簇很少，结果只反映此数据集，无法提供普遍保证。参考答案的平均每 token 负对数似然辅助判断训练动态。
- 在 0、8、24、48、72、96、104 步评估。比较训练和留出表现、同题救回与带错，不以各自训练奖励直接判断质量。
- 梯度复算用 veRL 同轮、同起点权重、同题同答、同一掩码和优势。分别对照实际分片梯度、普通因果前向与树形前向，报告全部 LoRA 参数的余弦相似度和相对 L2 误差。全零步单独核验，不把它计作余弦为 1。
- 采样偏差按题目频率相对均匀分布的总变差距离、独立覆盖、最大访问次数、有效组数、加权后贡献和独立留出集表现衡量。逆概率加权只能纠正给定历史下的抽题概率，不能让两条优化轨迹完全相同。

## 复现

复用[24 步框架实验](framework24_reproduce.md)的固定版本和初始权重。CUDA 设备为六张完整空闲 L40S。此处只比较 veRL 0.6.1 与 Yu。需要让 CPATH 包含所用 Python 的开发头文件目录，供 Triton 编译时使用。所有脚本从项目根目录执行，完整训练请使用新输出目录，保留原有 results/long/rows.json、inputs.sha256 和 long/adapter。

训练前的第一次运行未找到 Python.h，另一次记录分片时遇到共享存储序列化错误。补全头文件目录、将张量复制成独立 CPU 副本后从零重跑。这两次均未完成第一步优化器更新，不计入统计。

```bash
export MODEL=/path/to/Qwen2.5-7B-Instruct
export VERL_SRC=/path/to/verl-v0.6.1
export PYTHONPATH="$PWD:$VERL_SRC:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0,1,3,4,5,7 OMP_NUM_THREADS=1
export P0_DATA=/path/to/teacher-trajectories
mkdir -p long/p0
python3 -m experiments.p0_plan
CUDA_VISIBLE_DEVICES='' python3 -m experiments.p0_bank
bash experiments/p0_verl.sh
bash experiments/p0_queue.sh gradients uniform priority corrected
export P0_ARMS='uniform priority corrected dense'
bash experiments/p0_queue.sh dense greedy nll
bash experiments/p0_queue.sh projected greedy_more nll_more
CUDA_VISIBLE_DEVICES='' python3 -m experiments.p0_export verl uniform priority corrected dense projected
python3 -m experiments.p0_report
python3 -m experiments.p0_chart
```

本机从已有审计记录重算只需最后两条命令，使用 Python 3.10+ 标准库，保持断言开启。[训练启动器](../experiments/p0_verl.sh)保留原生 veRL 更新代码，通过 external_lib 注册[只读优化器钩子](../experiments/p0_observer.py)。20 个固定步在梯度裁剪后、AdamW 更新前及更新后保存六个分片。抽样步号为 1、2、8、9、16、24、25、32、40、48、49、56、64、72、73、80、88、96、97、104。另在第 24、48、72、96、104 步由框架保存适配器。[重组程序](../experiments/p0_shards.py)对比两组 HSDP 副本，剔除分片末尾填充，核验输入 token、优势、掩码、初始权重和原生检查点。训练耗时用 veRL 的 timing_s/step 和 Yu 的 seconds，包含步内观测钩子与框架各自的权重切换，不含框架外评估、初始化和 veRL 单列的检查点落盘。本轮记录钩子会给 veRL 增加少量开销。

[回放](../experiments/p0_grad.py)载入相同权重、同一轮 96 条真实回答及其优势。比较 2,523,136 个 LoRA 元素全局归约后的拼接梯度。参考为框架实际优化器接收的分片梯度，回放步的参考范数均小于裁剪阈值 1。相对 L2 为梯度差范数除以参考梯度范数。回放保留原分组，用于隔离数值路径，不模拟异步任务到达顺序。不同实现各自在线采样后，不再要求每步梯度相同。

第一轮回放后追加 matched 实验。训练前显式对基础模型执行与 veRL 一致的 BF16 转换并打开输入梯度，普通前向的位置编号也与原生实现对齐。该组同时改变多项因素，无法归因到某一个 buffer。tree 为树形前向，dense 计算完整词表输出再取回答，aligned 只投影最后 257 个位置并用其中 256 个预测回答。后两者按本地 16 条和全局 6 卡分阶段缩放。训练中对应的目录名分别是 uniform、dense、projected。额外两条在线配置在看到梯度结果后追加，属于探索性实验，未使用留出成绩挑选检查点。

[采样](../tau2_rl_pipeline/online_plan.py)中，priority 单题最多 52 次，保持上一轮 24 步上限 12 次的比例。每步保留 4 个低访问次数名额，另外 20 个使用历史混合奖励概率排序。corrected 在统一的前 8 步后，基于历史先将 192 题随机打乱为 24 组，每组 8 题，独立抽 1 题。用 p=(命中数+0.5)/(回答数+1)，s=1−p⁴−(1−p)⁴，qᵢ=1/16+sᵢ/(2Σs)。损失乘 1/(8qᵢ)，最大为 2。对给定历史、分组及固定每题损失，组内加权期望为八题均值。不是对原确定性优先策略直接作逆概率校正，后者会产生零入选概率。加权 TV 以每题累计权重除以总权重作为经验频率。有效样本量比例按 (Σw)²/(NΣw²) 计算，只描述权重离散度。计时和有效组吞吐均计入前 8 步。

[评估集](../experiments/p0_bank.py)由 ds_114 和 mega_212 两份公开教师轨迹生成，使用脚本内 SHA-256 固定的文件。训练仍仅用原 192 个前缀。留出与训练任务号互斥，取最后 768 个输入 token 去重，原 48 条加 376 条额外记录。两条 mega 轨迹的助手边界不匹配，排除行号见 [bank.json](../results/p0/bank.json)。[统一评测](../experiments/p0_eval.py)在 vLLM 中贪心生成至 EOS 或 256 token，首个闭合 JSON 与参考对象精确相等才算正确。另用统一的 Transformers BF16 模型评估真实参考调用至闭合标记的负对数似然，再按目标 token 数加权。不同配置均使用相同评估引擎，训练期的奖励、各自训练脚本附带的 48 题验证不混入统一评分。

[汇总](../experiments/p0_report.py)对每个配置重放选题并核对记录。按任务有放回抽 7 个簇，每个抽到的簇带入它全部前缀，用这一批前缀的净命中差除以总条数，20,000 次，种子 271000。区间没有覆盖训练随机种子、挑选配置或新任务分布的不确定性。主指标为第 104 步，不能据此推断达到收敛平台或等质量训练成本。完整分片与模型权重留在服务器，仓库保存已核验的逐答摘要及紧凑指标。
