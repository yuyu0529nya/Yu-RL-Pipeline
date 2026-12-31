# 复现与审计

## 无 GPU 重算

在仓库根目录用 Python 3.10+ 执行。前两项只需要标准库，回放和测试需要 PyTorch。

```bash
python3 experiments/report.py results
python3 experiments/chart.py results
python3 -m experiments.replay results/replay
python3 -m unittest discover -s tests -v
```

[report.py](../experiments/report.py) 核验配对顺序、分卡后样本覆盖、初始化摘要、双卡权重同步、验证集预测键以及训练目标数。请保持 Python 断言开启。训练结果在 `results/{single,dual}-方法-种子/rank*.jsonl`，工具选择在 `results/{router,compact}/方法-种子/router.jsonl`。工具 ID 为 [router.py](../experiments/router.py) 的 TOOLS 列表下标，从 0 开始。决策键是原 JSONL 的行号和对话消息下标，均从 0 开始。未保存对话原文、API 密钥或整模型权重。

## 从公开输入训练

实测 Linux、Python 3.10、PyTorch 2.7.1+cu126、Transformers 4.57.6、PEFT 0.18.0 和 L40S。模型和数据均可在本地提供，默认脚本使用两张空闲 L40S，按顺序执行。脚本不要求 Ray、slime 或付费模拟器。下载模型约需 3 GB。以下命令在仓库根目录的独立 Python 环境执行。

```bash
python3 -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python3 -m pip install -r experiments/requirements.txt
mkdir -p inputs
export DS="$PWD/inputs/distill_ds_114.jsonl"
export ARCHIVE="$PWD/inputs/airline.tgz"
export MODEL="$PWD/inputs/Qwen2.5-1.5B-Instruct"
curl -fL https://huggingface.co/datasets/yuyu0529nya/tau2-airline-deepseek-distill/resolve/6af31c472b7eaedad5785b2ab8a9c54496986ea0/distill_ds_114.jsonl -o "$DS"
curl -fL https://raw.githubusercontent.com/yuyu0529nya/tau2-agentic-rl/main/artifacts/tau2-airline/tau2-key-eval-artifacts-20260706.tgz -o "$ARCHIVE"
curl -fL https://raw.githubusercontent.com/sierra-research/tau2-bench/337326e62d8e0ca74c353b004a9c5d748e0ba914/data/tau2/domains/airline/tasks.json -o inputs/tasks.json
python3 -c 'import os, huggingface_hub as h; h.snapshot_download("Qwen/Qwen2.5-1.5B-Instruct", local_dir=os.environ["MODEL"])'
sha256sum "$MODEL/model.safetensors" "$MODEL/tokenizer.json" "$DS"
python3 -m experiments.replay outputs/replay --source "$ARCHIVE" inputs/tasks.json
ONE=0 PAIR=0,1 OUT=outputs/benchmark bash experiments/run.sh
```

已用服务器缓存的模型和数据跑完各组。数据文件由 prepare.py 校验，回放和迁移程序校验压缩包。模型下载地址使用默认版本，复跑前核对实测 SHA256。

| 文件 | SHA256 |
|---|---|
| model.safetensors | `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee` |
| tokenizer.json | `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539` |
| tokenizer_config.json | `5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583` |
| distill_ds_114.jsonl | `47ac93ec21f326e5d0124e9496ea15a7d5816c0157e76618bd5f742cb8e992d0` |
| airline.tgz | `430a7b637763ffcc795873f0ac9ad68f8e37fa6bf1375a065fde0a2c0616905f` |

运行前连续三次检查指定卡剩余显存，低于 44,000 MiB 不启动。运行中剩余显存低于 5,500 MiB 时只终止当前子进程组。不同硬件应按实测调整 [guard.py](../experiments/guard.py)。重跑时指定新的 OUT，已有实验目录不会被覆盖。各实验使用不同进程，原始测试在不重叠的 GPU 上并行执行，多卡只占用两张卡。复现脚本按顺序启动，速度会随系统负载浮动。

## 上游兼容性

上游启动方式见[原仓库](https://github.com/jbarnes850/Tau2-RL-Pipeline)。本次移除了全局清理进程和打印环境变量的命令，任务文件默认读取 `$TAU2_OUT_DIR/tasks/tau2_train_all_tasks.jsonl`，可通过 `TAU2_TRAIN_TASKS_JSONL` 覆盖。启动 GRPO 时设置 `TAU2_OUTCOME_GATE=1` 可对有效轨迹按二元结果门控，默认关闭。仅在组归一化启用时使用，组大小和任务键必须一致。该路径经过离线钩子测试，尚未在真实 slime 集群验证。
