# SDAR Rubric RL

用同题回答对设计、校准和迭代评分表。冻结选中的 rubric 后，每次只评一份完整回答，把总分放在最后一个有效 token 上，用 d1 和 GRPO 训练 SDAR-4B 的 LoRA。

[方法、奖励公式与实验结果](docs/METHOD.md) · [训练步骤](docs/TRAINING.md) · [数据包目录](docs/DATA.md) · [v0.1.0 下载](https://github.com/1nNoVAt10N/sdar-rubric-rl/releases/tag/v0.1.0)

## 先跑一个离线示例

macOS 或 Linux，Python 3.10 及以上。以下三条评分命令只用标准库和仓库自带的缓存，无需模型权重、GPU 或 API 密钥。

~~~bash
gh repo clone 1nNoVAt10N/sdar-rubric-rl
cd sdar-rubric-rl
python3 scripts/score.py cnk12 --explain
python3 scripts/score.py countdown
python3 scripts/score.py kodcode
~~~

| 工作流 | 冻结版 | 评分维度 | 从这里读 |
| --- | --- | ---: | --- |
| CN K12 数学 | R004 | 6 | [评分表](rubrics/cnk12/RUBRIC.md) · [输入示例](rubrics/cnk12/USAGE.md) |
| Countdown | R001 | 4 | [评分表](rubrics/countdown/RUBRIC.md) · [输入示例](rubrics/countdown/USAGE.md) |
| KodCode Easy | C001 | 5 | [复核版评分表](rubrics/kodcode/RUBRIC.md) · [输入示例](rubrics/kodcode/USAGE.md) |

## 复现一次选版

用有仓库权限的账号登录 GitHub CLI。下载脚本只取指定包，校验 SHA-256 后解到 `assets/`。也可以手动下载 ZIP 后加 `--from-dir 下载目录`。

~~~bash
gh auth status
python3 scripts/assets.py --list
python3 scripts/assets.py cnk12-samples cnk12-replay
python3 scripts/workflow.py cnk12
~~~

该命令回放 7 个候选版本并核对选版、留出验证和评分表。结果在 `work/cnk12-replay/cnk12/`。其他任务将三处 `cnk12` 换成 `countdown` 或 `kodcode`。已有目录用 `--resume` 继续，或用 `--out` 指定新目录。

## 检查训练奖励

~~~bash
python3 scripts/assets.py training-samples train-gsm8k train-math
python3 training/replay.py
~~~

用首批真实回答核对 5 套配方，每套 16 题 × 6 份回答。默认复用 MATH 的 D01 记录，装好独立验证环境后可加 `--reverify`。这一步也不需要 GPU。

实际训练使用本仓库的 [DARE / verl](training/DARE/verl)、[SDAR-4B-Chat-b32](https://huggingface.co/JetLM/SDAR-4B-Chat-b32)、Python 3.10、PyTorch 2.9.1 + CUDA 12.8 和 4 张 GPU。另取 `model-support`、相应训练包及两片上游权重。按[训练指南](docs/TRAINING.md)安装并先试 4 次更新。

**联网与数据**　只有显式指定 `--live` 才会把新题面和回答交给判分服务，可能产生费用。历史配置使用 Mistral 接口的 `deepseek-v4-1-flash-1017`，凭据用 `MISTRAL_API_KEY`。原版 d1 对照不调用该服务。请勿提交密钥、私有测试或训练日志。数据与模型的授权和用途见[来源说明](SOURCES.md)。
