# 数据和评分表

[v0.1.0](https://github.com/1nNoVAt10N/sdar-rubric-rl/releases/tag/v0.1.0) 把数据拆成 18 个 ZIP，合计约 42 MiB。Git 里已有三份冻结量表和 10 个评分例子。只试评分无需下载其他文件。

## 按目的下载

在仓库根目录运行。下载脚本读取 [assets.json](../assets.json)，校验 ZIP 的大小、SHA-256、内部文件路径、解压体积与逐文件摘要。重复执行会核验现有目录，遇到本地改动会停下，原文件保留。

~~~bash
# 查看大小和说明
python3 scripts/assets.py --list

# 回放一个任务，替换任务名即可换到另一个任务
python3 scripts/assets.py kodcode-samples kodcode-replay
python3 scripts/workflow.py kodcode

# 已经手动下载 ZIP 时
python3 scripts/assets.py --from-dir ~/Downloads training-samples train-gsm8k train-math

# 下载全部 18 个包
python3 scripts/assets.py --all
~~~

自动下载需要 [GitHub CLI](https://cli.github.com/) 和已获授权的账号。浏览器下载后也可以把每个 ZIP 解压到 `assets/<去掉 .zip 的包名>/`。压缩包内部直接从文件开始。推荐 macOS 或 Linux，KodCode 部分题目编号包含冒号。

### 评分表和选版

| 包名 | 内容 |
| --- | --- |
| `rubrics` | 3 个独立评分器、15 版候选英文量表、中文阅读稿、权重、示例与选版轨迹。不依赖 Git 仓库即可运行每个子目录的 `score.py`。 |
| `cnk12-samples`、`cnk12-replay` | 数学任务输入，7 轮历史评分、编辑回执和验证结果。 |
| `countdown-samples`、`countdown-replay` | 三数题、偏好对、验解摘要，4 轮回放和固定首六次、双错对等诊断。 |
| `kodcode-samples`、`kodcode-replay` | Easy 复核版输入与 4 轮回放。这里的 C001 对应复核实验的 `r001`，请勿混用早期轮次。 |

| 工作流 | 发现题 | 校准题 | 监测题 | 主留出题 / 对 | 终选版监测 R | 终选版留出 R |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CN K12 R004 | 60 | 66 | 100 | 145 / 271 | 95.50% | 95.00% |
| Countdown R001 | 60 | 100 | 100 | 68 / 136 | 99.75% | 100.00% |
| KodCode C001 | 60 | 100 | 100 | 305 / 610 | 94.50% | 87.87% |

R 是同题回答对的排序得分。排对计 1、并列计 0.5、排反计 0，先在各题内部平均，再给每题相同权重。上表三组主留出的有效覆盖率都是 100%。它衡量排序能力，不能当作模型的答题正确率。Countdown 的备用留出仅 68 题，KodCode 复核时已经看过早期实验汇总。

- `inputs/blind/` 只用于对单个回答判分。`inputs/cal.json`、`m100.json`、`feedback.json`、`validation.json` 等包含配对或标签，不应整包交给判分模型。校准拟合权重，监测决定晋级，留出在冻结后才启用。
- `*-replay/runs/` 保存输出、请求摘要、结果摘要、用量与重试次数。原始服务请求号替换成匿名编号，移除错误正文。`expected/` 的 JSON 用于精确比对。
- 实验方法和样本协议分别见 [CN K12](../workflows/cnk12/PROTOCOL.md)、[Countdown](../workflows/countdown/PROTOCOL.md)、[KodCode 复核](../workflows/kodcode/PROTOCOL.md)。输入已按协议整理。历史 `prepare.py` 等保留给源码核对，部分依赖原始审阅档案，仓库入口直接从已冻结面板开始。

### 训练资源与评测

| 包名 | 内容与用途 |
| --- | --- |
| `train-gsm8k` | 7,473 条训练题、1,319 条测试题，含独立训练标签。 |
| `train-math` | 7,110 条 MATH 训练题、500 条 MATH-500 测试题，含独立训练标签。训练限长 288，评测不要按训练上限剪掉长题。 |
| `model-support` | b32 分词器、词表、对话模板、生成配置与权重索引。模型实现见 [training/model](../training/model)，权重按[训练指南](TRAINING.md)另取。 |
| `training-samples` | 5 个 JSONL，共 480 条首批回答和 285 条唯一外部评分回执。按完整 `input` 聚合，每个文件 16 题 × 6 份回答。日志经过长度均衡，连续 6 行未必同题。 |
| `analysis` | 训练统计、评测汇总、逐题判分标记、历史配置、模板，以及三个标准库复算脚本。Mix 只有首批核验和旧输出上的离线复算。 |
| `gsm8k-eval` | 27 × 1,319，共 35,613 条生成和判分。 |
| `math500-eval` | 27 × 500，共 13,500 条生成和判分。 |

训练包内 `data/train.parquet` 的 `ground_truth` 为空。`inputs/train_gold.json` 只放训练标签，靠行号和完整 prompt 的 SHA-256 对齐。`data/test.parquet` 与测试集生成记录仅用于评测。评测文件名由模型组、适配器步数和预算组成，例如 `rubric-1668-1024.jsonl`。`id` 从 0 起，同任务按 `id` 配对。`math_verify_correct` 是全文判分，显式答案判分在 GSM8K 用 `native_correct`，在 MATH-500 用 `d01_correct`。

### 探索任务

| 包名 | 范围 | 读法 |
| --- | --- | --- |
| `countdown-rollouts` | 520 题，直答 13,128 条，带推理 11,326 条 | 按 `group_id` 聚合同题。 |
| `sudoku-rollouts` | 320 题，直答 14,122 条，带推理 11,926 条 | `verification` 是本地验解结果。 |
| `xlam-blind`、`spider-blind` | b32 工具调用与 SQL 的盲评输入 | 每包有 `BLIND.md`、`SOURCES.md` 和逐文件计数。只向评分器提供 `payload`，不执行生成的命令或 SQL。 |

直答最多 128 token，带推理最多 512。估计固定采样的正确率请筛选 `draw < 6`。补采与之前的成败有关，不能直接混算。盲评包的整组、零命中组和对照视图可能重叠。数独、xLAM 和 Spider 在本发行版中只提供数据，没有正式评分表。

## 使用范围

数据和派生样本保留各自的来源条件。KodCode 采用非商业许可。此仓库没有打包训练权重、LoRA、优化器、完整 GPU 轨迹、SSH 配置、数据库或未筛选的判分日志。详见[来源与使用范围](../SOURCES.md)。
