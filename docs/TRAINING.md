# 从首批复算到四卡训练

从仓库根目录执行。想检查奖励是否与实验相符，先跑第一节。启动训练时使用仓库内的 `training/DARE/verl` 和 5 个 SGLang 覆盖文件，训练脚本不会改动系统安装包。

## 1. 先用真实数据验分

~~~bash
python3 scripts/assets.py training-samples train-gsm8k train-math
python3 training/replay.py
~~~

这一步只需 Python 3.10+ 标准库。每条回答按原 prompt 摘要查对应的训练标签。d1 用本地函数重算，R004 校验缓存中的请求与评分内容摘要。MATH 默认读已记录的 D01。预期五行 `96/96 match`，浮点误差不超过 `1e-7`，API 调用为 0。

| 配方名 | 数据 | 终止奖励 | 所需判分 |
| --- | --- | --- | --- |
| `gsm8k_d1` | GSM8K | 2 × 正确标记 + 格式分 | 本地 `is_equiv` |
| `gsm8k_r004` | GSM8K | R004 六维加权分 | 外部 Judge 评 D01–D06 |
| `math_d1` | MATH | 2 × 正确标记 + 格式分 | 本地 `is_equiv` |
| `math_r004` | MATH | D01 换成 4 × C，再做六维加权 | 独立 Math-Verify + Judge 评 D02–D06 |
| `math_mix` | MATH | `0.45C + 0.55P − 0.15(1−C)(1−P)` | 独立 Math-Verify + Judge 评 D02–D06 |

C 是显式最终答案通过 Math-Verify 的 0/1 标记。P 对 D02–D06 的有效项按原权重重新归一化，除以 4 映射到 0–1。Mix 直接使用原分数，范围 −0.15 至 1。每个版本都用同一个 b32 起点。公式与算例见[协作指南](METHOD.md#reward)。

## 2. 准备环境

原训练为单机 4 张 RTX 3090（各 24 GB），Linux x86_64、Python 3.10、CUDA Toolkit 12.8 和 32 个 Ray CPU。需要支持 BF16 的同类 GPU、可用的 `nvcc`、足够的本地磁盘和共享内存。分配卡号默认读取 `CUDA_VISIBLE_DEVICES`，未设置时用 0,1,2,3。每张卡预检要求至少 21 GiB 空闲。建议使用独占卡。Ray 本地对象存储配置为 2 GiB，SGLang 使用本机 32440–32443 端口。

### 独立判分环境

只在两组 MATH rubric 训练和 `--reverify` 时需要。训练环境的 Hydra 依赖 ANTLR 4.9.3，验证器用 ANTLR 4.13.2，请使用两个独立环境。

~~~bash
python3.10 -m venv .venv-verify
.venv-verify/bin/python -m pip install -r requirements/verify.txt
export MATH_VERIFY_PYTHON="$PWD/.venv-verify/bin/python"
python3 training/replay.py math_r004 math_mix --reverify
~~~

在后续的训练终端保留这个变量，指向虚拟环境的 Python 绝对路径。CPU 子进程会检查 `math-verify==0.9.0`，隐藏 GPU，先运行自检。不要用训练环境中兼容旧导入的 0.8.0 替代它。

### 训练环境

~~~bash
python3.10 -m venv .venv
source .venv/bin/activate
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
python -m pip install --upgrade pip 'setuptools==80.9.0' wheel ninja packaging
python -m pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements/train.txt -c requirements/constraints-linux-py310.txt
MAX_JOBS=3 python -m pip install --no-build-isolation flash-attn==2.8.3
python -m pip check
~~~

[原始环境](../requirements/recorded-linux-py310.txt) 是实验机的版本记录。安装请用 [train.txt](../requirements/train.txt) 和 [Linux 约束](../requirements/constraints-linux-py310.txt)。约束针对 CPython 3.10 与 Linux x86_64 做过依赖解析，单独安装 PyTorch 的 cu128 构建和 FlashAttention。为避免已撤回版本，`apache-tvm-ffi` 从 0.1.8.post2 调到 0.1.16，`click` 从 8.2.2 调到 8.5.1，`opentelemetry-exporter-prometheus` 从 1.12.0rc1 调到 0.59b0。编译和显卡兼容性仍需在目标机预检。

只希望检查数据、下载权重或生成配置时，在新环境中仅安装 `python -m pip install -r requirements/prepare.txt` 即可。完整的 CPU 奖励模块测试还要用到 PyTorch、Transformers、verl 依赖与独立验证环境。

## 3. 取数据与模型

~~~bash
python scripts/assets.py train-gsm8k train-math model-support training-samples
python training/download_model.py
python training/download_model.py --check
~~~

可按配方只取一个训练包。下载器从 [JetLM 固定版本](https://huggingface.co/JetLM/SDAR-4B-Chat-b32/tree/d4dbd3439d089b843094f9b66e76088f0c2545dd) 取两片 safetensors，默认放到 `models/SDAR-4B-Chat-b32/`，并核对[权重与支持文件摘要](../training/checksums/model.json)。已有文件可在下载检查与启动命令中都传 `--weights /path/to/shards`。模型实现、分词器、模板分别来自本仓库和 `model-support`。配置使用 `trust_remote_code=True` 加载准备好的本地实现，运行前请审阅 [training/model](../training/model)。

~~~bash
# 可选，在装齐训练依赖和独立判分环境后运行，不需要权重和 GPU
python tests/reward_manager.py
~~~

测试会重建五套 4 步配置，加载真实 tokenizer，把首批回答送入 verl DataProto、实际 RewardManager、判分子进程与缓存，检查同题补组之后奖励是否只落在各回答的最后一个有效 token 上。每套预期 `PASS`。

## 4. 先试一批，再跑正式实验

### 本地奖励对照

~~~bash
python training/prepare.py gsm8k_d1 --work work/gsm-smoke --updates 4
python training/launch.py work/gsm-smoke --devices 0,1,2,3 --preflight
python training/launch.py work/gsm-smoke --devices 0,1,2,3 --run
~~~

`prepare.py` 校验题目、标签、文件摘要和配置，在新的实验目录组装配方。`--preflight` 检查权重、加载分词器和运行环境，不启动优化。`--run` 会重复预检，然后启动四卡训练。若有非有限梯度，4 次成功更新可能需要额外批次。正式训练使用新路径并省略 `--updates 4`。

### R004 或 Mix

以下以 `math_mix` 为例。机器资源、权重和数据检查可先单独执行。完整训练会产生大量外部评分请求，历史单次 R004 训练约 3.8 万至 4 万次尝试。首次试跑可在准备步骤加 `--updates 4` 并另取目录名。

~~~bash
# 训练机
python training/prepare.py math_mix --work work/mix
python training/launch.py work/mix --preflight
~~~

在另一个终端运行下列命令。联网判分使用 `deepseek-v4-1-flash-1017`，服务地址为 `https://api.mistral.ai/v1/chat/completions`。请事先确认账户有访问权限。密钥仅向判分进程提供，未设置 `MISTRAL_API_KEY` 时会提示隐藏输入。

~~~bash
# 判分终端，保持运行，看到 Connected 后再启动训练
python3 training/worker.py math_mix --work work/mix --live
~~~

~~~bash
# 回到训练终端，确保仍设置了 MATH_VERIFY_PYTHON
python training/launch.py work/mix --run
~~~

也可在另一台可信机器的同版仓库执行 `python3 training/worker.py math_mix --ssh 训练机别名 --work /训练机上的绝对路径/work/mix --live`。需要事先配置好非交互 SSH 和训练机的 Python 3.10+。两种方式任选一种。评分请求只发送题面、作答、公开指令与评分项。训练标签与正确性验证留在训练机。未指定 `--live` 时只读已有回执，缓存未命中会停止。每个缓存目录只允许一个写入进程。

## 5. 恢复与核对

- 每批 16 题，每题 6 个回答，同一批重新构造 4 个掩码视图。目标是 1,668 次成功更新，通常需要 417 批。连续 3 个非有限视图会停止。完整设置见 [configs](../training/configs)。
- `work/mix/config.yaml` 是本次解析路径后的配置。`work/mix/runs/train/` 下包含 `rollouts/`、`audit/`、`rubric/train/` 或 `rewards/train/`，以及 `adapters/checkpoint-{500,1000,1500,1668}/`。短测试保留终点适配器。
- 首批、每 5 批和终点保存滚动恢复点。确认 `runs/train/recovery/latest` 存在后，从同一目录重连对应的判分进程，再用 `python training/launch.py work/mix --run --resume`。没有已提交恢复点时另建新目录。恢复文件包含 PyTorch 序列化对象，仅使用自己生成的可信文件。
- 结束时自动比对四个 rank 的更新记录、恢复摘要、掩码视图序号和 LoRA 结构，写 `done.json`。可用 `python training/audit.py work/mix` 重查。预检不分配正式训练任务，只有 `--run` 会执行训练。
- 正式配方关闭训练中验证。MATH-500 里有 17 条题面长于训练上限 288。评测使用单独长度和解码配置，详见[已有评测数据](DATA.md)及[预算对照](METHOD.md#scores)。
