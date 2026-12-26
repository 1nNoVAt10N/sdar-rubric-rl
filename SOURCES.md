# 来源与使用范围

这是研究协作快照。原项目代码、数据集、模型和派生样本各自保留上游的署名与使用条件。仓库未对混合材料授予统一的开放许可。转发或公开前请逐项核对。代码、SQL 和工具调用样本均作文本读取，不要直接执行模型输出。

## 代码与模型

| 组件 | 上游及对应内容 |
| --- | --- |
| DARE / verl | [DARE](https://github.com/yjyddq/DARE) 的 `verl` 子树，保留 [Apache 2.0](training/DARE/LICENSE) 和源码中的各项声明。与参考提交 [a464293](https://github.com/yjyddq/DARE/tree/a464293a206bdd8d234a7222151f9e7e66ed49e3/verl) 对照，实验副本共 325 个文件，15 个内容不同。该提交仅用于比对。 |
| d1 | [d1](https://github.com/dllm-reasoning/d1) 的序列式训练思路。`training/shared/d1/upstream/math500_utils.py` 仅保留本地基线依赖的等价性与格式归一化函数，参见 [d1 许可](licenses/d1-Apache-2.0.txt) 。 |
| SGLang | 对照 [sglang 0.5.9](https://pypi.org/project/sglang/0.5.9/) 的发行包，实验版增加采样模块并改动两种解码算法、LLaDA2 和 MoE top-k。保留 [Apache 2.0](licenses/SGLang-Apache-2.0.txt)。 |
| 数据采样 | [JetLM/SDAR-4B-Chat](https://huggingface.co/JetLM/SDAR-4B-Chat)，块长 4。CN K12、Countdown、KodCode 和数独的历史题解来自这一系列采样。 |
| 策略、对照和数学评测 | [JetLM/SDAR-4B-Chat-b32 固定快照](https://huggingface.co/JetLM/SDAR-4B-Chat-b32/tree/d4dbd3439d089b843094f9b66e76088f0c2545dd)。[模型卡](https://huggingface.co/JetLM/SDAR-4B-Chat-b32) 标注 Apache 2.0。保留实验所用的模型实现、分词器文件和模板，权重由使用者从上游下载。 |
| 数学验证 | [Math-Verify](https://github.com/huggingface/Math-Verify) 0.9.0。独立 CPU 子进程的显式最终答案提取与训练对齐。 |

发布整理将固定机器目录、卡号、工作进程与 SSH 主机改为命令行参数，合并两条奖励入口，支持 4 次更新的短测试。完整配方默认 1,668 次更新。未将历史训练机的账户、私钥、日志、优化器状态或模型权重放入发行包。

## 数据和生成物

| 材料 | 来源、处理和限制 |
| --- | --- |
| CN K12 | [NuminaMath-1.5](https://huggingface.co/datasets/project-numina/NuminaMath-1.5/tree/1b05109f9e5c1ad06c0663519502416c30b300f8) 的 `cn_k12` 子集。题目经过分组和抽样，追加 SDAR 回答、排序证据和评测划分。[数据卡](https://huggingface.co/datasets/project-numina/NuminaMath-1.5) 标注 Apache 2.0。 |
| KodCode Easy | [KodCode-Light-RL-10K](https://huggingface.co/datasets/KodCode/KodCode-Light-RL-10K/tree/dcf78a8bbba9a613b596ce993c4921a38687dfcc) 的 Easy 子集，含生成回答、筛选和复核后的排序样本。[数据卡](https://huggingface.co/datasets/KodCode/KodCode-Light-RL-10K) 标注 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)，限非商业用途。 |
| Countdown 与 4×4 数独 | 来自 [DARE 预处理数据](https://github.com/yjyddq/DARE/tree/83ae8a305a53a914cce563aedceeac88566891cb/data/preprocessed/rl) 中的抽样题，追加直答、带推理回答与本地验解标记。参见 [d1 数据加载器](https://github.com/dllm-reasoning/d1/blob/main/diffu-grpo/data_utils.py)。 |
| GSM8K | [OpenAI GSM8K](https://github.com/openai/grade-school-math)，main 分区。保留 [MIT 许可](licenses/GSM8K-MIT.txt)。重新组织为对话输入和独立训练标签，在测试集上附生成与判分记录。 |
| MATH 与 MATH-500 | [Hendrycks 等，MATH](https://github.com/hendrycks/math) 的历史 d1 训练数据，原始 7,500 条，去除 2 条标准答案解析失败和 388 条超长题，保留 7,110 条训练题。[MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) 的 500 条评测题全部保留。 |
| xLAM | [Salesforce APIGen / xLAM](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k)，取自 [rifqi2320 的衍生快照](https://huggingface.co/datasets/rifqi2320/xlam-function-calling-60k-cli/tree/89951aa14ae78174de9362186e45686b171f1d3e)。保留来源和变换记录，仅分发盲评输入。 |
| Spider | [Yu 等，Spider](https://huggingface.co/datasets/xlangai/spider/tree/0c350918f3f29ec754f1181c65cdce76cd6c133c) 与 [MultiSpider 的结构文件](https://huggingface.co/datasets/dreamerdeo/multispider/tree/8e159f59bf5ba1f4e89977cece36402f84925405/dataset/spider)。Spider 的改编内容沿用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。盲评输入只附题面、结构和回答，不分发 SQLite 数据库。 |

样本包和回放包用途不同。只有标为盲评的视图适合直接构造无标签输入。缓存可能含模型对题目的引用和分析，已去掉服务请求原始编号与错误正文。`training-samples` 中的回答是训练首批快照，`*-eval` 是测试集输出。两者不参与生成 rubric。
