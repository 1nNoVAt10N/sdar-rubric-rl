# 单次 Judge 评分器

Python 3.10 以上，macOS 或 Linux，使用标准库。在仓库根目录执行以下命令。执行过程使用 POSIX 文件锁。每份回答独立评分，采用当前版本唯一一份模型生成的 rubric 和校准权重。

## 复现一组样例

~~~sh
python3 -B scripts/score.py cnk12 --explain
~~~

示例是专门构造的同题四份解答，包含结果相同、推导不同的情况。已附这一组缓存和 [预期返回](example/results.json)。默认离线运行。输出顺序与输入一致。进度日志写入标准错误。

## 评分新解答

将下面这样的输入保存为 answers.json。单个对象和对象数组均可。只支持完整数学解答，不要在题面放入参考答案或其他待比较回答。

~~~json
[
  {
    "request": "The sum of a number and 12 is 31. Find the number.",
    "response_text": "Let the number be $x$. Then $x+12=31$, so $x=31-12=19$. $\\boxed{19}$"
  }
]
~~~

~~~sh
python3 -B scripts/score.py cnk12 answers.json --live --cache work/score/cnk12 --explain > scores.json
~~~

- request 和 response_text 必填。这些字段与可选的 context、task_contract、dataset 均为字符串。数据集为 cn_k12。默认任务要求简洁解题，最后用 LaTeX 方框标记数值答案。
- 首次联网运行会在终端隐藏输入 MISTRAL_API_KEY，也可从受信的运行环境提供。不要将密钥写入命令参数或文件。API 端点与模型见 [配置](../../workflows/cnk12/config.json)。使用 --live 会将题面、作答要求、rubric 与单条回答发送给该服务，可能产生费用。缓存中包含原文片段和判分证据。
- 题面在本地组装。每份未缓存的不同输入只调用一次模型，全部维度在同一个 JSON 中返回。命令行默认不做自动重试，遇到传输或格式错误会退出。再次运行会复用已成功的记录。已缓存的内容要通过请求摘要、结果摘要与引用格式验证。
- score 是同题比较用的 0 到 1 连续分。它没有校准成答题正确概率。ratings 给出各维原始整数分，无法评估或不适用时该维度为 null。对有分数的维度权重重新归一后加权，若没有有效权重则总分也为 null。scored_weight_coverage 是返回的已评分权重相对适用权重的比例，无法区分“不适用”和“证据不足”两种 null。
- --explain 返回数学核验简述、每个维度的证据段和理由。去掉该参数只简化本地显示。同一 rubric 不读取旧版本分数或参考标签。
- 实际执行的维度与锚点见 [rubric.json](artifacts/rubric.json)，评分输入的构造见 [judge.py](../../workflows/cnk12/judge.py)。模型给出的文字可能有歧义，保留原文供复核。
