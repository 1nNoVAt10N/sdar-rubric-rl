# KodCode 复核监测版 · 单次评分器

本目录中 C001、C002 等阅读编号对应运行目录 r001、r002 等。以[清单](../index.json) 的版本摘要为准，首轮实验同名目录中的候选可能不同。

在仓库根目录执行以下命令。适用 macOS 或 Linux，Python 3.10 及以上，仅依赖标准库。适合比较同一 Python 编程题的完整回答。模型不执行提交的代码，总分没有校准成通过测试的概率。

## 离线验收

~~~sh
python3 -B scripts/score.py kodcode --explain
~~~

随包附上 KodCode Easy 校准集一道求真因数之和的题、三份 SDAR 回答、终选版回执和[预期结果](example/results.json)。命令默认只读缓存，不调用服务，标准错误显示 `api attempts 0`。示例只用于确认接口及复现缓存分数。

## 为新回答打分

将以下内容保存到 `answers.json`。可以提交单个对象，也可以提交对象数组。输入的题面要包含函数签名。传入原始回答，保留围栏和换行。

~~~json
[
  {
    "request": "Return the square of an integer.\n\nRequired Python signature:\ndef square(n):",
    "response_text": "```python\ndef square(n):\n    # Multiplying works for negative values and zero as well.\n    return n * n\n```"
  }
]
~~~

~~~sh
python3 -B scripts/score.py kodcode answers.json --live --cache work/score/kodcode --explain > scores.json
~~~

- 输入必填字段是 `request` 和 `response_text`。可选字段为 `context`、`task_contract`、`dataset`，只接受字符串。数据集固定为 `kodcode_easy`。默认任务要求按指定签名提交单个 Python 代码块，并用简短注释说明做法和重要边界。
- 加上 `--live` 后，程序从终端隐藏输入或环境变量读取 `MISTRAL_API_KEY`。每份未缓存的输入会将题面、任务指令、当前量表及单份回答提交给[配置中的服务](../../workflows/kodcode/config.json)，会产生调用费用。请勿放入私有测试、密钥或参考答案。缓存中包含判分证据，应妥善保管。
- CLI 每个未缓存的不同输入只发起一次请求，全部维度一起评分。格式或网络异常时程序退出，重新运行会保留已成功的回执。相同输入在同一批次只评一次，结果顺序与输入一致。缓存按量表、题面和回答隔离，加载时验证请求摘要、结果摘要和引用。
- `score` 为 0 到 1 的归一化加权分。`ratings` 给出各维 0 到 4 的整数分，不适用或无法判断时为 null。跳过无分值的维度后重新归一，无有效权重时总分为 null。`scored_weight_coverage` 表示有分数的权重占适用权重的比例。两种 null 在接口中不作区分。
- `--explain` 输出模型核验说明、每维理由和原文行号索引。真实评分使用[英文原文和权重](artifacts/rubric.json)。[中文阅读稿](RUBRIC.md)不参与判分。
