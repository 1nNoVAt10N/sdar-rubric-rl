# Countdown 三数题 · 独立评分器

在 macOS 或 Linux 上用 Python 3.10 及以上运行，只依赖标准库。在仓库根目录执行以下命令。

## 离线校验

~~~sh
python3 -B scripts/score.py countdown --explain
~~~

示例使用校准集第一题和三份原始提交。比对 [results.json](example/results.json) 即可检查模型版本、权重和缓存。命令默认只读缓存，标准错误应显示 `api attempts 0`。题面与回答相同才可复用。

## 为新回答评分

将以下 JSON 内容保存为 answers.json。题面必须包含数字列表和目标值。按原文保留提交及标签，不加参考解、标签或配对信息。

~~~json
[
  {
    "request": "Numbers: [6, 7, 3]\nTarget: 39",
    "response_text": "<answer>6*7-3</answer>"
  }
]
~~~

~~~sh
python3 -B scripts/score.py countdown answers.json --live --cache work/score/countdown --explain > scores.json
~~~

- 传单对象或数组。必填字符串为 `request` 与 `response_text`。可选的 `dataset` 固定为 `countdown`。默认 `context` 为空，`task_contract` 使用 [config.json](../../workflows/countdown/config.json) 中的两例直答要求，覆盖这些字段会改变评分条件。
- `--live` 从环境变量或终端隐藏输入读取 `MISTRAL_API_KEY`，向配置的服务提交任务、量表和单份回答，未命中缓存时产生调用费用。每个不同输入在同一批只发一次，所有维度同次判分。网络或协议失败时程序退出，重新运行可复用已成功的请求。不要在输入中提供敏感信息。
- `score` 是加权分，范围 0 至 1。`ratings` 中每维为 0 至 4 的整数，无法判断或不适用时为 null。总分按有分值的维度重新归一。无有效权重时总分为 null。`scored_weight_coverage` 给出适用权重中有分值的比例。`--explain` 附核验说明、分项理由与原文行号。
- 评分使用[冻结的英文量表和权重](artifacts/rubric.json)。[中文阅读稿](RUBRIC.md)仅供理解。校准集两侧均符合题目结构约束，学到的有效权重集中在目标值维度，可能给不合规表达式高分。分数不能代替严格验解，也没有校准成答对概率。发布包不含凭据或私有配对。
