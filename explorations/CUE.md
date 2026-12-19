# 对照探索 · 正确和错误的来源提示是否能控制同一批回答？

[历史结果](history/README.md)只有逐任务边际计数。8B 三跳时，目标第一组的联合计数是 94/104，第二组在 38–40/88 之间。新代码保存每个输入的三份实际生成，按同一任务、历史、物品、两条候选和请求配对。

~~~bash
python explore.py --model models/Qwen3-8B --parts cue --stage smoke --audit
python explore.py --model models/Qwen3-8B --parts cue --stage pilot
python -m unittest explorations.test_cue
~~~

每个任务 192 行。提示中只变更来源字符，正确、错误和问号占位逐对检查只差一个 token。每个固定条件按三联组计一次。无效和其他答案保留在分母。

- 主读数 `d3/s1_minus_s2/follows_both`。正确提示下答对且错误提示下选择竞争值才记为 1。检验该比例能否随同一任务中的排列改变。另报 `opposite_both` 与 `correct_both`，避免只凭边际正确率推断联合行为。
- `repaired_follows_wrong` 要求中性提示时答错，正确提示救回，错误提示跟随竞争值。`neutral_to_wrong_foil` 只统计原本正确、错误提示时新增的竞争误选。两者以全部三联组作分母。
- `hint_half_diff` 和 `route_half_sum` 描述正确与错误提示条件的分差半差和半和。它们不证明模型使用哪个内部通路。

优先检查单纯的显著性、后置字符覆盖及错误提示引入的指令冲突。若不同顺序只影响正确提示的成功率，联合跟随率没有重复差异，则不提名为候选。跨架构复现时需要新提示措辞与独立任务。详见[运行和统计约定](README.md)。
