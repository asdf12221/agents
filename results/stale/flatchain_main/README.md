# FlatChain Main

本分支固定 Main，输入为已有的历史消息和当前问题的预填特征，返回按时间排序的消息索引。没有训练新权重。位置和关联校正沿用原项目的图特征，参数由开发域实验选择。这里评估的是会话证据定位，尚未评估最终回答。

## 使用

在仓库根目录，使用包含 NumPy 的环境即可调用 [定位器](../../../experiments/stale/flatchain_main.py)。从原始预填特征构图与运行评测另需原项目的实验环境。

```python
from experiments.stale.lab_ultrametric_v3 import compute_ultrametric_features
from experiments.stale.flatchain_main import locate

turns = locate(compute_ultrametric_features(row), row["Z_turn"])
```

1. 对第 0、2 维问题匹配特征分别跨深度平均并在历史内标准化，取二者均值最高的消息为起点。
2. 将 M3_lag 下三角关联对称化。每条消息取 D_re 为正的最强 10 条边估计关联基准，不足处按代码补零。用两端基准校正边强度，降低与许多消息都有强连接的候选得分。
3. 候选须与每条已选消息均满足 D_re 大于零。每次选择问题分与修正边的最大值、均值的平均之和最高的消息，最多构造 12 条。相邻消息可能因此被排除。
4. 每条追加消息的净收益为入选分加两倍全局平均基准，再加第 6、10 维写入特征的标准化均值，减去 1.625 乘追加序号的平方根。取累计净收益最大的前缀，保留起点。写入特征只决定停止位置。没有额外补回消息。

## 复现

基于 02e0878 的 [缓存格式](../../../experiments/stale/extract_4regime_cache.py)。在缓存根目录下准备 cache4r_statemem_a_llama32_3b 和 cache4r_statemem_a_qwen3_4b，每个目录包含 manifest.json 和 items 下的特征。完整缓存及对话未提交。使用 [评测脚本](../../../experiments/stale/eval_flatchain_main.py) 复算 Main。已有原始预测归档时可加 --reference 指向 verified.jsonl 核对每条消息索引。

```bash
python -m experiments.stale.eval_flatchain_main --cache-root outputs/stale/cache_4regime
python -m unittest discover -s tests
```

## StateMemBench Set A 探索结果

[汇总表](summary.csv) 来自 precision_kmar 的 paired.jsonl 和 report.log，保留 Main 与原 FlatChain-Lite Top-8 的对照。每题 18 个候选会话。190 个场景各由两个模型评测，共 380 条记录。去重后会话集合用于评分，宏指标逐题平均。FPR 按所有未标注会话汇总。完整覆盖允许误选，最新命中指时间最晚的标注会话。

- Main 误选 649/5250，原版 1385/5250。完整覆盖从 265/380 变为 268/380，最新命中从 325/380 降至 309/380。逐题平均取 6.05 条消息。两种方案的消息预算不同。
- 同一题固定到 Main 的输出条数时，原排序召回 85.25%，FPR 14.90%，Main 召回 88.55%，FPR 12.36%。这个对照借用了 Main 的长度，仅用于分析排序。来源为 matched.log 的 main_raw_same_k 和 main。
- 以场景为单位配对重采样 5000 次，种子 17。相对原 Top-8，召回变化的 95% 区间为 [-1.17, 2.38] 个百分点，FPR 为 [-15.10, -12.88]。区间未包含调参误差。
- 调参在 finance 与 shopping 的 136 个场景上进行。research 的 54 个场景曾被多次分析，不能作为独立盲测。该域最新命中从 92/108 降至 73/108，完整覆盖从 77/108 降至 65/108。下一步需在独立数据检查最新证据遗漏。
