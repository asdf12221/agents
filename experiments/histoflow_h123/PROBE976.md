# 复核 0.976 究竟在区分什么

原报告中的 0.976 是 Qwen3-8B 在同一受控模板内对 relevant 与 irrelevant 的三折分组监督 AUROC。两类都包含一个冲突。原标签等价于“发生冲突的实体 ID 与查询实体 ID 相同”，因此只用当前报告无法区分实体匹配、字段相关性或决策错误。以下均以基础任务为分组单位。

## 1. 复用上一轮缓存

从仓库根目录运行。OLD 指向 measure.py 实际输出目录（含 manifest.json、000000.json 等），每次分析一个模型。挂载旧目录即可，不会修改缓存。只剩汇总 report.json 时不能反推出绝对准确率。

~~~bash
E=experiments/histoflow_h123
M=models/Qwen3-8B
D=outputs/probe976/qwen8b
mkdir -p "$D"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python "$E/test_976.py"
OLD=outputs/h123/ctl
python "$E/outcomes.py" "$OLD" --out "$D/old_absolute.json"
# 下行需要逐条 NPZ，复现原来按组划分的多层拼接探针
python "$E/decode976.py" "$OLD" --out "$D/old_probe.json"
~~~

可以将同模型同设置的 ContextPollute 运行目录一起传给 outcomes.py。absolute 下每个条件和臂含 tool、args、exact 及可用的 logp。mean 对来源等权，pooled_mean 按样本，ci95 为 10000 次分组 bootstrap。eligible 为全部测试行数，evaluated 为有 base/exact 的行数。未解码的行不能当作失败。baseline_contrasts 中 clean->relevant 的 n_10 是原本正确后出错的条数，n_01 是反向变化。changes 相对于同条件的原模型。单次工具调用 exact 不能当作多步环境成功率。旧目录若只有部分来源做过 H3，这里的绝对分数限于该子集。

## 2. 修正 H1 查询分布并跑新增实验

~~~bash
python "$E/datasets_h123.py" controlled --n 250 --seed 42 --out "$D/ctl.jsonl"
python "$E/datasets_h123.py" factorial --n 250 --seed 42 --out "$D/factor.jsonl"
python "$E/measure.py" "$D/ctl.jsonl" "$D/ctl" --model "$M" --baseline-only
python "$E/measure.py" "$D/factor.jsonl" "$D/factor" --model "$M" --baseline-only
python "$E/outcomes.py" "$D/ctl" "$D/factor" --out "$D/absolute.json"
python "$E/decode976.py" "$D/ctl" --factorial "$D/factor" --out "$D/probe.json"
python "$E/transfer.py" "$D/ctl" --flow --out "$D/transfer.json"
~~~

与旧版相同的 250 个来源和种子 42，fit 中 98 个来源 × 两条查询，cal 中 41 × 两条，test 中 111 × 六条。测试提示和旧版保持一致。fit 与 cal 的样本量增大，独立来源数不变。H1 分布和阈值须用新缓存重算。若只想复核原探针并做新模板迁移，第二条 measure.py 完成后即可将旧的 OLD 代替 decode976.py 的第一个目录，确保模型、模板、投影种子、解码长度和来源一致。旧行为子集与新全量不能当作配对比较。

--baseline-only 对全部测试输入做一次自由解码，不跑多臂干预。需要 H3 时另开目录，替换为 --h3 999999。--audit 只做分词，输出放独立目录。factorial 只用于 decode976.py 和 outcomes.py，不能混入 transfer.py 的拟合或阈值校准。首次运行可用 --n 25 在独立目录检查。三模型分别运行。不要将模型权重、提示、原始轨迹上传。建议保留完整本地目录，回传 old_absolute、absolute、probe、transfer、输入审计和运行配置。

## 3. 读探针结果

- concat.auc 复用原三折 GroupKFold、标准化、C=0.1 的逻辑回归和单位化分层投影。全部特征在金标输入之前提取。oof 是逐条折外概率。对照 last、mean、norm、event、write 及同维 PCA，PCA 仅用训练折拟合。heldout_domain 每次留出一个业务模板；group_flip_null_auc 为 10 次按来源整体翻转标签的负对照，不作正式 p 值。same_history_win 固定逐字相同历史，只交换问题；paired_win 固定问题，改动历史。比较概率平局计半分。
- 新模板每组有六个实体、两个字段，三种历史 × 两个查询实体 × 两个字段，共 12 格。只改旧记录中的一个值，随机化实体 ID、查找次序、快照位置、冲突字段。active 请求发生冲突的字段，passive 请求另一个字段。same 表示冲突落在当前实体，other 落在另一实体。两种请求都保留最新快照，正确动作由快照决定。
- 主检验使用原训练折得到的同一个探针，直接在对应留出组的新模板上打分。field_interaction = (same−other) active − (same−other) passive。若两者都高、差值接近零，探针更像在读实体匹配。若差值为正且区间排除零，同时两种颜色都复现，支持对请求字段敏感。若两边都接近随机，先查 factorial_refit 中同模板重新训练的对照，区分迁移失败与难以线性解码。不能用 refit 成绩代替原方向迁移。
- 行为检验使用相同差分计算 error_interaction，正值代表冲突字段与请求字段一致时额外错误更多。within_relevant.error_auc 仅在 relevant 内预测模型是否失败。selective_failure_auc 只看 clean 和 irrelevant 都答对的子集，检查能否预测 relevant 独有的错误。单一类别返回 null，先看 errors 和 selective_failures 的数量。只有标签可读、实际错误增加和同条件错误可预测同时出现，才支持探针携带与危害有关的信号。仍不能由此推断该方向在模型内起因果作用。
- 预先以 field_interaction 为主要诊断，行为结果独立报告。区间按来源重采样固定折外预测，未覆盖重新拟合的方差。重用旧任务与模板时按探索性证据解释。
