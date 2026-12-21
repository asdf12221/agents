# 独立探索　路由修正量应该分给哪个注意力头？

[原发现与反证](../results/WRITEPATHS_PILOT.md) · [运行入口](../run_headshift.py) · [自然机制主线](https://github.com/asdf12221/agents/tree/codex/natural-competition/competition)

上一轮固定统一文本的 512 对上，原位修正后 Qwen3-4B 候选双对 152，逐层循环平移一位后 341。8B 为 332 到 270。两模型效应差 +49.02 个百分点。该结果属于人工干预，不能用于推断自然 Attention 的偏向。这个分支有独立的任务种子、比较与输出目录。

## 先区分四个解释

1. **索引和实现。** 在原位修正路径的每个目标层，用显式 Q 头到 KV 组编号、当前注意力权重和缓存 V 重建修正前的注意力输出。相对误差超过 3% 立即停止。额外要求身份回放、原位与正移的实际增量冻结后复现。记录头编号映射和逐层系数。需要每个 KV 组至少两个查询头且至少两组。
2. **固定置换的偶然性。** 每层从未干预两请求的来源注意力比得到同一套系数。local 为原位，plus 为 roll(+1)，minus 为 roll(−1)，within 为 KV 组内各循环一位，across 为整组循环一位并保留组内编号。perm0 至 perm3 使用四个冻结种子 90477–90480，每个模型固定同一置换跨层跨任务使用。比较 plus 与四置换均值、反向移动和组内外差异。检查 manifest 中实际排列，重合排列不能当独立证据。编号相邻不意味着功能相近。
3. **实际剂量。** 路由系数置换保留层内系数范数，但同一系数落到不同 V 和输出投影后，实际增量可变。match_* 固定各置换路径已产生的逐层输出增量方向，按原位增量逐层缩放并回放。记录相加前 dose、低精度相加后 realized 与剂量差。缺方向时不伪造，检查 supported。匹配臂是冻结增量的机制诊断，不能直接当作在线策略。
4. **输入和终点。** S 是统一文本、N 是原生模板，两者固定相同助手前缀，分别估计本地修正。每端 18 臂，比较候选双对、全词表首选、概率质量、B、C 和绝对偏好。native 自由生成用 8 臂，测完整调用、救回、误伤和格式错误。每个编辑只作用于预测数字的一次前向。未对齐的 native 行维持基线，净变化计零。

## 冻结判读

本分支第一对比是 Qwen3-4B 减 Qwen3-8B 的 paired/S_plus_gain，要求 4B 相对原位正、8B 负、配对差 95% 区间下界大于零。独立 validate 先判断这一项。其他模型、随机置换、剂量、模板和行为终点为探索性 95% 区间。每侧字段顺序的基线候选覆盖、两模型共同覆盖都应至少 95%，至少 32 个独立任务贡献。原生完整调用另查 common_native。按任务整簇配对 bootstrap 5,000 次。若调参改变假设，应另设验证数据。低覆盖只作诊断。

- S_plus_gain 是平移减原位，S_plus_net 是平移减不干预。两者都需要报告。增益受原位正确率影响，另查两模型原位共同正确和共同失败子集。
- S_match_plus_gain 同方向且 S_match_plus_supported 等于 1、S_match_plus_realized_gap 平均不超过 10%，才支持对剂量差稳健。若只有未匹配臂有效，保留剂量与下游重新响应解释。
- 若随机置换平均也有效，优先考虑避开原有分配。若 within、across 有差异，下一步再做逐组定位。若没有 native_plus_gain 和 native_plus_net 一致的行为收益，不能声称实用纠错。

## 执行和交付

~~~bash
git fetch origin
git switch codex/head-permutation
python -m pip install -r requirements.txt
bash run_headshift_suite.sh smoke
bash run_headshift_suite.sh pilot
~~~

默认 models 下顺序为 Qwen3-4B、Qwen3-8B、Hermes-3-Llama-3.1-8B、Qwen3-1.7B。使用实际目录时在阶段参数后依次给出。四模型自动得到六份配对报告。默认输出 outputs/headshift，可设置 OUT、DEVICE、PYTHON。若颠倒模型次序，配对差的符号相反。每任务 8 对，smoke、pilot、validate 各 1、64、192 个任务，种子 1927101、1927102、1927103。先导共 512 对，最多 8,192 次 native 实验单请求完整调用，另有固定前缀和校验前向。validate 需单独启动。

~~~bash
python run_headshift.py --models models/Qwen3-4B models/Qwen3-8B --stage pilot
python run_headshift.py --report outputs/headshift/Qwen3-4B/pilot-heads
python run_headshift.py --compare outputs/headshift/Qwen3-4B/pilot-heads outputs/headshift/Qwen3-8B/pilot-heads
python -m headshift.test_models models/Qwen3-4B
~~~

单模型目录下保留 manifest.json、summary.json、pairs.csv 和逐任务 .json.gz。comparison 下保留模型配对 JSON。每次记录命令和环境。代码、模型或清单变动后使用新的 OUT。中断可按原命令恢复。小模型自检只使用本地分词器和随机 Qwen3、Llama 模块。
