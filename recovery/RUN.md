# 运行与复核

[叙事与预定检验](README.md) · [程序入口](../run_recovery.py) · [上一轮复核](../results/RETENTION_PILOT.md)

## 建议顺序

从仓库根目录运行，用本地完整模型文件夹。默认单卡、CUDA、bfloat16、eager attention，每模型启动独立进程顺序加载。CPU 调试用 --device cpu。模型文件夹末级名称需不同。前一个模型为比较左侧。程序不下载权重。上轮运行环境与仓库依赖版本不同，先导请固定同一环境并记录。

~~~bash
python -m pip install -r requirements.txt

# 先校验原生任务和统一文本，不加载模型权重
python run_recovery.py --models models/Qwen3-8B models/Qwen3-4B models/Hermes-3-Llama-3.1-8B --study natural --audit
python run_recovery.py --models models/Qwen3-8B models/Qwen3-4B models/Hermes-3-Llama-3.1-8B --study bridge --audit

# 使用一个任务核对回放、写入与两端自迁移
python run_recovery.py --models models/Qwen3-8B models/Qwen3-4B --study natural --stage smoke
python run_recovery.py --models models/Qwen3-8B models/Qwen3-4B --study bridge --stage smoke

# 主比较
python run_recovery.py --models models/Qwen3-8B models/Qwen3-4B --study natural --stage pilot
python run_recovery.py --models models/Qwen3-8B models/Qwen3-4B --study bridge --stage pilot

# 规模与家族边界，已有 8B 同配置任务会复用
python run_recovery.py --models models/Qwen3-8B models/Qwen3-1.7B models/Hermes-3-Llama-3.1-8B --study natural --stage pilot
python run_recovery.py --models models/Qwen3-8B models/Qwen3-1.7B models/Hermes-3-Llama-3.1-8B --study bridge --stage pilot
~~~

smoke、pilot、validate 分别是 1、48、192 个共享基础任务，种子 1217401、1217402、1217403。验证批次保留，先检查可分析任务数和精度。可改 --out 指定新批次根目录。若要分卡可对每个模型单独执行 --model，之后离线 --compare。目录与运行顺序示例见下。

~~~bash
python run_recovery.py --model models/Qwen3-4B --study bridge --stage pilot
python run_recovery.py --report outputs/recovery/Qwen3-4B/pilot-bridge
python run_recovery.py --compare outputs/recovery/Qwen3-8B/pilot-natural outputs/recovery/Qwen3-4B/pilot-natural
~~~

## 每个模型的计算量

- natural 每任务 28 对。零跳第一位 16 对全部做 21 个编辑，另外三种场景各 4 对只测自然轨迹。pilot 共 1,344 对，主编辑集 768 对。全部有效时有 32,256 次单请求编辑，不含基线与身份回放。
- 7 臂在全部主编辑集上继续生成完整调用，分别为 center、lock_near、lock_far、lock_all、erase_far、null_far、only_far。其余 14 臂在全体测量下一 token 和候选分差，在上一轮预置规则选出的 1/4 样本上继续生成完整调用。全部有效时共 16,128 次编辑后完整调用。次要臂的 net 与主要臂 net 分母不同，直接比较请先按相同键取交集。
- bridge 每任务 8 对，固定 alt=i mod 2，交叉两个 schema、v、o，先导共 384 对。每对先取两个自然前缀，随后测量四格或可用的两格。交换修正量的前向仅评估下一 token。它们不构成新增独立任务。
- 可用 smoke 估计计算负担。若未产生合法前缀，程序仍报告原生失败以及统一前缀测量，不能按这种 smoke 的耗时外推全覆盖运行。

## 结果说明

`outputs/recovery/<模型>/<阶段>-<研究>/` 下保留以下文件。

| 文件 | 作用 |
|---|---|
| manifest.json | 代码摘要、git、环境、模型、词表、模板、层窗和任务设置 |
| 00000.json.gz 等 | 每个任务的原始记录。包括相反请求基线、原生文本和 token、自然轨迹、干预臂结果、逐头修正量及部分剂量。未保存完整隐藏向量和所有注意力矩阵 |
| pairs.csv | 每个请求对一行。缺值代表没有测量，零代表实际零效应或全分母下未执行干预时保持原输出 |
| summary.json | quality、diagnostics、metrics，含任务数 families、请求对数 pairs、有效抽样次数、95% 和 98.75% 区间 |
| matches.csv | natural 任务内匹配明细，分别记录三种距离上限。无匹配时为空 |
| overlap.json | natural 跨任务分层估计。rows、tasks 两项按从未双对、曾经双对排列 |

跨模型结果在 `outputs/recovery/comparison/<阶段>-<研究>/<左模型>_minus_<右模型>/comparison.json`。先查主设置两种 schema 的原生回放率和共同覆盖。bridge 的 top_ok 单列，coverage_ok 只核验原生配对。跨模型程序核对任务键、历史、语义、候选、统一文本摘要、模型权重区别和运行库。--audit 只比较输入。每个任务原子写入，重跑同命令可续跑，变更实现、环境或设置后使用新的 --out。

优先读以下项目。

1. natural 中比较文件的 off/actual，单模型 off/far_need_call、main/far_dependency、main/only_far_net、main/center_net、rescue/center_net、harm/center_net。off 是 P 双对且 M 已失控，deep 额外要求两端离零大于 0.25。need 指随机对照结果减平均写入结果。net 为干预后完整双对减基线，early、late 为两侧单独的净正确变化。invalid、other 为两侧平均比例变化。C 后缀为余量变化，pref 为两个候选的符号变化，top 为全词表首选变化。
2. natural/0.5/difference 和 rescue/0.5/difference 为任务内匹配差，分母是匹配组。查 abs_gap 和独立任务数。返回缺失键表示没有匹配。不要用宽距离或分层估计补作相同检验。
3. bridge 中 main/NN_local_pref、main/SF_local_pref 是两端本地净效应。main/route_pref_total 是原生端减统一端。main/route_pref_prompt、prefix、donor 对应三个因素的顺序平均贡献。main/fixed_gap_pref 用相同固定前缀，main/schedule_pref 为增量与批量的差。main/NN_frozen_recipient_pref、main/SF_frozen_recipient_pref 对比固定同一组写入后两端的响应。main/far_interaction_pref 衡量锁定后段 MLP 使协议差改变多少。main/prefix_changed、main/flip、main/opposite_flip 诊断实际重合和逐对反转。

交付时按模型和研究目录保留全部文件，尤其是五位数字的压缩任务记录和 comparison。只交 CSV 不能复核原始回放。默认输出根目录被 Git 忽略，复制到结果归档前先核对文件大小和 manifest 的本机路径。不要把模型权重打包。

## 离线检查

~~~bash
python -m unittest discover -s tests
python -m unittest recovery.test_stats retention.test_stats
python -m recovery.test_models models/Qwen3-4B
python experiments/histoflow_h123/test_pollution.py models/Qwen3-4B --tiny
python results/recovery_support.py
~~~

模型接线测试使用指定目录的 tokenizer 和随机初始化的 Qwen3、Llama 小网络，受控续写覆盖相同和不同前缀、全部干预、恢复身份、供体写入自回放和统计。最后一条只复核上轮匹配支持度。
