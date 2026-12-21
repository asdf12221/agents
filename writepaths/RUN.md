# 写入方向、回放与反转实验运行手册

[预定假设和判据](README.md) · [上轮复核](../results/RECOVERY_PILOT.md) · [Python 入口](../run_writepaths.py) · [批量运行](../run_writepaths_suite.sh)

## 先跑一组小检查

从仓库根目录运行。使用本地完整模型文件夹，权重不随仓库提供。默认 CUDA、bfloat16、eager attention、单卡逐模型独立进程。支持全注意力 Qwen3 和 Llama 架构。模型目录名必须不同。依赖按仓库版本安装，跨模型使用同一环境。上轮上传清单为 PyTorch 2.6.0+cu124、Transformers 4.56.2，本仓库固定 2.7.1、4.53.3。若沿用上轮环境先跑 smoke 并记录版本，跨轮绝对值差异不单独归因于模型。

~~~bash
git switch codex/recovery-write-directions
python -m pip install -r requirements.txt
bash run_writepaths_suite.sh smoke
bash run_writepaths_suite.sh pilot
~~~

默认目录依次是 models/Qwen3-8B、models/Qwen3-4B、models/Hermes-3-Llama-3.1-8B、models/Qwen3-1.7B。也可在阶段后按顺序传实际目录。脚本先跑反转、再跑写入，smoke 会先做两套输入审计。每项研究四个模型结束后自动生成六个两两配对报告。通过环境变量 OUT、DEVICE、PYTHON 指定输出根、设备和解释器。

~~~bash
bash run_writepaths_suite.sh smoke /data/Qwen3-8B /data/Qwen3-4B
bash run_writepaths_suite.sh pilot /data/Qwen3-8B /data/Qwen3-4B
~~~

原生模板可用性、词表和任务跨度检查不通过时保留错误记录，不改任务或跳过模型重算主结论。CPU 可用 --device cpu，仅建议小模型排错。单项或多卡分开执行的例子如下。

~~~bash
python run_writepaths.py --study writes --models models/Qwen3-8B models/Qwen3-4B --audit
python run_writepaths.py --study reversal --models models/Qwen3-4B models/Qwen3-8B --stage pilot
python run_writepaths.py --study writes --model models/Qwen3-8B --stage pilot
python run_writepaths.py --study writes --model models/Qwen3-4B --stage pilot
python run_writepaths.py --compare outputs/writepaths/Qwen3-8B/pilot-writes outputs/writepaths/Qwen3-4B/pilot-writes
python run_writepaths.py --report outputs/writepaths/Qwen3-8B/pilot-writes
~~~

## 样本量和计算量

| 阶段 | 发现任务 / 种子 | 留出任务 / 种子 | 用途 |
|---|---|---|---|
| smoke | 1 / 1476100 | 1 / 1476101 | 只检查代码。若有可用请求，临时把它们同时送入两组、使用秩一，不可解释结果 |
| pilot | 48 / 1476102 | 64 / 1476103 | 独立检查覆盖和精度 |
| validate | 128 / 1476104 | 192 / 1476105 | 预留正式验证，固定方案后单独运行 |

- writes 每任务 16 对。先导每模型 768 对自然发现、1,024 对留出。12 个路径臂始终分配给合格对。拟合成功时再做 29 个方向臂。最多 83,968 次单侧编辑后完整调用，另有基线和回放检查。程序始终保留完整后缀，不能因为首 token 相同就假定其余字段相同。算力紧张时先跑 8B、4B，再按同一路径补两模型。
- reversal 不拟合方向，每任务 8 对，和 writes 测试集的预置半数相同。先导每模型 512 对，每对 2 个接收端、2 个请求、29 个条件，59,392 次单位置测量，另有准备和检查。不解码后缀。
- 暂不自动启动 validate。确认每组独立任务数、区间宽度、回放覆盖和剂量匹配，再执行 bash run_writepaths_suite.sh validate。每个基础任务原子保存。重跑原命令可断点续跑。若模型、实现、git 版本、运行库或配置改动，使用新 OUT，不覆盖旧批次。

## 如何读结果

输出根默认为 outputs/writepaths。每模型的阶段目录形如 Qwen3-8B/pilot-writes。首先看 summary.json 的 coverage、diagnostics、fit、metrics。screen 在 smoke 和 pilot 均为 not_evaluable。未达到方向学习门槛时 fit.available 为 false，方向指标缺失，路径和反转仍可分析。不能把缺失写成零。

| 问题 | 优先查看的 metrics 键 | 注意事项 |
|---|---|---|
| A | off/natural_drop、off/edit_drop、off/nat_loss、off/art_loss、off/natural_specific、off/edit_specific | 必须核对 off/mismatch_nat 和 off/mismatch_art。只在某一侧显著不足以说共享 |
| A 反证 | off_failure/extra_blocked、off_failure/edit_drop、off_success/extra_spoiled、success_acquired/natural_drop、off/energy_recovery_edit、off/dose_cos | extra_blocked 衡量新增阻断，extra_spoiled 衡量破坏原本也答对的请求。若仅误伤驱动，不能声称阻断人工救回 |
| B | all/itt_replay、all/replay_gain、all/near_attn、all/near_mlp、all/far_attn、all/near_feedback、all/far_feedback | 第一项分母含未干预项。Shapley 三项之和对应第二项。另查 all/add000_rescue 和 all/center_harm 等 |
| C | all/N_net000、all/S_net111、all/S_net000、all/S_gap、all/S_sign、all/S_allocation、all/S_dose、all/S_direction、all/S_norm、all/S_direction_minus_norm | 前三项对应原生本地、统一本地、统一接收原生修正。另查 all/S_amplify_sign 等和 all/S_common |
| 跨模型 | comparison/阶段-研究/左模型_minus_右模型/comparison.json | paired 为同键差，covered 为共同覆盖子集，both_off 为两边共同失控。查看 families、共同覆盖和模型内效应，不把一边显著另一边不显著当成差异 |

数值单位为原比例，乘 100 得百分点。C、B、absR、early、late 后缀为 logit 单位。每个估计保留 pairs、families、valid_draws、正负任务数与可用区间。pairs.csv 每个请求对一行，供逐例复核。主分析以当次提交的原始任务检查点重算。

## 结果归档

- 保留 manifest.json、summary.json、pairs.csv 和 comparison 目录。manifest 包含 git、实现和模型文件摘要、词表、模板、环境、层窗与参数。另存运行命令、设备、耗时和任何偏离。
- writes 额外保留 fit.json、basis.npz、discovery 中的 .npz 和 .json.gz。逐任务压缩记录保留发现样本、条件、预测、投影及实际剂量。reversal 记录逐层逐头修正量、逐层注入范数、方向余弦和所有分解端点。未保存全部残差和 KV，重做新方向干预仍需权重。
- 不要只上传均值。紧凑分析至少包括四模型的 manifest、summary、pairs、fit 和比较文件。逐任务 .json.gz 及发现数组另存档，离线 --report 需要完整任务记录、对应代码和方向文件。outputs 和 .npz 默认由 Git 忽略，避免误传大文件或模型权重。

## 离线测试

~~~bash
python -m unittest discover -s tests
python -m unittest recovery.test_stats writepaths.test_stats
python experiments/histoflow_h123/test_pollution.py models/Qwen3-8B --tiny
python -m writepaths.test_models models/Qwen3-8B
~~~

最后一项只使用分词器和两个随机小模型，用脚本控制调用格式，逐项检查真实 Transformer 模块、缓存、方向发现、全回放等价、两种输入和钩子清理。它只提供实现验证。
