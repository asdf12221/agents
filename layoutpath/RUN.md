# 运行与结果交付

[叙事和预设判据](README.md) · [主程序](../run_layoutpath.py) · [四模型入口](../run_layoutpath_suite.sh) · [输出定义](metrics.py)

## 最短路径

在仓库根目录操作。推荐 Python 3.11，使用仓库锁定的推理依赖。准备本地模型目录，代码只读本地权重。默认使用 CUDA、BF16 和 eager 全注意力，不加载远端自定义代码。

~~~bash
git fetch origin refs/heads/codex/layout-reversibility:refs/remotes/origin/codex/layout-reversibility
git switch codex/layout-reversibility
python -m pip install -r requirements.txt
bash run_layoutpath_suite.sh smoke
bash run_layoutpath_suite.sh pilot
python pack_control.py --out outputs/layoutpath --stage pilot --dest layoutpath_pilot.zip
~~~

尚未检出仓库时可直接克隆分支。

~~~bash
git clone --branch codex/layout-reversibility https://github.com/asdf12221/agents.git
cd agents
~~~

默认目录为 models/Qwen3-8B、models/Qwen3-4B、models/Hermes-3-Llama-3.1-8B、models/Qwen3-1.7B。按此顺序逐个进程加载，完成后做六个两两比较。默认主模型标记依赖目录末名 Qwen3-8B 和 qwen3 架构。保留原目录名，核对清单权重。只运行本轮两项机制检验。

**建议首先查看 smoke**。该阶段先做 tokenizer 审核，再走真实推理。若自然四前缀完全无法匹配，检查模型版本、模板、EOS 和完整调用。不要用固定前缀的成功替换自然失败。单个 smoke 只检验能否执行。先导数据规模是每模型 64 个任务、512 个配对变体、2,048 条自然基线调用。每个布局每个请求有 49 个固定前缀条件，满足资格时另做 70 个自然干预条件。全支持时每模型最多 143,360 个自然干预端点，另有恒等核查和变体重算。建议实测一个 family 耗时，再估计完整运行成本。

## 拆开跑和恢复

~~~bash
AUDIT_ONLY=1 bash run_layoutpath_suite.sh pilot
bash run_layoutpath_suite.sh smoke models/Qwen3-8B
python run_layoutpath.py --stage pilot --model models/Qwen3-8B
python run_layoutpath.py --report outputs/layoutpath/Qwen3-8B/pilot-path
python run_layoutpath.py --compare outputs/layoutpath/Qwen3-8B/pilot-path outputs/layoutpath/Qwen3-4B/pilot-path
~~~

可以按模型分卡运行，各进程都把所用卡映射到同名 cuda 设备，以便保持清单一致。例如分别用 `CUDA_VISIBLE_DEVICES=0` 和 `CUDA_VISIBLE_DEVICES=1` 启动两条单模型命令。完成后从同一仓库按原命令跑四模型脚本。它会核验并跳过已完成的 family，重新汇总和配对。避免并发写同一输出目录。

- 输出根目录可用环境变量 OUT 改写。单模型 CLI 用 `--out`。默认生成上限 80，历史分块 512。单模型命令参数与套件一致时可以共用输出。输出目录独立于历史结果。
- 每个 family 原子写入一个 `.json.gz`。中断后重跑相同命令，最多重算未完成的 family。清单核对 git、运行源码、设置、模型与分词器标识、库版本和权重 SHA-256。换分支、升级依赖或改参数时使用新目录。
- 只审查输入时使用 `--audit`，不加载权重。固定与原生处理计划不同，原生按真实生成逐 token 回放。缓存跨布局时要求选择 token、后缀、候选及对应坐标一致。缺条件、重放漂移、剂量计划被修改或模型权重相同的比较会失败。
- 先冻结方案再运行 `bash run_layoutpath_suite.sh validate`。独立验证每模型 192 个新任务、1,536 个配对变体。先导与验证保持相同软件栈。上轮上传的是 Torch 2.6.0+cu124、Transformers 4.56.2。仓库锁定版本为 2.7.1、4.53.3。跨版本差异应记录，不把两轮原始值合并为同一试验。

## 读结果的顺序

先读 `outputs/layoutpath/<模型>/pilot-path/summary.json`，再读同目录 `pairs.csv`。一行对应 family、schema、v、o 唯一确定的两布局四请求组合。行数与独立任务数分开。表中 W/B 开头代表受体布局，字段名末尾的 B 指请求响应。自然臂名中的 w/b 指向 Wide/Back。原始未编辑分数取值，干预臂的 C、R、B、top、candidate 存相对原值的变化，net 为原生完整双对变化。

|查看顺序|字段举例|要判断的问题|
|---|---|---|
|1|coverage、diagnostics、all/target、all/lost、all/gained|候选、自然匹配、剂量和原始错误分母是否足够|
|2|all/loss、all/fixed_R_interaction、all/native_interaction_R|自然行为和缓存非加性是否同时出现|
|3|all/upto1_W … all/upto6_B、write、read、prefill_M|哪一段历史读取开始足以传递方向，直接回看能否解释|
|4|target/early_reciprocal、bridge_M、bridge_A、remove_reciprocal、replay_reciprocal|早期移植、后段锁定及中点分量的切断和单独回放能否接上|
|5|target/mid_repair、two_repair、five_repair、last_repair、relative_time、half_time、local_time|四时点曲线和尺度、方向对照|
|6|target/chain_excess、all/safe_closure、wide_success/W_two_pulse_w_harm|同一变体上的交集、全体改善和误伤|
|7|comparison/pilot-path/*/comparison.json|两模型间共同错误、共同可编辑分母和实际剂量合格交集|

每个有数据的指标列出 mean、pairs、families、有效抽样数及可估计的区间。缺失的子组无分母。比例差乘 100 得百分点。逐层轨迹 Fstep 是固定前缀，Nstep 是自然匹配。第 0 点为嵌入，2j+1 为第 j 层 Attention 后，2j+2 为 MLP 后。dR、dB 是 Back 减 Wide。dWrite 为相邻共同尺度投影差分。first 是首个连续三层偏晚差异的起始层，只在观测到事件时给出。censored 单列未发生。screen.tests 提供校正区间和未通过的质量项。pilot 的方向判定保持 not_evaluable。first_supported_prefix 是从 1 开始的累计段编号，需对照 manifest 的 protocol_info.edges。空值表示尚不能定位。

完整四模型打包应有 12 个单模型文件、6 个比较文件和 inventory.json。打包工具只收集已有紧凑报告，先检查四套目录和六项比较均已完成。zip 目标须为新文件。请保留本地原始 `.json.gz`，其中有逐条调用、轨迹、剂量和分支结果。紧凑包无法重建逐 token 干预。

## 离线核验

~~~bash
python -m unittest discover -s tests
python -m unittest controlprobe.test_stats layoutpath.test_stats
python experiments/histoflow_h123/test_pollution.py models/Qwen3-8B --tiny
python -m layoutpath.test_models models/Qwen3-8B
python repair_layout.py
~~~

最后一条只依赖 NumPy，读取 ae38cd8 的固定布局表并验证清单，默认写 outputs/layoutpath/repaired.csv。与[已归档修正](../results/LAYOUT_CORRECTED.csv)核对即可。另有 [results/review_control.py](../results/review_control.py) 核对上一轮全部文件，需 pandas 和 NumPy。

开发时使用本地 tokenizer，在随机七层 Qwen3 和 Llama 上测试了推理与跨模型打包。脚本调用测试强制有效前缀和第三个数字以覆盖所有分支，并检验错误剂量被拒绝。随机权重的自由生成不提供对机制的证据。
