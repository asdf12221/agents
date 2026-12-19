# 四项机制研究的运行与判读协议

[研究问题和旧证据](SOURCE_CONTROL.md) · [启动程序](pollution_suite.py) · [生成与审计](pollution_design.py) · [干预](pollution_intervene.py) · [统计](pollution_report.py)

这是一份提交到 Git 的前瞻性分析计划。先导用于检查实现、估算资源与方差。正式实验开始前记录提交号、权重版本、主模型、样本量与任何偏离。正式数据只在设计冻结后运行一次。最新批次和结论见[进度页](../../STATUS.md)。

## 先跑哪一批

从仓库根目录运行。下文的 `python "$E/pollution_suite.py"` 可等价替换为 `python run.py`。使用 Python 3.11 或 3.12、PyTorch 2.7.1、Transformers 4.53.3 和本地权重。默认单卡 BF16、eager attention、批量 1，CPU 用 FP32。合成任务在线生成，无需下载基准。主实验使用 Qwen3 完整注意力和原生 ChatML，关闭 thinking。为了节省开销，先用 1.7B 检查流程。

~~~bash
E=experiments/histoflow_h123
M=models/Qwen3-1.7B
python -m pip install -r "$E/requirements.txt"
python "$E/pollution_history.py"
python "$E/test_pollution.py" "$M" --tiny
python "$E/pollution_suite.py" --model "$M" --stage smoke --parts all --audit
python "$E/pollution_suite.py" --model "$M" --stage smoke --parts core rival cue
~~~

`test_pollution.py` 不传模型时只做结构和统计检验。`--tiny` 只读取分词器，在 CPU 创建随机小 Qwen3，检验三元组、因素符号、完整枚举、缓存与整段前向一致性、贪心回放、单头加和、RoPE 恢复、假移植、探针分组和报表。`--audit` 只用分词器和配置，跳过推理。它和正式结果写在不同目录。工具任务输入要求选择符对照仅差一个 token，目标事件互不重叠且等宽，重接路由只换两个终点 token。长度或词元清单不匹配会中止。

**第一批重点看请求响应和新增伤害。** 跑完先看 `core`、`rival`、`cue`，再对读出与干预分配资源。下面的命令可以单独执行，`s1` 包含 `trace`。先用 `--stage smoke --parts patch rope write --n 1` 实测每个任务的耗时，按任务数外推。

~~~bash
python "$E/pollution_suite.py" --model "$M" --stage pilot --parts s1 cue
python "$E/pollution_suite.py" --model "$M" --stage smoke --parts patch rope write --n 1
python "$E/pollution_suite.py" --model "$M" --stage pilot --parts patch order rope write
python "$E/pollution_suite.py" --model "$M" --stage pilot --parts s4
~~~

| 分组 | 可独立执行的部件 | 每个基础任务的规模 | 先读的量 |
|---|---|---|---|
| Study 1 | `core` | 32 行，四深度各八格 | `binding_0_minus_3`、`transition/both_to_late`、`d0/paired/strict_moving` |
|  | `rival` | 32 行，两个深度、两请求、两顺序、四处理 | `d3/conflict_vs_agree/induced_foil`、`exact_loss`、`recovered`、`d3/conflict_vs_swap/relative_gain` |
|  | `trace` | 48 行，加入另一实体和三跳重接 | `d3/rewire_both_correct`、`natural_coverage`、`readouts.json` |
| Study 2 | `cue` | 48 行，正确、占位、错误 | `d3/truth_minus_neutral/binding`、`d3/paired/repair`、`damage` |
|  | `patch` | 24 条供体轨迹，16 条接收轨迹 | `d3/from3/L18/prompt/source_contrast`、`source_exact_contrast`、`source_when_others_disagree`，L18 为 36 层示例 |
| Study 3 | `order` | 32 行，四种布局 | `d0/back_minus_front/recency`、`d0/first_minus_second/early`  |
|  | `rope` | 16 行，每行基线加五种相位处理 | `d3/align/net_early_shift`、`net_binding`、`net_exact`、`kl` |
|  | `write` | 16 行，每层两字段、两种事件、正负重分配 | `d0/L24/all/net`、`d0/L25/all/net`、`by_order` |
| Study 4 | `transfer3`、`transfer5` | 36、100 行，共享纯文本 | `prose/d0_minus_d3/all_requests`、`records/d3/last_minus_first`、`unmatched` |
| 可选外部 | `external` | H123 文件中全部配对测试行 | `coverage`、`polluted/net_loss`、`relocated_early_minus_late` |

分组是运行入口，`trace` 同时给 Study 2 提供来源读数。`--parts all` 默认含上表前十个部件，传 `--input` 时再加外部数据。最耗时的是移植。默认五层时，每个任务有 24 × 5 × 4 × 9 = 4,320 次固定后缀干预前向，另有供体、基线和假干预，以及中层请求末 216 次干预自由生成。可先单独执行 `cue` 和 `trace`。不同模型可分别指定 `CUDA_VISIBLE_DEVICES`，同一部件目录不要并发写入。

## 正式验证与资源规划

| 阶段 | 基础任务数 | 种子 | 用途 |
|---|---:|---:|---|
| smoke | 4 | 130900 | 运行、显存、时间、生成格式 |
| pilot | 24 | 130901 | 方差、精度与设计检查 |
| validate | 96 | 741293 | 独立复核、决定探索结果是否值得另立假设 |
| confirm | 320 | 841613 | 冻结后的主分析 |

旧来源实验使用 92417。`--n` 和 `--seed` 可覆盖表中默认值，`trace` 推理至少需要四组。不同规模的模型共用相同任务，不能相加样本数。改变 `--gap` 会重新生成部分基础数据，跨 gap 的比较不保证逐条匹配。默认 6，可用 2 至 58 的偶数。`--style plain` 为工具任务提供序列化文本对照，仍要求通过分词和架构校验。`transfer3/5` 独立使用纯文本，`external` 使用数据原生工具模板，两者不受 style 与 gap 操纵。

本协议选择 **Qwen3-8B、native、gap 6** 为主模型与主设置。理由是旧 8B 有足够的零跳双对样本，可观察后续丢失，4B 在零跳已经大量固定选晚。1.7B 与 4B 为复核，不能按显著性更换主模型。5 个层、头扫描、字段曲线、模型比较和迁移均列为次级或探索性。正式分析包含四个预先确定的主对比，支持方向均为正。它们是四个统计问题，Study 4 用于限制外推范围。

| 部件及主对比 | 所检验的量 | 哪种观察会改变叙事 |
|---|---|---|
| `core · binding_0_minus_3` | 零跳减三跳的八格请求绑定 | 若不能复现，放弃深度削弱绑定这一总体规律 |
| `cue · d3/truth_minus_neutral/binding` | 补入正确来源的增量 | 若误提示也同样提升，优先考虑提示格式或显著性 |
| `patch · d3/from3/L18/prompt/source_contrast` | 三跳内部供体的来源一致性效应 | 若只见数字或槽位效应，降低“已有来源可供使用”的可信度 |
| `rope · d3/align/net_early_shift` | 对齐目标相位相对对齐无关相位的向早移动 | 若只转向早而没有更服从请求，只支持位置敏感 |

正式运行前，用 pilot 或 validate 的 `family_stats.csv` 估计每个主对比的任务间标准差 s。先独立写明有意义的最小变化 δ，按双侧 0.05/4 和 80% 把握度的正态近似取 `ceil(((2.498+0.842) × s / δ)^2)`。320 组的近似可检出效应为 0.187 个任务间标准差。默认规模是预算起点，不能据此保证能检测稀有行为改变。若需调整，先固定一个共同 N 和修改记录，再用 `--n` 开始 confirm。预算不足就报告实际精度和未完成的检验。不得根据中途显著性追加任务或挑选成功样本。

~~~bash
M=models/Qwen3-8B
python "$E/pollution_suite.py" --model "$M" --stage validate --parts core rival cue trace
python "$E/pollution_suite.py" --model "$M" --stage validate --parts patch order rope write
# 冻结主设置与样本量之后
python "$E/pollution_suite.py" --model "$M" --stage confirm --parts core cue patch rope
python "$E/pollution_suite.py" --model "$M" --stage confirm --parts rival trace order write s4
~~~

## 事先约定的计分与排错

### 配对、比较和区间

工具任务要求单次 submit 调用，三个实参为字符串，flag 和 mark 均为 0，code 为单字符，字段顺序任意。沿用 [原实验解析器](binding_screen.py)。工具外解释、多次调用、重复键、缺字段等进入 invalid。正确、竞争、其他合法选择、无效输出都进入总分母。固定前缀分数计算不依赖生成成功。自然回放只取能对齐到数字 token 且重新前向预测不漂移的行，报告 `natural_coverage` 和 `replay_drift`。不要把回放子集当全体。

- 记 `m = logit(g) − logit(f)`。q 选原始第一或第二来源，v 表示是否交换两个候选数值，o 表示是否交换来源块，原始分配编码 +1。`qo = +1` 表示请求较早记录。完整八格的 `binding = mean(m)`，`recency = mean(−qo × m)`。其余只包含部分因素的部件沿用字段名，必须按实际处理解读。尤其 `rival` 的非冲突臂使用预先指定的 f 作反事实参照。
- `both`、`fixed_late`、`right_sign_fixed_late`、`strict_moving` 的分母均为全部配对。后两项依次再加响应为正、固定前缀两次严格偏晚的要求。若展示条件比例，须同时给出原始分子分母。`transition/both_to_late` 也是联合比例。
- `rival` 的 `exact_loss = damage − recovered`，包含无效和其他错误。`induced_foil` 只计对照正确到冲突选 f，`net_foil_path` 再扣除对照选 f 到冲突正确。`relative_gain` 是冲突相对对照的 log p(f) 减 log p(u) 变化。`swap` 组本身存在另一个有效竞争值，用于检验目标归属。`missing` 组有特殊值 0，仅用于补充。
- `order` 用 `target_first`、`target_second` 按实际块内位置重标。`first_minus_second/early` 比较指定较早来源时的调用正确率，`late` 比较指定较晚来源。同一任务比较可排除旧事后分组的组成差异。`back_minus_front` 还改变了前后干扰分布。
- 每个任务先对完整格子等权计算差或交互，再对任务等权平均，完整性检查失败就停止。任务级有放回重采样 5,000 次，固定种子 49031。主对比额外给出双侧 98.75% 百分位区间，对同一主模型四个对比做 Bonferroni 调整。普通 95% 区间仅描述。主对比区间跨零时记为不确定。需要比较两阶段时直接计算同任务差，不能从一个显著另一个不显著推出差异。
- 一个任务时不给区间。稀有事件、全零计数的 bootstrap 可能退化，单列事件数与有效任务数。探针曲线和大量层头扫描仅供探索。任何新选中的层、交互、子组或主模型变更都需要新的留出任务和独立的多重比较计划。不同模板共享生成逻辑，不能当独立领域。

### 读出与干预

1. [trace 与 probe](pollution_probe.py) 使用同一工具轨迹。逐层提取请求末、固定前缀倒数第三个 token、数字前的状态。Qwen3 分词器下后两者对应字段名和开引号，具体 token 见 `manifest.json`。最后一层隐藏态包含最终归一化。相同随机投影宽 256，种子 421。每个深度单独按任务分组、最多五折，岭回归只用训练折居中和定标。三跳普通和重接条件在同一折。二分类项含终点来源、物品在两个 ID 中的字典序、请求槽位。九类数字读出须结合二选一及同历史配对方向，平局计半分。`terminal_rewire_response` 和 `digit_rewire_response` 比较选择符相同、两终端边相反的一对。成功和失败分层只用于事后展示。线性读不出仍可能存在非线性信息。
2. [patch](pollution_intervene.py) 取单个 Transformer 块输出、最终归一化前的残差。层号从零起算。`from3/L18/prompt/+--` 表示来自三跳、L18、请求末，终点来源相同，正确数字和物理位置都相反。以接收方的 q,v,o 和三个一致性符号 a,b,c 计算供体 `(qa,vab,oac)`。三跳到三跳的异来源供体重接终端边，保持选择符相同。同轨迹 `+++` 是自移植，另有独立随机方向对照，范数匹配 `+--`。固定前缀用供体的固定轨迹，完整生成使用供体请求末的独立前向。
3. `source_contrast` 是八格按来源符号加权的 Δm 均值，即同与异来源均值差的一半。`digit_contrast` 和 `slot_contrast` 同理。`source_when_others_disagree` 比较 `+--` 与 `---` 的半差。`source_only_vs_noise` 为 `+--` 减等范数噪声。`source_exact_contrast` 对完整生成正确指示量取同样的半差。每种供体的 `rescue`、`damage` 都以全部接收方为分母，`exact_delta` 为两者之差。最后一层块输出在较早位置的修改没有后续层可将它传给数字位置，可用作结构性零效应检查。
4. `rope` 只支持不缩放、全维、非滑窗 RoPE。预填充在选择符前截止，K 旋转角为相对位置差乘 0、0.5 或 1。目标与无关事件使用相同处理方式，操作后恢复原缓存，检查零处理和恢复后的分差。`net_early_shift = mean(qo × (Δm_target − Δm_other))`。`net_binding` 不乘 qo，`net_exact` 比较两种处理的完整生成。KL 用基线到干预的固定数字位置全词表分布计算，记录扰动幅度。
5. `write` 的奇对称效应为两方向分差变化之半，再做目标减无关、code 减 flag。基于原生注意力、缓存 V 和输出投影计算增量，只改预测位置的注意力输出。两字段均测同一 g、f 的分差，flag 的正确答案仍为 0。该对照反映字段特异性，不能当成 flag 正确率。

如需定点扫描，单独使用以下命令。默认 patch 和 write 测四分之一层、中层、历史候选及相邻层、最后层。28 层候选为 L20，36 层为 L24。默认 rope 全层联合干预。`--layers all` 在 patch 和 write 中逐层测试，在 rope 中联合处理。指定 patch 自由生成层时必须包含在 `--layers` 内。

~~~bash
python "$E/pollution_run.py" outputs/control_heads_4b --model models/Qwen3-4B \
  --part write --n 12 --layers 23,24,25 --heads all --head-layers 24,25 --factor 2
python "$E/pollution_run.py" outputs/control_patch_8b --model models/Qwen3-8B \
  --part patch --n 4 --layers 18 --free-layer 18
~~~

### 外部数据和迁移

~~~bash
python "$E/datasets_h123.py" context --input third_party/Contextpollute/data --out outputs/cp_control.jsonl
python "$E/pollution_suite.py" --model "$M" --parts external --input outputs/cp_control.jsonl --audit
python "$E/pollution_suite.py" --model "$M" --parts external --input outputs/cp_control.jsonl
~~~

[外部检查](pollution_external.py) 只对 H123 的 test 划分运行，要求 clean 与变体拥有相同工具和金标。没有可核验工具调用金标、长度溢出的样本分别计数。相同 dataset、group 内先聚合，再按 group 等权汇总。外部测试集不随 stage 改变，重复运行不构成新验证。仅做外部小样本调试可调用 `python "$E/pollution_external.py" outputs/cp_control.jsonl outputs/ext_debug --model "$M" --n 8`。只对模型输出判分，不执行工具。

以本次本地 Qwen3 分词器审计为例，600 对 ContextPollute 输入中 434 对有两个可移动且词元清单一致的边界，166 对边界不足。该计数是输入覆盖率。原始 clean 与 polluted 的对比可保留全部可判分样本，移动对比只使用通过校验的子集。不同模板需重新审计。固定工具 ID、格式和插入痕迹都可能影响外部结果。

[多来源任务](pollution_transfer.py) 用循环排列平衡每个来源的物理槽位，没有穷举所有排列。严格完整输出为去首尾空白后等于 K-xxxx。`leading_exact` 单列首个完整代码，`unmatched` 进入总分母。`all_requests` 为固定顺序下所有请求都答对的顺序占比。记录和散文采用相同内容，分析时按任务配对。更换模型可使用另一份兼容本地 Transformers 的自回归权重，跨架构只在完成相应测试后报告。

## 产物与复现

默认输出在 `outputs/source_control/<模型目录名>/<阶段>-<样式>-g<间隔>-s<种子>-n<组数>/`。同一命令可续跑，每个任务单独保存。模型路径、设置或推理程序改变会触发清单检查，换新 `--out`。不要原地替换权重。清单没有计算整个权重文件的哈希，请另存模型固定版本和本次 Git 提交号。

- `overview-<部件>.csv` 汇总本次选择的标量。`primary=1` 标出预设主对比，只有主设置的 confirm 用于正式推断。`reports-<部件>.zip` 收集本次命令的 JSON、CSV 和总览。不同部件组合各有自己的压缩包。
- Study 1–3 各部件的 `paired.csv` 为逐条件信息，`family_stats.csv` 为逐任务标量，`summary.json` 含曲线及区间。逐任务 JSON 保存干预明细。`transfer` 与 `external` 用逐任务 JSON 和汇总。`trace/readouts.json` 与 `probe_oof.csv` 为跨折读数。投影 `.npy` 留在本地，未收入结果包，重算探针前需保留。
- 离线复算可用 `python "$E/pollution_report.py" <部件目录>` 与 `python "$E/pollution_probe.py" <trace目录>`。`pollution_history.py` 读取 `results/source_study`，输出 12 行旧结果。已有模型的干预效果和本轮随机模型的测试日志必须分开保存。

回传时优先保留每批的 `reports-*.zip`、模型版本和命令。若个别部件中止，保留已完成的任务和异常信息，不用删除失败任务重建一批。
