# 复核已提交结果，或在同一基线上运行新比较

[基线清单](../baseline.json) · [方法](METHOD.md) · [结果口径](../results/dual_hr/README.md)

当前固定 [e535a06](https://github.com/asdf12221/agents/tree/e535a0677ccd8ef1891e3c4edcbe9c5dfb44fab6) 的 v5 代码、导入所需的模块和十份汇总。`baseline.json` 声明取数对象和原实现的关键默认值。`baseline.py` 读取它来做离线比较，推理程序仍使用原实现的参数。只编辑清单不会改变模型计算。

## 1　离线查看基线

在仓库根目录用 Python 3.11+ 执行。下列命令只读已有 JSON，使用标准库。

~~~bash
python baseline.py
python baseline.py --by-model --regime in
python baseline.py --split fresh
python baseline.py --dataset bfcl
python baseline.py --dataset ipi
python baseline.py --compare v2m_lex_v5_dual_hr --regime in
python baseline.py --compare v2m_lex_v5_clean_sg --compare v2m_lex_v5_1pass_sg --regime out
python -m unittest discover -s tests
~~~

`P/C/B` 为污染、干净和两侧都正确的个数。`R/H` 为污染侧由错变对和由对变错，`CH` 为干净侧改错。`IR/n` 的分母只含原生干净成功且污染失败的对。`vs V` 和 `vs HR` 分别以同批 Vanilla 与 Dual-HR 为参照，单位为综合百分点。两域使用相同的原生对照，不能把两域的原生结果相加。配对区间另用 NumPy 执行 `python results/dual_hr/check_intervals.py`。

## 2　准备真实模型运行

以下为 Bash 示例。需要本地模型、可用的 BF16 推理环境、原始任务与可信的本地缓存。仓库没有提供模型权重、个人历史、原始数据集、预计算分数或 GPU 驱动。`--root` 指向存放数据的工作根目录，允许与代码仓库分开。每个模型、数据集和设置使用独立输出目录。

~~~bash
python -m pip install -r requirements.txt
python -m experiments.c8_d5.run_thermoloop_v5_clean --help
export ROOT="$HOME/icml2027/projects/steering-agent"
export RUN="outputs/dual-hr-review"
~~~

| 输入 | 实现读取的位置 |
|---|---|
| Qwen 权重 | `$ROOT/models/Qwen3-1.7B` 或 `$ROOT/models/Qwen3-4B` |
| Llama 权重 | `$HOME/icml2027/models/Llama-3.2-3B-Instruct`。原程序对 Llama 使用独立位置。 |
| CP 与评测器 | `$ROOT/third_party/Contextpollute/data/test_ood_600.jsonl` 和 `$ROOT/third_party/Contextpollute/training/eval/lib_pollute_metrics.py` |
| R4 轨迹缓存 | `$ROOT/results/agentflow_traj/caches/<model>/<dataset>.pt`。`<model>` 是小写命令行别名。即使传入定位分数，也会读目标域的缓存来对齐输入。 |
| BFCL 与 IPI | `$ROOT/results/histoflow_v4_slim/data/bfcl_mt_test.jsonl`、`$ROOT/results/histoflow_security_ipi/data/bfcl_ipi/bfcl_ipi_distractor_test.jsonl`。另传 `--bfcl` 指向 BFCL v4 的 data 目录，需要题目文件和 `possible_answer/`。 |
| 预计算定位分数 | 原运行使用 `$ROOT/outputs/thermov5-detectors/{17b,4b,llama32}_cp_v3_scores.json` 等模型与数据集对应文件。结构为 域 → UID → clean/polluted → scores_by_loc。不能混用模型、消息排列或域。 |

[缓存读取](../experiments/c8_d5/detector.py)会加载本地对象。[数据对齐](../experiments/c8_d5/cohort.py)和评测要执行本地评测器代码。只使用可信文件，保持模型、Tokenizer、模板和 schema 一致。CP 的生成侧沿用历史 D5 模板处理，轨迹侧是原生模板，覆盖不足或模板差异要单列。

### 已有对应缓存与历史分数

~~~bash
SCORES="$ROOT/outputs/thermov5-detectors/17b_cp_v3_scores.json"
test -s "$SCORES" && python -m experiments.c8_d5.run_thermoloop_v5_clean \
  --root "$ROOT" --model qwen3_1.7b --dataset cp --batch all328 \
  --regimes in out --seed 42 --det-cache "$SCORES" --out "$RUN/17b-cp"

python baseline.py --summary "$RUN/17b-cp/summary.json"
~~~

4B 和 Llama 对应 `--model qwen3_4b`、`--model llama32_3b`。同时替换分数路径和输出目录。跨模型合并时，分别传入同一协议的结果。该命令按模型计数相加，不会从摘要推断 UID 对齐，需事先核对各自的 `rows/`。

~~~bash
python baseline.py --summary "$RUN/17b-cp/summary.json" \
  --summary "$RUN/4b-cp/summary.json" --summary "$RUN/llama32-cp/summary.json"
~~~

### 没有历史分数，使用自己的数据重新拟合

如果已经有可信的 `cp.pt`，可跳过提取，直接跑下方的 `in` 命令。若需要自行构造缓存，[提取脚本](../experiments/agentflow_traj/extractor_traj.py)要求与[构造器](../experiments/agentflow_traj/data_native.py)兼容的 JSONL。训练输入应使用独立干净历史，测试输入包含成对历史、标注和任务协议所需字段。自行搭建时指向新工作根目录，不覆盖既有缓存。

~~~bash
# CP_TRAIN 指向自行准备的独立训练输入，ROOT 下应已放好模型与测试数据。
python experiments/agentflow_traj/extractor_traj.py \
  --model "$ROOT/models/Qwen3-1.7B" --train "$CP_TRAIN" \
  --test "$ROOT/third_party/Contextpollute/data/test_ood_600.jsonl" \
  --n-depth 8 --split-seed 142 --max-length 8192 \
  --out "$ROOT/results/agentflow_traj/caches/qwen3_1.7b/cp.pt"

python -m experiments.c8_d5.run_thermoloop_v5_clean \
  --root "$ROOT" --model qwen3_1.7b --dataset cp --batch pilot \
  --regimes in --seed 42 --out "$RUN/17b-refit-in"
python baseline.py --regime in --summary "$RUN/17b-refit-in/summary.json"
~~~

此例新拟合包括 Flow 和 NLL 多种消融，默认 90 epochs。定位器只读拟合、校准部分的干净特征。预计算模式读取既有分数，命令行 seed 不会重新控制已经拟合的定位器。用 `--limit 2` 可以在新目录验证连通性，仍需要训练或现成分数。只有输入、代码、分数和命令完全相同且本次运行中断时才用 `--resume`。旧输出目录中的 `detector_v3_scores.json` 会被自动复用。

## 3　能复现到哪一步

- **可离线精确复核**　五份完整摘要的 77 个键，包括 Vanilla、两种域的各 38 个变体。三份 M2/M3 开发摘要和一份 M1 评分表使用不同结构，见[消融](ABLATIONS.md)。
- **有原始缓存才可重放**　传入匹配的 `--det-cache`。先确认文件存在且含所需域。传入不存在的路径会改变加载路径，不能视作已加载。原运行预计算驱动、完整分数、个别模型修订号和全部工具链版本未随 `e535a06` 提交，不能保证从空环境逐字重建。
- **跨域重新拟合属于新条件**　v5 旧缓存的 CP/out 拟合来自 BFCL 214 条和 IPI 233 条，合计 447 条，校准 119 条。按来源 ID 去重后分别为 360 和 110 个，两个池共享 33 个来源。上一轮跨域拟合为 721 条。当前脚本不传 `--det-cache` 且请求 `out` 时，会读 `cp/bfcl/ipi/inj` 四个域的轨迹，使用[来源过滤](../experiments/c8_d5/run_thermoloop_v3.py)排除目标和拟合/校准冲突。与历史预计算的来源集合不同。
- **CP 取样**　[分组函数](../experiments/d5_replay/protocol.py)用种子 17043 对任务族和族内行做确定性哈希排序。`all328` 是 96+96+136 个不同族各取一条。`all` 在 CP 取全部输入行，两种分母不同。外部数据集用 `--batch all`，按参考调用和最后请求筛选。
- **缺失与停止**　无定位结果、没有可用候选或候选轮不足两轮时保留原稿。生成采用贪心解码、最多 192 Token。CP 的 `gt_decode` 知道完整注入区间，只作为独立参照。最终按各自完整文本打分，不把一次 Token 翻转当成功。

## 4　下一次提交怎样比较

1. 留存提交号、权重与 tokenizer 修订、评测器版本、每个缓存校验值、训练与校准来源、种子、解码配置、命令和运行状态。将原始对话与逐条输出留在受控位置。
2. 比较新方法时，在同一批次产生 `vanilla`、`v2m_lex_v5_dual_hr_sg_{in,out}` 和新方法。按任务与视图复用同一草稿。新增臂可以用 `python baseline.py --summary <文件> --compare <不带域后缀的键>` 读取。若新实验只跑一个训练域，要同时传 `--regime in` 或 `--regime out`。
3. 报告定位覆盖、干净与污染的 P/C/B、R/H、IR、CH、无效输出和额外计算量。若新实验更改数据或判分，在新协议下同时重跑基线。由任务级数据计算直接配对差，不拿两条相对 Vanilla 的区间判断谁胜谁负。
4. 旧原始摘要没有完整保存所有臂的结构失败次数或推理延迟。这两项不能从 `clean_harm` 或触发率反推，标为未记录。
