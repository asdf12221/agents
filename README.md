# HistoFlow + ThermoLoop · Agent 隐式上下文污染的定位与修复

[当前基线](baseline.json) · [方法与设计依据](docs/METHOD.md) · [实验脉络](docs/EXPERIMENTS.md) · [结果与复核](results/dual_hr/README.md) · [运行与比较](docs/REPRODUCE.md) · [进度](STATUS.md)

用户确认修改订单地址。历史里恰好有一次同名调用，订单号、街道和城市都对，唯独少了邮编。工具已返回校验失败。模型再次尝试时，仍可能生成字段不全的调用。**这条历史与请求高度相关，直接按相关性保留它有风险，整轮删除又可能丢掉需要的参数。**

我们研究三个问题。哪次交互对当前决策的影响异常？减弱它以后，模型能否在局部改变决定？修复后的工具调用实际做对了吗？[案例与分支对照](docs/METHOD.md#case)来自 Qwen3-1.7B 的 ContextPollute 检查批次。

## 当前基线

**HistoFlow C8-linked v2m + ThermoLoop v5 Dual-HR + SchemaGuard**，实验键为 `v2m_lex_v5_dual_hr_sg_in` 和 `v2m_lex_v5_dual_hr_sg_out`。后续改进默认与它及未干预的 `vanilla` 同批比较。`v5 Clean` 是去掉备用判据的对照，`v4.5 Dual` 是保留两种修复算子的对照。

| 步骤 | 系统做什么 | 哪组结果促成了这个选择 |
|---|---|---|
| [定位历史轮次](docs/METHOD.md#locator) | 在 8 个层深提取每条消息的 10 维影响特征。仅用干净历史学习整体轨迹和层间变化，将调用与回执作为一轮排序。 | 早期闭环中，1.7B 首批单消息方案救回 0/16 个诱发失败，整轮方案救回 5/16。两者还改变了触发条件。 |
| [判断是否干预](docs/METHOD.md#audit) | 沿原始草稿试探性地削弱候选轮，检查首次预测变化处的熵和受影响位置数。主判据失败时再检查逐头上限或第二候选。 | 在跨域 Clean 对照中，移除翻转数限制使干净误伤从 4 增至 15，诱发救回仍为 18/83。 |
| [修复与复查](docs/METHOD.md#repair) | 对选中的一轮逐头调低注意力，重算其后最多 512 个前缀位置，重新生成。工具结构等级下降时退回原稿。 | 同域 Dual-HR 加入结构检查后，污染侧改错数从 18 降至 8，救回数保持 42。 |

基础模型冻结。定位器需要训练。审计需要额外前向计算，最终有条件地重算和解码。运行时的判断只用模型输出、历史及工具定义。评测另有使用真实注入区间的 `gt_decode`，单列为参照。

## 已有结果

[固定快照 `e535a06`](https://github.com/asdf12221/agents/tree/e535a0677ccd8ef1891e3c4edcbe9c5dfb44fab6) 的同批生成结果。ContextPollute OOD 的 328 个任务族各取一对干净与污染历史，在 Qwen3-1.7B、Qwen3-4B、Llama-3.2-3B-Instruct 上共 984 对。`in` 使用同域定位器，`out` 使用其他域的干净历史拟合定位器。下表除末列外均为 `in`。

| 方法 | 污染正确 /984 | 干净正确 /984 | 两侧均对 /984 | 诱发救回 /83 | 干净误伤 /609 | 同域综合 | 跨域综合 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vanilla | 585 | 609 | 526 | 0 | 0 | 60.67% | 60.67% |
| v4.5 Dual | **621** | 607 | 562 | **39** | 7 | 62.40% | 61.43% |
| v5 Clean | 618 | 610 | 561 | 36 | 5 | 62.40% | 61.53% |
| **v5 Dual-HR** | 619 | **610** | **563** | 38 | **5** | **62.45%** | **61.59%** |

选择 Dual-HR 作为工程基线的理由是两种训练条件下的综合表现及统一的修复算子。污染侧正确率从 **59.45% 提至 62.91%**。综合正确率把两个视图等权计入，提升 **1.78 个百分点**。同域比 Clean 多答对 1/1,968 个视图，按任务族配对的区间包含零。若只关心污染侧，v4.5 仍是重要对照。

**主要缺口**　83 个诱发失败中，单轮注入救回 38/66，多轮注入救回 0/17。后者来自 12 个任务族且均为同一污染类型。外部 BFCL 和 IPI 合计仅 5 个诱发失败，救回 0 个。`fresh` 在往轮已经评测过。以上数据属于开发与探索性验证。

[原始汇总](results/c8_d5/thermoloop_v5_clean/) · [按模型、路由和污染轮数拆分](results/dual_hr/README.md) · [原始调用 ID 捷径审计](results/dual_hr/README.md#metadata) · [为什么不同轮次不能直接相减](docs/EXPERIMENTS.md#versions)

## 先看数字，再决定跑什么

在仓库根目录用 Python 3.11+ 可直接读取提交的汇总，无需 GPU、权重或原始对话。

~~~bash
python baseline.py
python baseline.py --regime in --by-model
python baseline.py --split fresh
python baseline.py --dataset bfcl
python -m unittest discover -s tests
~~~

[运行手册](docs/REPRODUCE.md)列出缓存、数据、模型路径与新实验比较命令。推理入口 [run_thermoloop_v5_clean.py](experiments/c8_d5/run_thermoloop_v5_clean.py) 同时运行多组方法，文件名中的 `clean` 不决定基线。用 [baseline.json](baseline.json) 的实验键取数。根目录 `run.py` 保留给[早期来源控制研究](experiments/histoflow_h123/SOURCE_CONTROL.md)。

## 研究记录

- [实验脉络](docs/EXPERIMENTS.md)按问题追溯来源绑定、Attention 与 MLP、HistoFlow、D5、训练数据和闭环消融，列出关键反例与保留理由。
- [历史分支索引](docs/BRANCHES.md)按固定提交查找实验、结果和协议。
- [证据索引](results/README.md)保留旧研究的先导结果和任务级配对依据。[协作约定](AGENTS.md)说明后续如何登记可比较的新数据。
