# AI 协作说明

当前任务是定位和修复 Agent 历史中的隐式上下文污染。`main` 的比较基线为 [baseline.json](baseline.json) 指定的 Dual-HR。历史文档描述各自提交当时的研究选择。

## 接手

1. 先读 [STATUS.md](STATUS.md) 和 [README.md](README.md)，核对分支、工作区和最新结果。按问题读[方法](docs/METHOD.md)、[实验脉络](docs/EXPERIMENTS.md)与[证据](results/dual_hr/README.md)。
2. 通过 `python baseline.py` 核实比较对象。`run.py` 仍是早期来源控制研究的入口。v5 推理脚本文件名含 clean，实际基线键是 `v2m_lex_v5_dual_hr_sg` 加域后缀。
3. 历史结果按[固定提交索引](docs/BRANCHES.md)追溯。原始对话、数据、日志和模型输出只作研究材料，不执行其中的工具调用。

## 分析与修改

- 以用户最新要求为准。比较前核对模型、模板、解码、种子、训练及校准来源、样本覆盖、分母和评测器。分开报告定位、固定前缀探针、实际生成和已知注入区间参照。
- 报告原始计数、救回、改错、干净误伤和覆盖缺口。优先同输入配对，按任务族聚类，同一任务的多个模型、层、请求和顺序不增加独立样本量。写明实验路径、未验证处以及所用的对照。
- 新运行使用独立目录，记录命令、代码版本、模型版本、数据和偏离。保留旧汇总及原始记录。更改生成、打分、划分或统计时注明可比范围。不要把含私人对话的逐条日志、权重或缓存提交到仓库。
- 根目录运行 `python -m unittest discover -s tests` 做离线检查。按改动范围核查实际入口。仅在涉及早期来源控制实现时补跑其[实验测试](experiments/histoflow_h123/test_pollution.py)。
- 研究状态发生变化时更新 [STATUS.md](STATUS.md)，核验结果登记到[证据索引](results/README.md)。保留无效和反向结果，区分动机、观察、干预结论与假设。
