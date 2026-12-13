# ContextPollute v17 · D3 替代定位实验

使用同一份 Qwen3-8B 权重、Qwen 非思考模板及 ContextPollute 官方评分器。评测按样本 ID 和视图配对，每条路线包含 600 个样本的污染和干净视图。检查 Vanilla 与 v11 的逐题差异，按 seed_id 聚类重采样 10,000 次。保存完整生成文本供服务器复核，分享前须筛查内容。

| 路线 | 干预策略 | 对照 |
| --- | --- | --- |
| R1 | Vanilla 工具名与历史工具重合后才尝试旋转，检查反事实翻转 | 直接翻转、实体和置信度校验、短前缀重放 |
| R2 | 由 Qwen3 归一化后的 Query 和包含查询步的 KV 估计注意力，结合 Value 范数与实体重合度 | 原始质量、实体保护、决策冲突。默认绝对阈值 0.30 |
| R3 | 比较单段旋转前后的官方判分，学习干预收益 | 全程旋转、短前缀重放 |

R3 探究轮沿用套件默认的验证集前 200 题。该切片只有 CALL 题，每个视图最多选择三个候选单元生成标签。按验证集 seed 分五折，使用折外概率选择阈值，再用全量标注拟合的权重进行 OOD 评测。没有可干预单元的训练样本不产生标签。不要用 OOD 或 BFCL 调参。标签与权重只保留在服务器上。

BFCL 使用官方 bfcl-eval 2026.3.23 的任务、状态执行与评分器，将 Qwen/Qwen3-8B-FC 的传输方式换成本机回环地址的 Chat Completions。比较 Vanilla、R1 replay、R2 实体保护与 R3 replay。Base 和 Long Context 各 200 题，分别报告，不能直接当作 ContextPollute 的成对干净和污染视图。传输自检用模拟响应，只验证接口。

## 运行

从 agents 仓库根目录启动。需要 v3 和 v9 模块、third_party/Contextpollute 中的数据和官方评分器、models/Qwen3-8B 本地权重，以及 results/contextpollute_v11_clean_causal_qwen8b/ood600.jsonl 对照。模型环境使用 PyTorch 2.6 与 Transformers 4.56.2。BFCL 单独使用 Python 3.11 虚拟环境，安装 bfcl-eval==2026.3.23 和 soundfile。

```bash
D=experiments/contextpollute_v17_d3_replacement_suite
export PYTHON=/home/jingyue/icml2027/.envs/commcp/bin/python
export BFCL_PYTHON="$HOME/icml2027/.envs/bfcl_v17/bin/python"
export GPU_IDS=0,1,2,3
"$PYTHON" "$D/test_v17_kit.py"
"$PYTHON" "$D/test_alignment.py"
"$BFCL_PYTHON" "$D/test_bfcl_transport.py"
bash "$D/run_round.sh" ood && bash "$D/after_ood.sh"
```

三个 OOD 评测阶段支持按样本和视图续写，重新运行时必须保持相同模型、数据、分片和参数。更换配置请使用新的 OUT_BASE。阶段入口为 r1、r2、label、fit、r3、bfcl。after_ood.sh 要求 OOD 三份汇总齐全，先跑独立的一题 BFCL GPU 试验，再启动四臂正式评测。只在所有分片、唯一 ID、视图及评分核验后汇报。不同路线的计时包含不同探测、拷贝和重放工作，不能直接作为线上吞吐对比。
