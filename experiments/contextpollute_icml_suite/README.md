# HistoFlow 实验套件 · 修订版

对应 [实验计划](https://github.com/asdf12221/agents/blob/main/docs/EXPERIMENT_PLAN.md)。解压到 agents 仓库的 experiments/ 下，以下命令从仓库根目录运行。使用一个新目录保存本次输出。保留原始 ZIP 和已有实验记录。本套件未附带模型、数据、训练后权重或论文结果。

## 先运行验证

本地验证环境为 Python 3.12、NumPy、PyTorch 2.7.1 和 Transformers 4.53.3。服务器请使用与本机 CUDA 匹配的 PyTorch。真实 E/G 还需要原仓库 experiments/contextpollute_dual_gate_v3 的模板与跨度工具，E 依赖 third_party/Contextpollute 的官方评分器。

```bash
S=experiments/contextpollute_icml_suite
python3 "$S/test_revision.py" -v
python3 "$S/test_icml_suite_cpu.py"
```

test_revision.py 在随机初始化的小型 Llama 上实际运行前向、11 个分支、恢复、吞吐计时和双视图聚合。事件位置及评分函数在此测试中为模拟输入。测试断言覆盖未来信息隔离、原始位移方向和低通、重复 seed、缺失配对、缓存映射和校准下限。test_icml_suite_cpu.py 使用合成数据检查七阶段流程。测试的命中率没有研究含义。

## 1. 定位器筛选 R/A/B/C/D

```bash
S=experiments/contextpollute_icml_suite
export TRAIN_JSONL=third_party/Contextpollute/data/val.jsonl
export TEST_JSONL=third_party/Contextpollute/data/test_ood_600.jsonl
CACHE=results/detector_v3_master_ablation_qwen8b/v3_features_cache_qwen8b.npz
# 先小规模跑通，输出不要并入正式实验
GPU_ID=0 SEEDS=42 EPOCHS=2 OUT_ROOT=results/icml_debug bash "$S/run_p0_cache_suite.sh" qwen8b
# 正式候选，140 epochs 与原 v4 默认训练预算对齐
GPU_ID=0 SEEDS=42,43,44 EPOCHS=140 OUT_ROOT=results/icml_v2_cache bash "$S/run_p0_cache_suite.sh" qwen8b qwen4b
```

- 仅加载可信来源的 NPZ。支持 fit/train/tr、cal、test/te。优先从原始 JSONL 的 id 和 seed_id 或 provenance.seed_id 回填并校验，也可使用自带真实 *_seed_ids 的缓存。缺失映射、重复映射、跨分割 seed 重叠、污染拟合或校准样本均停止。不会把 sample_id 猜成 seed_id。组内多个样本必须保留。
- A 输出 module_a_36d_summary.json 和每个训练种子的事件分数 NPZ。原 12 组外增加 kNN、AE、RealNVP 和 GRU 的 JointContext 版本，拼接原始和当前上下文后标准化。这是同信息输入的联合建模对照，不能等同于严格条件密度建模。最优简单基线按本批开发分数挑选，配对区间用于探索，确认实验要另行冻结方法。
- B 对每个训练种子独立执行。无 Copula 的交互用 B3−B1，有 Copula 时用 B4−B2，分别对 Insufficient 与 Wrong 求差，并给出聚类区间。乱序只操作前缀。当前序列层没有显式位置编码，因此对顺序的敏感性也可能来自最近事件作为查询。缓存隐状态本身仍可能携带历史。
- C 在同一检查点比较 Residual、NLL 和融合；积分步数为 2/4/8/16。输出 module_bc_summary.json，按 per_seed 读取。B/C 的耗时只包含特征缓存之后的操作，单条评分不包含模板、特征提取或生成。
- D 固定以 42 对独立校准 seed 划分融合与阈值组，不随训练种子变化。每组取最大分。1/5/10% 风险档至少需要 99/19/9 个独立校准单位。不可行的档位为 null，E 拒绝在该档生成。组级风险需满足交换性，OOD 上报告真实观测值。TPR@10 是另一个描述性的测试 ROC 工作点。
- 多模型启动脚本默认 120 epochs，可显式覆盖。指定全新 OUT_ROOT，脚本遇到已有模型目录会停止。五模型可去掉末尾模型标签。每个种子会完整重跑 B/C，先核对显存和时间。

## 2. E 真实生成与配对统计

```bash
S=experiments/contextpollute_icml_suite
MODEL=models/Qwen3-8B
CACHE=results/detector_v3_master_ablation_qwen8b/v3_features_cache_qwen8b.npz
SCORES=results/icml_v2_cache/qwen8b
# 小样本检查实际模板、事件对应关系及官方评分器
python3 "$S/run_rollouts.py" E --model "$MODEL" --cache "$CACHE" --scores "$SCORES" --out results/e_check --limit 4 --alpha 10
# E1 真实固定触发集合，分别按各定位器自己的分数选 Top-1
python3 "$S/run_rollouts.py" E --model "$MODEL" --cache "$CACHE" --scores "$SCORES" --out results/e_fixed --fixed-gate A11_DualFlow --locators A3_kNN A9_PointFlow A10_SeqFlow A11_DualFlow --ops orig_d5
# E2 去掉 fixed-gate，使用独立阈值。gt 仅作已知位置参照
python3 "$S/run_rollouts.py" E --model "$MODEL" --cache "$CACHE" --scores "$SCORES" --out results/e_ops --locators gt A11_DualFlow --ops delete_reprefill hard_mask soft_logit_bias key_scaling value_scaling random_rotation orig_d5 nyquist adaptive nyq_adapt
```

- 默认训练种子 42、36d，按需传 --seed、--mode、--strength。每次指定全新 --out 目录。若要跑 71d，先单独运行 exp_a_baselines.py --feature_mode 71d --cache "$CACHE" --out_dir "$SCORES" --epochs 140 --seeds 42,43,44。仅支持与检测缓存同模型、同数据和同消息顺序。传 --data 指定与缓存对应的测试 JSONL。
- 使用已归档定位分数，核对缓存 SHA、事件编号、视图、seed 和非 system 消息数量。正常定位器在轨迹最高分严格超过已固定阈值时干预一个事件。GT 选所有标注事件。提前用 --limit 检查模板跨度，尤其是合并多个工具回执的模板。这里没有复用 v2.2 末轮保护或连续门控。
- 使用本地 Hugging Face 模型，eager 注意力和贪心解码。硬/软 Mask 真正传入每步注意力。删除分支从输入 token 删除指定范围再 Prefill。RoPE 使用模型 inv_freq，从 floor(0.15 × 层数) 起编辑，原始偏移 −4096，自适应偏移 −clip(2L,4096,16384)，Nyquist 使用原仓库波长低通。原始公式参见 experiments/contextpollute_gt_rope_ablation/run_gt_rope_ablation.py。默认强度 1。
- 输出 config.json、rows.jsonl、records.json、metrics.json。未触发时复用同条 Vanilla 输出及时间，标记 reused_vanilla。生成开销不包括离线特征和定位。按 sample_id + view 配对，按真实 seed 聚类抽样并保留全部样本。误伤率按样本，单侧上界按每 seed 是否发生过误伤。固定触发的离线汇总仅纳入触发掩码完全相同的方法，不会伪造结果。外部汇总记录必须包含 sample_id、seed_id、view、beh_acc、triggered，并建议完整提供 tool_acc、arg_acc 和 latency_ms。
- 本版没有执行注意力质量精确匹配、监督 D3 或所有外部任务的原生 rollout。原机理实验仍需单独运行。

## 3. F 跨域与语境对照

F2 在特征空间替换任务条件，保留序列前缀，平局一律计 0.5。这只能测上下文敏感性。F3 需要使用同一源域拟合与校准数据生成含目标域双视图的 v3 缓存。目标域需有独立 seed、干净/污染配对和事件标签，且使用源域的特征变换。不要用目标域重新拟合 PCA。外部任务适配与标签需单独核验。

```bash
# TARGET_CACHE 指向上述缓存，TEST_JSONL 指向对应目标数据
python3 "$S/exp_a_baselines.py" --cache "$TARGET_CACHE" --out_dir results/target_a --seeds 42 --epochs 140
python3 "$S/transfer.py" --cache "$TARGET_CACHE" --scores results/target_a --out results/transfer.json
```

按目标 seed 隔离出 30% 的组，只用这些组的干净数据重新校准。比较固定源阈值和目标阈值在其余相同目标组上的实际表现。未附带 BFCL、τ-bench 或 API-Bank 的已标注数据，不能将随机条件交换当作跨基准结果。

## 4. G 记忆恢复与 H 系统成本

```bash
python3 "$S/run_rollouts.py" G --model "$MODEL" --out results/g_live --ops orig_d5 nyquist soft_logit_bias hard_mask delete_reprefill --limit 20
python3 "$S/profile_model.py" --model "$MODEL" --out results/h_live.jsonl --lengths 2048 4096 --batches 1 4 --repeats 10
```

G 使用合成订单和包含错误建议的模拟回执，模型真实生成。首轮严格按 JSON 检查动作、地址和订单号。恢复保留的历史前缀后，分别重放自由回答和不含实体的固定回答，再生成第二轮。原前缀若因模板变化无法复用会停止。它测量历史前缀恢复，不等同于逆转已生成 token 的全部影响。G 的恢复时间不含前缀副本和第二轮解码。

H 使用真实模型和固定长度随机 token，执行原始 Prefill、KV 编辑或物理删除再 Prefill、固定步数解码及前缀恢复。SDPA 后端，预热一次，保存逐次记录、P50/P95 和 OOM。与 E 的 eager 结果分开展示。未测实时 LLM 特征提取与定位器一体化开销。run_p1_recovery_profile.sh 仅提供数值测试和合成张量微基准，不用于端到端加速声明。
