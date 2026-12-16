# HistoFlow · 实验包与论文记录

先读 [STORY.md](STORY.md)，再看 [四模型证据](snapshot/RESULTS.md) 和 [研究记录表](LEDGER.md)。本目录包含 V2 的 Python 组件与新实验，无需覆盖旧版。ZIP 在 agents 仓库根目录解压，得到 experiments/histoflow_story。所有示例在仓库根目录执行，使用 Bash。默认只打印命令，带 --execute 才训练或生成。

## 最短路径

本地验证使用 Python 3.12、NumPy、PyTorch 2.7.1、Transformers 4.53.3。真实 GPU 实验沿用原训练环境及原仓库的 transformers、accelerate、模型模板依赖、experiments/contextpollute_detector_v3_ablation、experiments/contextpollute_dual_gate_v3 与 third_party/Contextpollute 的数据及官方评分器。不会下载模型。使用可信来源的 NPZ，v3 缓存含对象数组。

```bash
S=experiments/histoflow_story
python3 "$S/report.py"                    # 离线重建已有四模型结果
python3 -m unittest discover -s "$S" -p 'test_*.py' -v
python3 "$S/test_icml_suite_cpu.py"        # 单独运行原合成流程
export CUDA_VISIBLE_DEVICES=0
python3 "$S/study.py" evidence report      # 先预览
python3 "$S/study.py" evidence report --root results/story_debug --epochs 2 --seeds 42 --execute
```

最后一条只需要 v3 缓存和原始 train/test JSONL。它不加载基座模型。调试配置仍评分整个缓存，不能用 --limit 缩短。调试输出不可汇入论文。

## 准备输入

默认模型为 models/Qwen3-8B。--tag 只指定缓存和输出标签，换模型务必同时指定 --model。默认训练集 third_party/Contextpollute/data/val.jsonl，测试集同目录 test_ood_600.jsonl。另可用 --train、--data、--cache 指定。需要原始 id 和 seed_id 或 provenance.seed_id。缺失真实 seed 时不会从字符串猜测。样本应包含 original_context、polluted_context、当前工具和官方评分所需的 gold 字段。正式用 CALL 配对集，混入 ANSWER 时须单独分层。

```bash
S=experiments/histoflow_story
TAG=qwen8b
MODEL=models/Qwen3-8B
CACHE=results/detector_v3_master_ablation_${TAG}/v3_features_cache_${TAG}.npz
OLD=results/icml_v2_cache/$TAG
ARGS=(--tag "$TAG" --model "$MODEL" --cache "$CACHE" --root results/story)
# 仅当缺少缓存时运行。需模型权重，目标缓存路径必须不存在
python3 "$S/study.py" extract "${ARGS[@]}" --execute
```

## 分批运行

选择下列适用命令。每个训练或生成目录只写一次，重新运行时换 --root。默认 140 epochs，训练种子 42、43、44。先查已有 A 输出，避免无意义复跑。GitHub 归档中的日志、汇总 JSON 足够用于阅读，但生成还需要服务器上的逐事件 NPZ。

```bash
# 1. M2 匹配偏移，M3 条件消融，M5 同条件对照
python3 "$S/study.py" evidence internal report "${ARGS[@]}" --execute

# 2. 如需 M3 四联请求，换新目录；先生成并审阅模拟案例
python3 "$S/make_controls.py" --out results/probes_review.jsonl
python3 "$S/make_controls.py" --source results/probes_review.jsonl --out results/story_pairs/$TAG/probes.jsonl \
  --cache results/story_pairs/$TAG/probes.npz --model "$MODEL"
python3 "$S/study.py" evidence internal report --with-pairs --tag "$TAG" --model "$MODEL" \
  --cache "$CACHE" --root results/story_pairs --execute

# 3. M4 与 M5，将所有训练种子分别保存到 BC/
python3 "$S/study.py" bc report "${ARGS[@]}" --execute

# 4. M5/M7。若本地已有完整 A 输出则跳过 a
python3 "$S/study.py" a report "${ARGS[@]}" --execute

# 5. M1、M2 层曲线、M6。先跑 evidence 生成匹配表。
# --physical 会显著增加长度和成本。测试时可加 --limit 8，并换单独的调试根目录
python3 "$S/study.py" mechanism report "${ARGS[@]}" --physical --execute

# 6. M9。如果沿用本地已有 A 输出，指定 --scores "$OLD"。若新跑了第 4 步，则省略 --scores。
python3 "$S/study.py" main fixed operators report "${ARGS[@]}" --scores "$OLD" --alpha 10 --execute

# 7. M8 与真实模型负载
python3 "$S/study.py" recovery speed report "${ARGS[@]}" --execute
python3 "$S/exp_fg_generalization_recovery.py" --out_dir results/story/$TAG/precision
```

- A 输出需包含 module_a_36d_summary.json 及 module_a_36d_seed42.npz 等一致的种子和缓存哈希。若缺失请重新跑 a。B/C 原结果可通过 report.py 读取，目录布局为 ROOT/TAG/BC/module_bc_summary.json。报告默认在 ROOT/TAG/results.md，每次运行 report 重建，手写记录请放 LEDGER.md。
- M1/M6 默认由对齐差异给出 GT，位置共用一个物理填充点。无历史对照需要先审核样本可解答性，直接运行 mechanism.py 并加 --eligibility 文件，格式为包含字符串样本 ID 的 JSON 数组。加载真实模型时先用数条记录确认 span 和官方评分。注意当前 agent 模板可能合并多个回执，务必人工校验。硬件显存不足时缩小最大长度并披露排除情况。
- main 比较自然触发，fixed 使用 Dual 的触发集合重新生成，operators 只跑第一个训练种子，对 GT 与 Dual 做算子对照，均包含 Vanilla。默认简单基线 A6_Autoencoder，若预先按已有开发结果选择，Qwen3-4B 可传 --baseline A5_GMM。--operator 只改变 main、fixed、confirm。--limit 仅影响真实生成与机制诊断。按同样样本核验 Vanilla 可重复性，audit.py 跨训练种子聚合后按 seed 做配对区间。如不同批次的 Vanilla 行为不一致，汇总会停止，先排查后端和模板。
- G 的固定中间消息隔离了重复实体，真实生成使用模拟业务回执。profile_model.py 使用随机 token 和真实模型，保存 profile.jsonl。默认包含 32K × B8，需注意模型上限和显存。可手动运行 --lengths 2048 4096 --batches 1 4。计时不含实时特征提取。exp_h_sys_profiler.py 仅为随机张量微基准。
- 新的 ridge 为线性条件均值与共享残差协方差。joint_residual 为同一代码库的单块条件 FM 残差参照，不能署名为 Flow-CAD 的官方复现。默认 36d 与 internal 22d 各自独立训练。只有 --with-pairs 才生成四联配对分析。PCA 和参考特征必须一致，若校验失败，检查原始训练顺序、软件版本和模型精度，禁止强行跳过检查。

## M10 确认性测试

先在开发集上确定主模型、阈值预算、允许的最大干净损失、基线和分析协议，填入 LEDGER.md。使用相同模型权重和软件环境，保存权重校验值。新的测试文件必须另外准备，需从独立任务来源得到真实 gold，脚本不会从 OOD-600 随机划分并声称独立泛化。

```bash
# 使用已有 A 结果时传 --scores。如果用默认 A 输出则省略。
python3 "$S/study.py" freeze "${ARGS[@]}" --scores "$OLD" --execute
LOCK=results/story/$TAG/frozen.json
NEW=(--tag "$TAG" --model "$MODEL" --root results/confirm --data data/independent.jsonl \
     --cache results/confirm/$TAG/new_features.npz --lock "$LOCK")
python3 "$S/study.py" extract a confirm transfer report "${NEW[@]}" --execute
```

confirm 核对代码哈希、训练文件、参数、开发/新测试文件及 seed 隔离、复现的阈值。复拟合可能因 GPU 非确定性触发严格校验失败，严禁看新集表现后重调阈值。冻结文件仅做一致性核验，没有导出训练好的模型权重。确认集必须由独立保管者控制访问；不能把重新拟合且查看过标签的实验包装成盲测。transfer 是次要迁移诊断，用 30% 的目标组提供干净校准，其余相同目标组比较两套阈值，不能混入确认主表。

## 输出与成本

| 阶段 | 位置（相对 ROOT/TAG） | 主要开销 |
| --- | --- | --- |
| evidence / internal | 各自的 evidence.json 和逐事件分数 | 重训小模型，默认每种子六种配置 |
| controls | probes.jsonl、probes.npz | 原始训练集与四联组特征提取 |
| a / bc | A/、BC/ | 同一份 v3 特征缓存 |
| mechanism | mechanism/diagnostics.jsonl、mechanism.json | 逐条件生成，eager 注意力 |
| main / fixed / operators | 各种子目录的 records.json、metrics.json，跨种子 *_paired.json | 每种策略重新生成，未触发复用 Vanilla |
| recovery / speed | recovery/recovery.json、profile.jsonl | 多轮生成和全模型负载测试 |
| confirm / transfer | confirm_paired.json、transfer_*.json | 新数据、阈值核验和生成 |

本地测试仅覆盖合成数据和微型随机 Llama。仓库真实统计来自只读快照，未在本机复跑大模型。请勿把样本原文或生成日志直接提交到公开仓库。
