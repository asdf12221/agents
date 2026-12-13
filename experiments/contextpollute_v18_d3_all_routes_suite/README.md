# ContextPollute v18 · 十三条历史污染定位路线

本轮对比各种定位规则对工具选择和参数生成的影响。所有 OOD 组使用同一份 Qwen3-8B、工具定义、消息模板、原子工具轮次和官方评分器。在每个样本的两个视图内分别与 vanilla 配对。

## 实验分组

| 脚本组 | 检验内容 |
| --- | --- |
| R1 | 初次工具名与历史工具重合时，检查老化是否改变工具选择，再比较实体保护和前缀重放 |
| R2 | 按 Value 范数加权的注意力归因，比较原始分数、实体保护和决策冲突门控 |
| R3 | 在验证集前 200 条构建逐轮反事实标签，按 seed 做 5 折折外阈值选择，再评估门控 D5 和重放 |
| R4 / R6 / R10 | 无历史预测、原始与老化双轨仲裁、轻微偏移下的决策稳定性 |
| R5 / R7 / R9 | 归一化注意力对 RoPE 的一阶导数、中间层和末层 logit 变化、当前用户问题的历史信息增益 |
| R8 / R12 / R13 | 工具输出字段依赖保护、默认轻度老化后按需召回、当前问题与工具描述的匹配 |
| R11 | 以验证集前 80 条中的有效配对视图标定注意力头，比较全层和选定 KV 头旋转 |

R5 包含 softmax 分母的梯度项。R7 直接使用已经过末层归一化的隐藏态。R9 额外执行无历史前向，仅在两个上下文中相同的当前用户 token 上计算平均负对数似然差。这个差值是样本级信号，各历史轮次共用，不能解释为单个轮次的因果贡献。R12 使用浮点中间量恢复受保护的 Key，并保留原值以避免低精度往返误差。

## 运行

在仓库根目录使用本地 `models/Qwen3-8B`、`third_party/Contextpollute`、v3/v9 代码和已有的 `results/contextpollute_v11_clean_causal_qwen8b/ood600.jsonl`。可通过 `PYTHON` 和 `BFCL_PYTHON` 设置模型与官方 BFCL 解释器。

```bash
d=experiments/contextpollute_v18_d3_all_routes_suite
python "$d/test_v18_kit.py"
python "$d/test_alignment.py"
python "$d/test_v18_integration.py"
python "$d/check_user_tokens.py"
bash "$d/launch_v18_4gpu.sh" all_qwen8b --reuse-v17
```

- `--reuse-v17` 适用于同模型、同配置的 v17 续跑。该模式锁定 v17 和 v18 的调度入口，接续 v17 的 R1–R3 分片，通过验收后将合并结果复制到 v18。单独运行 v18 可省略该参数。
- `pilot` 仅测试新增的四组 OOD 脚本和 BFCL 的一条 base 样本。也支持 `ood` 或 `bfcl` 单阶段运行，以及指定单组名称。全量入口会先对新增的四组执行独立自检。
- 仅在 GPU 0–3 空闲显存达到 22,600 MiB 时分配任务。与 v19 共用逐卡文件锁。可以用较少的可用卡运行全部四个分片。模型进程限制为单卡显存的 90%。
- BFCL 每臂含 `multi_turn_base` 200 题和 `multi_turn_long_context` 200 题。v18 评估 vanilla、R1 前缀重放、R6 双轨和 R12 按需召回。联跑时为 v17 加入 R2 实体保护与 R3 门控重放。所有模型服务仅监听 127.0.0.1，生成和状态评估由官方 BFCL 执行。

## 验收

正式目录为 `results/contextpollute_v18_all_routes/`。自检目录为 `logs/v18_checks/`。每个 OOD 组应有 600 个唯一 ID × polluted、clean 两视图，合计 1,200 条。检查样本、视图、种子、完整实验臂及相对 v11 的 vanilla 差异，超过 2% 时暂停核查。

`ood600.jsonl` 保存合并后的逐例预测和评分，`ood600.summary.txt` 汇总触发率、行为准确率、工具名和参数指标，`paired.json` 包含胜负计数及相对 vanilla、历史 D3+D5 的差值和区间。用 328 个 seed 组进行 10,000 次配对重采样。分臂解码计时未覆盖所有共享探针、校准和反事实路径，不能直接当作部署端到端开销。
