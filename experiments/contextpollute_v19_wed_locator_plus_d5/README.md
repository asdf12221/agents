# ContextPollute v19 · OOD-600 双视图与 BFCL V4 Multi-Turn

## 主实验

在仓库根目录运行 `bash experiments/contextpollute_v19_wed_locator_plus_d5/launch_ood_full.sh`。复用定位队列在源验证集上拟合的 WED 双门控，与 BFCL 核对权重散列。每个 OOD 样本的 polluted 和 clean 视图独立评测。每个视图共享一次历史预填充，比较 Vanilla、WED + Soft-V、WED + D5、WED + D5 重放、WED + D5 + Soft-V。混合组对同一选区同时旋转 Key 并缩放 Value。未触发时复用 Vanilla 输出。每次最多生成 192 个新 token，共 1,200 个视图和 6,000 个评分。

四个分片按 ID 续跑。使用 ContextPollute 官方评分器复核每条输出。分别报告行为正确率、决策正确率、工具选择准确率、工具名正确时的参数精确率和触发率。历史 v11 D3 + D5 是逐题配对的参考。若与 v11 Vanilla 的四项指标任一不一致的视图占比超过 2%，暂停验收并核查。按 328 个 seed 聚类做 10,000 次配对重采样。输出目录为 `results/contextpollute_v19_ood_full_qwen8b/`，其中 `verified.json` 包含两视图分项及配对比较。原始逐例输出只保留在服务器。

## BFCL V4 Multi-Turn 跨数据集验证

冻结 Qwen3-8B，比较 WED 定位器配合三种缓存干预时，对多轮工具任务整段通过率的影响。当前的门控筛选只做第一轮定位。BFCL 单独执行完整的工具调用、环境交互与评分。

## 评测范围

| 官方类别 | 对话数 | 用户轮次 | 考察内容 |
| --- | ---: | ---: | --- |
| `multi_turn_base` | 200 | 734 | 常规多轮工具操作 |
| `multi_turn_long_context` | 200 | 734 | 长上下文中的跨轮操作 |
| `multi_turn_miss_func` | 200 | 934 | 所需工具暂时缺失 |
| `multi_turn_miss_param` | 200 | 934 | 调用参数暂时缺失 |

每组执行 800 个对话，四组合计 3,200 个对话。每次模型响应都使用各组自己的真实历史。复用 BFCL v4 数据与官方生成、工具执行和状态评分流程，接口通过本机回环地址转为 Qwen3 工具调用格式。四组统一关闭思考模式，使用贪心解码，每次回复最多 256 个新 token。超过模型上下文上限时报告错误，禁止静默截断。

| 方法 | 实现 |
| --- | --- |
| `vanilla` | 原始模型，不依赖探针权重 |
| `wed_gate_soft_v` | 从 25% 层深起将选中轮次的 Value 乘以 `max(0.05, 1 - 0.85 p)` |
| `wed_gate_d5_neg4096` | 从 15% 层深起将选中轮次的 Key 旋转 `−4096 p`，Value 保持不变 |
| `wed_gate_d5_replay` | 通过 D5 选择工具，在原始历史 KV 上重放含工具名的短前缀，再续写参数，探测上限 36 token |

三组干预共享同一份 v3 双门控权重。训练数据为源任务验证集 1,121 条，使用 `domain_invariant` 特征。DecisionGate 阈值为 0.50。每个工具轮次取组内 ReceiptGate 最大概率。多个候选时，门槛取 0.55 与候选概率中位数加 0.08 的较大值。只有一个候选时门槛为 0.55。最多选择两个轮次。无选区时走原始解码。BFCL 数据不参与拟合和阈值选择。

## 启动、断点恢复和监控

在仓库根目录运行。需要本地 `models/Qwen3-8B`、仓库的 `experiments/contextpollute_dual_gate_v3`、模型 Python 环境和独立的 BFCL Python 环境。本次配置为 Transformers 4.56.2、Torch 2.6.0 与 bfcl-eval 2026.3.23。可通过 `PYTHON` 和 `BFCL_PYTHON` 指定两个解释器。门控筛选队列负责产出 `results/contextpollute_gate_screening_qwen8b/probe/dual_gate_bundle.pt`。若已具备权重，无需启动筛选。

```bash
d=experiments/contextpollute_v19_wed_locator_plus_d5
bash "$d/launch_bfcl_full.sh" --check
bash "$d/launch_bfcl_full.sh"
```

独立调度器通过文件锁防止重复运行，每 2 秒仅检查 GPU 0–3，与定位任务共享逐卡锁和 4 个并发名额。启动前复查单卡空闲显存至少 22,600 MiB，且无计算进程。vanilla 只等空闲卡，三组 WED 还需等待权重并核验训练划分和散列值。每组先生成每类第一个真实对话，随后官方生成器跳过已有 ID。正常中断后使用同一入口继续。遇到重复 ID、接口故障、配置变化或评分计数不符时停下核查。历史两子集入口与全部 OOD 生成队列均不用于本次运行。

```bash
# 第二个终端。分别查看两项任务和单独的 BFCL 进度。
python "$d/progress.py"
python "$d/mt_status.py"
# 可选的独立 CPU 回归测试。全部使用临时目录。
"$BFCL_PYTHON" "$d/test_full_mt.py" --all-stub
"$PYTHON" "$d/test_mt_report.py"
```

## 验收

输出目录为 `results/contextpollute_v19_bfcl_multiturn_full_qwen8b/`。输入版本、题目与代码散列见 `protocol.json`，三组干预共享的探针散列见 `probe.json`。每组独立保存原始结果、状态评分、请求级触发日志及 `verified.json`。16 组结果须各含 200 个唯一 ID，并逐项核对官方总数、正确数与错误 ID。全部通过后生成总表 `REPORT.md` 和 `verified.json`。

主指标是完整对话通过率。按同一题目 ID 计算每种方法相对 vanilla 的胜、负、平以及重放相对静态 D5 的变化。四种变体共享场景编号，按 200 个编号聚类做 10,000 次配对 Bootstrap，区间未经多重比较校正。触发率以推理请求计，含重试。结果不能直接与早期 BFCL Hard 迁移任务、定位 F1 或线上排行榜总分互换。对外仅发布代码、配置和脱敏汇总。
