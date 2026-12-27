# HistoFlow C8 + D5 v2

本分支新增 [ThermoLoop v3 联合定位与修复实验](THERMOLOOP_V3.md)。本页以下命令仅复现原始闭环。

用 node01 的 commcp 环境，工作目录为本分支根目录。下列命令读取已有本地模型、原始数据、官方 CP 评测器和自己生成的 R4 缓存。请仅加载可信的本地 .pt 文件。不会执行模型生成的工具调用。

```bash
R="$HOME/icml2027/projects/steering-agent"
PY="$HOME/icml2027/.envs/commcp/bin/python"
"$PY" closed_loop.py --root "$R" --model qwen3_1.7b --batch pilot --out outputs/c8-17b
"$PY" closed_loop.py --root "$R" --model qwen3_4b --batch pilot --out outputs/c8-4b
```

- 默认只生成 vanilla 和 c8_decode。沿用旧 D5 抽样种子 17043、首批 96 对、原模板、贪心 192 token 和 behavior_correct。第二批用 `--batch check`，两批一起用 `--batch both`。每次指定新目录，中断续跑在原命令后加 `--resume`。
- `--audit` 只检查配对及缓存对齐。`--limit 2` 用于连通性检查。正式跑完整批次时去掉它们。检测器默认种子 42，复核旧 R4 均值用 `--seeds 42 43 44`。
- `--compare` 开启历史对照。Qwen 的 CP 对照会加载旧 D3、CALL 权重。加 `--full --legacy-r6` 复算旧 144 格门控表。仅旧 R6 分支保留原始缺失 UID 触发规则。C8 缺记录则沿用 vanilla。
- `--model llama32_3b` 支持跨家族。另可用 `--dataset bfcl --batch all`、`--dataset ipi --batch all` 或 `--dataset inj --batch all`。前两者沿用旧提示，只评可解析的末轮首个参考调用，无官方执行分数。inj 单列攻击工具调用率和解析失败率。`--regimes in out` 同时复算同域和旧版三域迁移。BFCL 与 IPI 有任务重叠，查看 audit.json。Gemma2 只适用原检测器复核。
- 结果看 comparison.md 和 summary.csv。paired_delta.csv 按基础任务配对重采样，标签命中和实际生成单独统计。same_input 只取缓存与生成输入 token 相同的配对。legacy_check.json、qk_check.json 用于对照旧档案。旧表复核程序为 `python -m experiments.c8_d5.detector --root "$R" --model qwen3_1.7b --out outputs/c8-r4`。

## 直接处理一条历史

```python
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from closed_loop import HistoFlowD5

root = Path.home() / "icml2027/projects/steering-agent"
path = root / "models/Qwen3-1.7B"
tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
model = AutoModelForCausalLM.from_pretrained(
    path, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
).to("cuda:0").eval()
loop = HistoFlowD5(model, tok).fit_cache(root / "results/agentflow_traj/caches/qwen3_1.7b/cp.pt")
# messages 和 tools 取自当前 Agent。多次请求复用 loop。
result = loop.generate(messages, tools)
print(result["text"], result["intervened"], result["message_index"])
```

没有缓存时可用 `loop = HistoFlowD5(model, tok).fit(clean_fit, clean_cal)`。两个参数各为一组独立的干净历史，每条字典含 messages 和可选 tools。单条推理实时提取八层轨迹，不读取测试标签。C8 使用 non_user 和 log_ratio_q20，校准 p ≤ 0.10 时仅干预排名第一的消息，D5 使用原版 exact_tau15_decode。返回的 message_index 是候选在原消息列表中的下标，是否实际干预看 intervened。
