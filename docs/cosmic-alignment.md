# COSMIC：官方自然语言基线与公平对照

使用[已固定的 200 题](../results/cosmic-crdt-v1-200-20261202/manifest-200.jsonl)，五类各 40 题。旧报告和日志保留作审计，不用旧自然语言组估计 CRDT 的优势。

| 原实验的差异 | 本轮处理 |
| --- | --- |
| 原自然语言组每轮给双方题干和选项；中间消息退化成报选项 | 直接调用作者的 [TwoAgentConv](../third_party/cosmic/src/conversation.py) 和 [ConvAgent](../third_party/cosmic/src/agent.py)，沿用双方独立历史、首轮角色提示、任务说明、提前结束。答题者首轮仍看官方原题和选项；协作者通过对话得知题目。 |
| 原 Board 协作者直接得到完整题目和选项 | 对齐版首次观察只给自己的房间图、作者任务说明和协作者目标。需要复核时，它读共享 Board 和复核请求；答题者可看原题、选项、私有房间图，地图题还可看候选地图。 |
| LWW 与 CRDT 可因不同状态收到不同复核提示，生成不同的后续 Patch | 保留完整系统对照，同时汇报 Round-0-only 对照。后者关闭复核，逐题验收两组首轮原文完全相同，正序和反序都重放固定更新；相同渲染的反序状态复用最终答案。 |
| 双图组直接看到队友图像 | 仅作为视觉信息更充分的参照。双图接收原图，不和文本上传量直接比；它也不保证比其他组得分高。 |
| 通信成本口径不同 | 所有文字组统一用原始通信内容 UTF-8 字节数，并用同一 Qwen tokenizer 重算内容 token。均不计系统提示、模板、下行广播、重传和图像。另记录实际消息数和复核触发。 |

对齐组使用同一 Qwen3-VL-8B-Instruct 权重、HF BF16、贪婪解码、同一批处理路径和图像面积设置。每条通信上限 256 个新 token；最终读出都是同一个 160-token JSON 提示和同一个评分器。最终提示的历史措辞是 shared board，而自然语言组的上下文带 Dialogue 标记；此处与旧读出保持一致。两轮是公平对照里的最大深度，并不保证总通信量相等：作者对话至多 4 条，CRDT/LWW 至多 3 条，首轮合并对照恰好 2 条。作者自然语言是顺序问答；Board 首轮并发观察，之后按需复核。因此端到端差异代表整套协作方法，而不是单独替换消息编码或合并语义的因果效应。若要得出等总预算下的准确率结论，还需做按总 token 硬限额的配对曲线。

本项目的 LWW 指按消息到达顺序覆盖同名键的朴素基线，不是带确定性时间戳和并列打破规则的 LWW register。顺序实验的结论适用于这里实现的覆盖规则。

原始组与对齐组的准确率变化不能单独归给某一条提示：作者两轮对话也改变了角色分工、任务说明和早停逻辑；Board 协作者改用官方任务文字，且没有先收到答题者请求。若要隔离“结构化 vs 自然语言”，还需要额外的同步时序对照，让两边协作者都先收到同样的任务请求。

作者设置另列为参考：[发布的 Qwen 8B 脚本](../third_party/cosmic/scripts/eval/qwen_8B_eval_cognitive_mapping.sh)使用最多 10 轮、允许提前结束，继承作者 CLI 的温度 1.0 和每次生成上限 8192。该组使用作者的原生最终提示、对话历史及 ANSWER 标签解析。由于本地采用 BF16 HF 并保留同一图像面积设置，且只跑固定 200 题，这属于作者协议复跑，不是对原论文 vLLM 后端和完整题表的逐项复现；不要与等预算主表混读。

从项目根目录执行。启动器默认四张 4090；两条启动命令顺序运行：

~~~bash
export COSMIC_WORK="$(mktemp -d /tmp/codex-icml2027-cosmic-align-XXXXXXXX)"
touch "$COSMIC_WORK/.active"
original=results/cosmic-crdt-v1-200-20261202
matched=results/cosmic-crdt-aligned-200-rerun
native=results/cosmic-author-200-rerun
COSMIC_OUT="$matched" bash scripts/launch_cosmic_crdt_v1.sh \
  --match-manifest "$original/manifest-200.jsonl" \
  --modes single_view both_views nl_author_matched board_lww_r0 board_crdt_r0 board_lww_aligned board_crdt_aligned
COSMIC_OUT="$native" bash scripts/launch_cosmic_crdt_v1.sh \
  --match-manifest "$original/manifest-200.jsonl" --modes nl_author_official
/home/jingyue/icml2027/.venv-vsibench/bin/python -B scripts/summarize_cosmic_alignment.py \
  "$matched" "$original" --native "$native"
unlink "$COSMIC_WORK/.active"
~~~
