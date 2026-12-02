# COSMIC：先提需求，再用白板回复

1. **Answerer → Board**：只看自己的图，保留作者协议中的题干、选项和地图题的候选地图访问权限。发送最多三条事实以及恰好一个需要核实的 `ask`。不发送选项列表、原题或答案猜测。
2. **Board → Helper**：Helper 只看自己的图，收到作者给 Helper 的通用任务说明、目标和 Answerer 已写入的白板观测、需求。不直接注入原题、选项、候选地图或 Answerer 视图。
3. **Helper → Board**：最多三条相关观测；`same_as` 用 A/H 观测 ID 声明跨视角同一实例；`reply` 回复唯一的开放请求。无可靠对应可以输出空列表。对应须引用已存在的异侧观测，一对多匹配会被拒绝。
4. **Answerer 答题**：同一个原版末端 JSON 提示、读图权限和评分器。按照声明的对应把观测呈现为一个实体组，同时保留各视角的具体证据；未关联实例分开显示。格式通过不等于同一实例经过人工或几何核验。

`board_crdt_request` 与 `board_lww_request` 共用两条生成消息、读出和通信预算。CRDT 按观测 ID 保留状态；LWW 对冲突类别用后到代理的整批观测覆盖先到代理的该类别观测，同一条消息内的多个实例不会互相覆盖。两组同样使用存活端点之间的 `same_as` 和 ask/reply。先生成 Answerer、再生成 Helper，之后只反转**状态更新的交付顺序**，并用同一个末端模型比较反序答案。

例如，A1 是桌旁的白椅，A2 是桌上的蓝灯；Helper 回传 H1（同一把白椅）和 H2（门边的红灯），并声明 `same_as: [["A1","H1"]]`。CRDT 显示一把白椅、两盏灯，同时保留两份对白椅的视角证据。按类别覆盖的 LWW 会丢掉 A 侧的灯观测。若模型把两盏灯误连，协议本身无法从单帧证明其错误；该例只验证状态语义。

作者的单次往返组保留原始提示和独立对话历史，限制为恰好一个 Answerer→Helper 往返。此前的 `nl_author_matched` 最多两个往返，单独列出。所有组使用相同型号、图像面积上限和每条生成上限；总上传量是结果指标，不是预先锁死的等 token 预算。

无法解析、缺失、泄露选项或引用无效 ID 的 `ask` 会换成基于题干的任务请求：只提取要核实的类别、参照物或布局目标，不使用选项、答案、候选图，也不填造缺失的视觉观测。报告分别统计模型请求通过率、包含回退的送达率、回复率和合法对应率。

### 复跑

使用固定的五类各 40 题，共 200 题。启动前按 [准备说明](../requirements/cosmic-crdt-v1.md) 确认数据及模型位置。

```bash
export COSMIC_WORK="$(mktemp -d /tmp/codex-icml2027-cosmic-request-XXXXXXXX)"
touch "$COSMIC_WORK/.active"
COSMIC_OUT=results/cosmic-crdt-request-200-rerun COSMIC_GPUS="0 1 2 3" \
  bash scripts/launch_cosmic_crdt_v1.sh \
  --match-manifest results/cosmic-crdt-v1-200-20261202/manifest-200.jsonl \
  --modes board_crdt_request board_lww_request nl_author_one_exchange
/home/jingyue/icml2027/.venv-vsibench/bin/python -B scripts/summarize_cosmic_request_board.py \
  results/cosmic-crdt-request-200-rerun
unlink "$COSMIC_WORK/.active"
```
