# EgoTeam Habitat 四机扩样

来源：EgoTeam 数据仓库，固定版本 `a84be205c570d23df8bf4cf57e123d6b242d9991`。使用作者的 Habitat 四机题库和仿真 RGB，不使用真值位姿、深度或实机视频。

排除原试点的全部 8 个场景。入选场景各选一条具备四路 RGB 的探索轨迹；每条轨迹选一题 QA-02、一题 QA-04，要求是四选一且仅点名 Robot 1/2。候选轨迹先按四路 MP4 的压缩大小、场景与探索 ID 排序；同类题选最小 ID。得到 16 个新场景、16 条新轨迹、32 道题和 64 个 MP4。选择规则未使用模型输出或答案值。尺寸优先抽样是可复现的便利样本，不能代表完整 Habitat 或实机测试集。

沿用原试点按 `t//2`、此前 4 和 8 帧抽取 5 FPS RGB，缩放长边至最多 384，保证各机同一时刻。正式评测使用 `agents-4.jsonl`，另外的 2/3 机 manifest 便于后续泛化测试。见 [数据准备和评测命令](../../requirements/spatial-crdt-v4-protocol-audit.md)。本地 `sources.json` 记录视频、关键帧和上游 manifest 的 SHA-256。
