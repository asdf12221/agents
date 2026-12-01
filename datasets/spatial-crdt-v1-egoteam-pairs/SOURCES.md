# EgoTeam Habitat：同题两视角 / 四视角子集

[作者项目](https://github.com/KPeng9510/seeing-together) · [EgoTeam 数据仓库](https://huggingface.co/datasets/KPeng9510/EgoTeam/tree/a84be20)

- 固定数据 revision：`a84be20`。QA 归档 `qa_json.zip` SHA-256 为 `b9dfe890e32ee05e5633b14640309da3673c5bb830f518dbbf980e9305e82657`；从 `qa_docs/qa_habitat_four.json` 选择题。按 HTTP Range 读取 `sim_videos.zip` 中 `videos/four_habitat.zip` 的指定 RGB 成员，由 ZIP 校验成员完整性。
- 选择题目同时涉及 Robot 1、Robot 2，且有整数时间步、四选一标答、四路 RGB 文件。优先取四路 RGB ZIP 成员总大小最小的轨迹，每场景至多选一条轨迹，从同一条轨迹分别取一题 QA-02 和 QA-04（稳定 ID 排序）；共 8 个模拟场景、16 题。小文件优先的选样用于控制带宽，会影响代表性。
- 两份清单保持同一个题 ID、场景、轨迹、时刻、题干、选项和标答；两视角使用四视角输入的前两路。两臂在题干加相同的 Robot 1 / Robot 2 与内部 ID 对应提示。不向模型提供作者的真值位姿、文字场景、深度或语义。帧索引使用 `t // 2`：作者记录脚本（commit `bf7615bfe1c47be109ed4045b51964707da3bf0c`）设 `SAVE_EVERY=2`，从第 0 步起每两步存一帧；对本子集 32 个视频实测均为 5 FPS、从 0 开始、500 帧。四路使用同一帧索引，检查帧存在；奇数步用前一记录帧。最长边不超过 480 像素。
- 该实验测试固定四机轨迹上增添两路观测的效果。它没有重新部署两台机器人，也没有评测 2,326 道实机标注。

| 输入 | SHA-256 |
|---|---|
| [两视角](views-2.jsonl) | `2178396dd7c958a2dc4cb92b6e266f90ee2bfe624d09b6ed5ffc600d55ecad7a` |
| [四视角](views-4.jsonl) | `7f9e9ee9f83432f5e5f2cf928275d15eb9f185fdc17c7c3cd6e3eed2903c8173` |

复现入口：`scripts/prepare_spatial_crdt_v1_egoteam_pairs.py`。JPEG 路径相对于清单，ZIP 成员路径仅作溯源。
