# EgoTeam / CoopSR：本地数据覆盖与视频试点

作者发布：[seeing-together](https://github.com/KPeng9510/seeing-together) · [EgoTeam 数据仓库（固定版本）](https://huggingface.co/datasets/KPeng9510/EgoTeam/tree/a84be205c570d23df8bf4cf57e123d6b242d9991)。

- `qa_json.zip` 是完整的作者题目归档，已通过固定 SHA-256 与 ZIP CRC 校验。含六个仿真分区（Habitat 和 iGibson，各有 2、3、4 机）共 120,229 题，及 13 个实机场景共 2,326 题。各分区见 [覆盖清单](coverage.json)。
- `videos/` 保存 8 个 Habitat 四机场景的 32 路原始 MP4。成员是之前用 HTTP Range 从作者 `sim_videos.zip` 抽出的公开 RGB；全包 153,261,495,592 字节，未完整拉取。其余小规模试跑的单帧图片在 `../spatial-crdt-pilot/egoteam`。
- 实机视频不在 QA 包内，作者通过[百度网盘](https://pan.baidu.com/s/1FwRh9foJu78qII4E5X7Fvg?pwd=r689)单独分发。本地暂没有整套实机视频。
- 试点题沿用 [v1 配对子集](../spatial-crdt-v1-egoteam-pairs/SOURCES.md)，即每个场景一条四机轨迹、两道作者原题，共 16 题。两台被题目点名的机器人始终保留，3 机和 4 机输入各加一路旁观相机。
- 每路视频 5 FPS，同题各机都抽 `t//2`、以及其前 4 和 8 帧；序列不足时去掉重复首帧。输入只含 RGB。原始视频及抽帧 SHA-256 在 [来源清单](sources.json)。
