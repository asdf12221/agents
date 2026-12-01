# VSI-Bench 真实图像 v1 Pilot

- [VSI-Bench 官方数据](https://huggingface.co/datasets/nyu-visionx/VSI-Bench)，本地发布目录 `/path/to/VSI-Bench`。源 `test.jsonl` SHA-256：`aa3ff8cc2010e555f4f865ff96483812ec0b275005b68562f53bb114ad4db9db`。
- 40 道多选题、40 个不同视频。固定种子 `20261201`，按来源与题型分层；ScanNet 14、ScanNet++ 15、ARKitScenes 11。与旧 pilot 的题 ID 和视频均不重合。
- 每道题从同一视频等间隔取 6 个时间区间中点的 RGB 帧（长边至多 480），按时间切分成连续且不重叠的 `3+3` 帧，分别给两个虚拟智能体。清单记录实际采样时间；这是多时间段信息互补测试。
- 冻结清单 SHA-256：`bb1110f617d48bf5429f65cb5f2c2db65e0f8adcba4a39b8726524bdd759c852`。

```bash
python3 scripts/prepare_spatial_crdt_pilot.py vsi /path/to/VSI-Bench \
  /path/to/new/vsi --samples 40 --seed 20261201 --frames 6 \
  --exclude datasets/spatial-crdt-pilot/vsi/samples.jsonl
```
