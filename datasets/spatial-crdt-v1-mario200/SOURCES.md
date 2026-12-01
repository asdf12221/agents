# v1 主实验 MaRiO-200

[作者项目](https://omarftt.github.io/MaRiO-page/) · [官方数据](https://huggingface.co/datasets/mariobench2026/MaRiO)

固定种子 `20261201`，按题型和智能体数分层，每一组排序后的原视角路径仅保留一道题，且与之前 32 题 pilot、96 题跨骨干扩测无题 ID 或视角组重合。200 题中 158 道双视角、42 道三视角；导航 53、距离 44、自我中心运动 43、相对智能体 36、遮挡可见性 24。选项保持发布顺序；唯一匹配的标答转成选项字母，供 v1 数据加载器读取。仅用 RGB，最长边 672。它是从官方 test 冻结的诊断子集。

| 官方分片 | 题数 | SHA-256 |
|---|---:|---|
| `test-00000-of-00022.parquet` | 39 | `6668bcbb07281db1266b0a59532ec1a7ed0ff9ff3c1861df102f5691b7906c1c` |
| `test-00001-of-00022.parquet` | 65 | `3ee62cceb54a88aa3d1060f4c1f53062000061b55371719c2f0b80be7dc3c567` |
| `test-00002-of-00022.parquet` | 96 | `57ee11b8201d336aab2e34c7cd785691361aad6f03c502066b25c6e122402b08` |

冻结清单 SHA-256：`dc216c1cfa40fc7f6b9757c6bbedd7ba57809de7a72c359201dbad62c1b5ece7`。
