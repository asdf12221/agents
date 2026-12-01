# 目录记录

2026-12-01：v4 Step 2 原包放在 `evaluation/spatial_crdt_v4_step2/`，运行和分析脚本放在 `scripts/`，原始轨迹及报告放在 `results/spatial-crdt-v4-step2-20261201/`。沿用 Step 1 的冻结清单，单独记录协议过滤前后操作。

2026-12-01：将 v4 Step 1 原包副本放在 `evaluation/spatial_crdt_v4_step1/`，运行、复现及分析脚本统一放在 `scripts/`，本轮结果位于 `results/spatial-crdt-v4-step1-20261201/`。沿用 v1 的 VSI、MaRiO 切分与 v2 的渲染清单，所有切分均附题 ID 与有序 RGB 哈希。

2026-12-01：将 v2 的可复现修订放在 `evaluation/spatial_crdt_v2_fixed/`，原 ZIP 不动。渲染真值集在 `datasets/spatial-crdt-v2-rendered40/`，运行脚本和汇总入口放在 `scripts/`，所有 v2 评测记录统一保存到 `results/spatial-crdt-v2-20261201/`。VSI 和 MaRiO 继续从冻结的 v1 清单读入。

2026-12-01：将用户提供的 v1 ZIP 解包到任务临时目录，原件不变。将评测实现和单元测试复制到本工作区的 `evaluation/spatial_crdt/`，评测、数据准备和统计入口放在 `scripts/`。可复现的 RGB 小样本和来源记录放在 `datasets/spatial-crdt-pilot/`。首次原版和修订后结果均属同一轮审计，保存在 `results/spatial-crdt-v1-audit-20261201/`，用子目录区分实现及计分版本；每个审计版子目录记录源码与输入清单 SHA-256。共享权重和全量数据留在已有位置，无需复制。
