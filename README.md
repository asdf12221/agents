# Vector steering × 多步智能体

这是 2026 年 12 月 6 日的探索交接。研究重点是检查冻结模型能否借助向量干预，更可靠地完成依赖工具回执的多步任务。当前首要问题是如何抑制无关回执干扰，同时保留下一步确实需要的证据。

| 从哪里开始 | 内容 |
| --- | --- |
| [研究总结（Word）](docs/research-summary.zh.docx) · [完整研究记录](docs/research-context.zh.txt) | 候选方向、论文来源、实验结论和筛查依据 |
| [续跑指南](docs/RESUME.md) | CPU 检查、新平台环境、GPU 命令、恢复探索验收条件 |
| [Stage 1](experiments/stage1) · [原始输出](results/alfworld-stage1-qwen3-8b) | ALFWorld 痛点定位、冻结划分、配置、执行脚本和已归档轨迹 |
| [动作边界](results/pact-transfer-action-boundary-20261206) · [ALFWorld 干预](results/alfworld-paired-kernel-steering-20261206) | PACT 迁移诊断、配对局部向量、停滞干预、曲率投影及随机对照 |
| [CICM / SQLite](results/cicm-observation-boundary-20261206) · [Selection 重放](experiments/selection-replay) | 工具证据、跨档案干扰、独立双写、旁路输出对照与离线候选选择 |

在 96 个独立双写世界中，Qwen3-8B 原生两次均正确 **24/96**，仅 CE 向量 **28/96**，加保持项 **27/96**，隐藏无关回执 **44/96**，等 RMS 输出对照 **47/96**。当前向量方法尚未超过强对照。七项菜单和 SQLite 终态限定了结论的适用范围。
