# SpatialCRDT v4：六组冻结模型对照

冻结 Qwen3-VL-8B-Instruct，4 张 RTX 4090 并行，每进程一张。EgoTeam 来自 8 条 Habitat 四机轨迹的 16 道作者原题，使用查询前及查询时的同步 RGB（每路最多三帧）。同一题的 2、3、4 机输入逐层增加旁观相机，仍来自同一批四机轨迹。此前为控制下载带宽优先选择较小视频；没有评测完整仿真集或实机集。Rendered-GT 有 40 道本地渲染题（2/3 机各 20 题），采用同样的无外参设置，真值只用于离线评分。

下面报告正确题数/总题数（准确率）。EgoTeam 三列是同一批题，不合成 48 道独立题。CRDT Raw 是额外机制诊断。

| 方法 | EgoTeam · 2 机 | EgoTeam · 3 机 | EgoTeam · 4 机 | Rendered-GT |
| --- | --- | --- | --- | --- |
| Single-View | 5/16 (31.2%) | 5/16 (31.2%) | 5/16 (31.2%) | 22/40 (55.0%) |
| RoCo-style NL Debate | 2/16 (12.5%) | 2/16 (12.5%) | 2/16 (12.5%) | 21/40 (52.5%) |
| CommCP-style Gate | 5/16 (31.2%) | 4/16 (25.0%) | 6/16 (37.5%) | 25/40 (62.5%) |
| Naive LWW-Overwrite | 7/16 (43.8%) | 6/16 (37.5%) | 8/16 (50.0%) | 24/40 (60.0%) |
| SpatialCRDT Full | 5/16 (31.2%) | 6/16 (37.5%) | 5/16 (31.2%) | 25/40 (62.5%) |
| Centralized Concat | 5/16 (31.2%) | 3/16 (18.8%) | 1/16 (6.2%) | 18/40 (45.0%) |
| CRDT Raw | 6/16 (37.5%) | 6/16 (37.5%) | 7/16 (43.8%) | 25/40 (62.5%) |

这一轮支持三条结论：

1. **EgoTeam 上 LWW 是必须保留的强对照。** Raw 相对 LWW 在三档分别少 1、持平、少 1 题，Full 分别少 2、持平、少 3 题。4 机实际复核的 8 道题中，相对 Raw 没有新增答对，反而改错了 1 题；这批数据尚不支持“保留并发状态或复核会稳定提升答题”。
2. **Rendered-GT 上，不传图的几个结构化方法超过了同模型全图参照。** Full、Raw 和门控各 25/40，三者没有正确性分歧；全图组 18/40。无外参时 Full 的 40 道题均触发参考系断连弃权状态，只有 1 题发出遮挡复核，因此 7 题差距不能归因于几何审计。
3. **通信预算随规模增长。** Full 在 EgoTeam 上约为 248、314、415 上传 token/题，均多于 NL 的 203、304、403。两轮 NL 的对话重放增长更快；上传量与模型输入成本要分别看。主表尚不能写“低于 300 token 可扩到 4 机”。

主实验于 2026 年 12 月 1 日 20:57–21:09（北京时间）运行，墙钟约 12 分钟（另计先前的门控校准）；18 项 v4 单测和 LWW/门控定向回归通过。新增对照在独立评测脚本中，原 v4 Step 2 压缩包代码未改。

## 同题对照

赢/输为左侧方法相对于右侧方法独自答对/独自答错的题数。p 为双侧精确 McNemar，未作多重比较；EgoTeam 同一个轨迹上有两道题，p 只能作描述性参考。Raw–LWW 比较保留多值与覆盖；Full–Raw 衡量初审状态与按需复核的合计作用。

**EgoTeam · 2 机**

| 左侧 / 右侧 | 赢/输 | 准确率差（百分点） | p |
| --- | --- | --- | --- |
| SpatialCRDT Full / Single-View | 2/2 | +0.00 | 1.000 |
| SpatialCRDT Full / RoCo-style NL Debate | 4/1 | +18.75 | 0.375 |
| SpatialCRDT Full / CommCP-style Gate | 3/3 | +0.00 | 1.000 |
| SpatialCRDT Full / Naive LWW-Overwrite | 1/3 | -12.50 | 0.625 |
| SpatialCRDT Full / Centralized Concat | 2/2 | +0.00 | 1.000 |
| CRDT Raw / Naive LWW-Overwrite | 0/1 | -6.25 | 1.000 |
| SpatialCRDT Full / CRDT Raw | 1/2 | -6.25 | 1.000 |
| CommCP-style Gate / CRDT Raw | 3/4 | -6.25 | 1.000 |

Full 实际发出 Round-1 复核：7/16 题；其中相对 Raw 改对 1、改错 1，共发出 7 个去重的遮挡请求。初审状态：DISCONNECTED_ABSTAIN=15、INSUFFICIENT_EVIDENCE=1。

**EgoTeam · 3 机**

| 左侧 / 右侧 | 赢/输 | 准确率差（百分点） | p |
| --- | --- | --- | --- |
| SpatialCRDT Full / Single-View | 4/3 | +6.25 | 1.000 |
| SpatialCRDT Full / RoCo-style NL Debate | 4/0 | +25.00 | 0.125 |
| SpatialCRDT Full / CommCP-style Gate | 3/1 | +12.50 | 0.625 |
| SpatialCRDT Full / Naive LWW-Overwrite | 2/2 | +0.00 | 1.000 |
| SpatialCRDT Full / Centralized Concat | 3/0 | +18.75 | 0.250 |
| CRDT Raw / Naive LWW-Overwrite | 0/0 | +0.00 | 1.000 |
| SpatialCRDT Full / CRDT Raw | 2/2 | +0.00 | 1.000 |
| CommCP-style Gate / CRDT Raw | 1/3 | -12.50 | 0.625 |

Full 实际发出 Round-1 复核：6/16 题；其中相对 Raw 改对 1、改错 1，共发出 6 个去重的遮挡请求。初审状态：DISCONNECTED_ABSTAIN=15、INSUFFICIENT_EVIDENCE=1。

**EgoTeam · 4 机**

| 左侧 / 右侧 | 赢/输 | 准确率差（百分点） | p |
| --- | --- | --- | --- |
| SpatialCRDT Full / Single-View | 4/4 | +0.00 | 1.000 |
| SpatialCRDT Full / RoCo-style NL Debate | 3/0 | +18.75 | 0.250 |
| SpatialCRDT Full / CommCP-style Gate | 3/4 | -6.25 | 1.000 |
| SpatialCRDT Full / Naive LWW-Overwrite | 1/4 | -18.75 | 0.375 |
| SpatialCRDT Full / Centralized Concat | 4/0 | +25.00 | 0.125 |
| CRDT Raw / Naive LWW-Overwrite | 0/1 | -6.25 | 1.000 |
| SpatialCRDT Full / CRDT Raw | 1/3 | -12.50 | 0.625 |
| CommCP-style Gate / CRDT Raw | 2/3 | -6.25 | 1.000 |

Full 实际发出 Round-1 复核：8/16 题；其中相对 Raw 改对 0、改错 1，共发出 8 个去重的遮挡请求。初审状态：DISCONNECTED_ABSTAIN=15、FAILED_CONFLICT=1。

**Rendered-GT**

| 左侧 / 右侧 | 赢/输 | 准确率差（百分点） | p |
| --- | --- | --- | --- |
| SpatialCRDT Full / Single-View | 3/0 | +7.50 | 0.250 |
| SpatialCRDT Full / RoCo-style NL Debate | 5/1 | +10.00 | 0.219 |
| SpatialCRDT Full / CommCP-style Gate | 0/0 | +0.00 | 1.000 |
| SpatialCRDT Full / Naive LWW-Overwrite | 1/0 | +2.50 | 1.000 |
| SpatialCRDT Full / Centralized Concat | 7/0 | +17.50 | 0.016 |
| CRDT Raw / Naive LWW-Overwrite | 1/0 | +2.50 | 1.000 |
| SpatialCRDT Full / CRDT Raw | 0/0 | +0.00 | 1.000 |
| CommCP-style Gate / CRDT Raw | 0/0 | +0.00 | 1.000 |

Full 实际发出 Round-1 复核：1/40 题；其中相对 Raw 改对 0、改错 0，共发出 1 个去重的遮挡请求。初审状态：DISCONNECTED_ABSTAIN=40。

## 通信及约束核验

上传按冻结模型分词器计算，统计每路代理实际选中的 JSON Patch 或已发布自然语言（含锚点代理的发布和发言标签）。重试时未发送的无效输出不计。上传不含多播副本、上下文重放及复核下发，后两项另列。全图参照只报队友图像文件体积，不换算文本 token。

| 方法 | EgoTeam · 2 机 | EgoTeam · 3 机 | EgoTeam · 4 机 | Rendered-GT |
| --- | --- | --- | --- | --- |
| Single-View | 0.0 / 0.0 / 0（16/16） | 0.0 / 0.0 / 0（16/16） | 0.0 / 0.0 / 0（16/16） | 0.0 / 0.0 / 0（40/40） |
| RoCo-style NL Debate | 202.9 / 203.0 / 239（16/16） | 304.0 / 307.5 / 341（7/16） | 402.7 / 412.0 / 475（0/16） | 225.9 / 234.0 / 291（37/40） |
| CommCP-style Gate | 9.9 / 0.0 / 24（16/16） | 9.9 / 0.0 / 24（16/16） | 9.9 / 0.0 / 24（16/16） | 44.3 / 46.0 / 69（40/40） |
| Naive LWW-Overwrite | 216.1 / 206.5 / 296（15/16） | 281.2 / 277.0 / 374（11/16） | 376.6 / 361.5 / 498（2/16） | 245.9 / 232.5 / 317（32/40） |
| SpatialCRDT Full | 248.4 / 222.5 / 366（12/16） | 313.8 / 317.5 / 418（7/16） | 415.4 / 406.5 / 577（2/16） | 247.5 / 232.5 / 317（31/40） |
| Centralized Concat | 40.1 KiB 图像 | 61.5 KiB 图像 | 95.0 KiB 图像 | 6.0 KiB 图像 |
| CRDT Raw | 216.1 / 206.5 / 296（15/16） | 281.2 / 277.0 / 374（11/16） | 376.6 / 361.5 / 498（2/16） | 245.9 / 232.5 / 317（32/40） |

上传量格式：均值 / 中位数 / P90（≤300 token 的题数 / 总数）。NL 重放包含每次模型调用重复输入的对话；Full 下发按首次复核调用中的用户提示计算。两列都是逻辑成本，各自不等同于网络抓包。

| 场景 | NL 重放 token/题 | Full 下发 token/题 | 初审失败或证据不足 | Round-0 选中 Patch 合法 | Round-1 选中 Patch 合法 |
| --- | --- | --- | --- | --- | --- |
| EgoTeam · 2 机 | 515.8 | 110.4 | 1/16 | 32/32 | 9/9 |
| EgoTeam · 3 机 | 1077.9 | 105.6 | 1/16 | 48/48 | 9/9 |
| EgoTeam · 4 机 | 1827.7 | 139.4 | 1/16 | 64/64 | 10/10 |
| Rendered-GT | 733.2 | 5.3 | 0/40 | 100/100 | 1/1 |

| 场景 | LWW 覆盖（实体/关系） | 反序更换赢家（实体/关系） | 门控发送实体/候选 | 门控空上传/智能体 |
| --- | --- | --- | --- | --- |
| EgoTeam · 2 机 | 14 / 4 | 7 / 0 | 6/47 | 27/32 |
| EgoTeam · 3 机 | 19 / 4 | 10 / 0 | 6/52 | 43/48 |
| EgoTeam · 4 机 | 21 / 5 | 10 / 0 | 6/70 | 59/64 |
| Rendered-GT | 96 / 0 | 67 / 0 | 77/215 | 23/100 |

- 已核对 616 条轨迹的图像归属：仅全图拼接的最终回答读取队友图像。其他组的最终回答只读锚点图；局部感知和复核只读发言者视图。
- 已核对 88 个题目-配置：Raw、LWW 与 Full 收到同一份 Round-0 Patch；门控使用同一候选。严格抽取发现 0 次未作答，全部计错。
- LWW 复用共享地标匹配和状态序列化，对实体/关系键按到达顺序覆盖。关系键区分相机参考系与谓词族，不做冲突审计。主表使用固定代理到达顺序；反序诊断只重放状态，未重新调用末端模型。
- CommCP 门控端只根据题面和对象名打分，只传保留实体及端点都过门槛的关系，不上传自由摘要。它是单阶段 QA 适配，与原论文导航栈不同，不声称对测试分布有保形覆盖保证。
- 96 条独立校准对拟合 A/B 门槛分别为 1 和 1（float32 softmax 饱和）。另 96 条独立对象诊断的四类准确率为 85.4%，门控保留 37 条，其中正类 37 条（标注正类共 48 条）。该门控过于保守时，结果解释仅限本设定。
- NL 是 RoCo 风格的两轮顺序文本讨论。全图拼接是用同一冻结模型跑出的参考点，不是准确率上界。

## Rendered-GT 几何核验

| 模式 | 匹配地标/GT | 方位正确/可评估 | 位姿可评估/队友 GT 位姿 |
| --- | --- | --- | --- |
| CRDT Raw | 79/160 | 31/76 | 0/60 |
| SpatialCRDT Full | 79/160 | 31/76 | 0/60 |

几何核验只覆盖协调器记录的结构化状态；方位仅在地标匹配且可投到锚点参考系时计分。合法 JSON 和模型自报 seen 都不当作事实核验。本轮用少量场景作配对试点，无权据此声称总体幻觉率下降或多机规模泛化。

## 补充切分

每格为正确题数/总题数；仅用于定位失误类型，不单独作显著性解释。

| 场景 | 题型 | Single-View | RoCo-style NL Debate | CommCP-style Gate | Naive LWW-Overwrite | SpatialCRDT Full | Centralized Concat | CRDT Raw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EgoTeam · 2 机 | QA-02 | 3/8 | 2/8 | 4/8 | 3/8 | 3/8 | 3/8 | 3/8 |
| EgoTeam · 2 机 | QA-04 | 2/8 | 0/8 | 1/8 | 4/8 | 2/8 | 2/8 | 3/8 |
| EgoTeam · 3 机 | QA-02 | 3/8 | 1/8 | 3/8 | 2/8 | 2/8 | 2/8 | 2/8 |
| EgoTeam · 3 机 | QA-04 | 2/8 | 1/8 | 1/8 | 4/8 | 4/8 | 1/8 | 4/8 |
| EgoTeam · 4 机 | QA-02 | 3/8 | 1/8 | 5/8 | 4/8 | 3/8 | 1/8 | 4/8 |
| EgoTeam · 4 机 | QA-04 | 2/8 | 1/8 | 1/8 | 4/8 | 2/8 | 0/8 | 3/8 |
| Rendered-GT | rendered_2cam_occlusion_relpos | 13/20 | 13/20 | 14/20 | 14/20 | 14/20 | 12/20 | 14/20 |
| Rendered-GT | rendered_3cam_occlusion_relpos | 9/20 | 8/20 | 11/20 | 10/20 | 11/20 | 6/20 | 11/20 |

## 文件

- [准确率与上传量图](accuracy-vs-upload.svg) · [逐题表](per-question.tsv) · [统计 JSON](summary.json) · [校准记录](commcp-qwen-calibration.json)
- 各分片保存调用轨迹、配置和源码 SHA-256；GPU 日志在 logs/。
- [复现实验](../../requirements/spatial-crdt-v4-fair.md)
