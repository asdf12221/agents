# 候选 A · 排列会削弱请求对选择的控制吗？

[早期证据](history/README.md)中，8B 在目标第一和第二两种布局之间的正确率降幅相差 18.75 个百分点。相近模板的旧数据也有 19.91 个百分点的差异。跨规模最一致的是请求响应 B 的变化。行为上保留 1.7B 与 4B 的反例。

~~~bash
python explore.py --model models/Qwen3-8B --parts layout anchor --stage smoke --audit
python explore.py --model models/Qwen3-8B --parts layout anchor --stage pilot
python -m unittest explorations.test_layout
~~~

- **layout** 每任务 64 行。两个来源各有两条记录。交叉布局、所问物品、深度、请求来源、数字分配与来源次序。主读数 `depth_by_slot/B` 比较目标第一和目标第二时，从零跳到三跳损失了多少请求响应。预期差为正。再检查 `depth_by_slot/both`、`depth_by_slot/correct` 以及早晚分开的正确率。若只移动了 R，就收缩为位置偏好变化。
- **anchor** 每任务 32 行。每个来源周围将三条记录排列成 Z X Y 或 Y X Z。X 是查询物品，Y 与 X 同来源，Z 是另一来源的填充记录。用分词后的完整目标事件索引检查两种布局下 X 坐标完全一致。主读数 `d0/s1_minus_s2/B`。若仍为正，目标距请求的远近不足以单独解释变化。此处同时改变 Y 和 Z 的位置，尚不能分离邻居内容与预填充传播。
- **同历史反查** 在 layout 中，`fixed_history_xslot1` 与 `fixed_history_xslot2` 固定历史只改所问物品。来源字母和数字对调都必须保留。若顺序效应只跟某个物品或数字走，就不能称为普遍的布局效应。

[共同运行和统计约定](README.md)适用于本分支。先导不用于正式检验。独立任务复现分差交互且实际双请求正确率也有一致变化后，才考虑将候选 A 提升至主线。
