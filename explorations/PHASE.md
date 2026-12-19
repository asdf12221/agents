# 候选 B · 同一种位置干预为什么会向相反方向移动？

[旧 24 组任务](history/README.md)中，4B 和 8B 的直接请求均出现完整的组间符号分离。1.7B 的两组同方向，保留为边界条件。新任务会在同一历史家族里交叉布局与干预。所有位置按干预前的早晚次序标记，改问来源时保持一致。

~~~bash
python explore.py --model models/Qwen3-8B --parts phase matrix --stage smoke --audit
python explore.py --model models/Qwen3-8B --parts phase matrix --stage pilot
python -m unittest explorations.test_phase
~~~

## phase · 交换是否可逆地改变来源偏好

每任务 64 个输入，各测基线与四种处理。对目标事件或无关事件的 K 做相位中点对齐、全交换。V、文本和因果顺序保持不变。记录固定前缀分差、KL 和完整贪心生成。每行检查零位移和恢复后的分差。要求全维、无缩放的 RoPE 及全注意力。

- `net_swap` 为交换两目标的早减晚分差变化减去交换无关事件的同一变化。正值表示向早移动。主读数 `d0/s1_minus_s2/net_swap` 预期为负。还要分别检验 `d0/s1/net_swap` 为负、`d0/s2/net_swap` 为正。仅看到幅度差不能宣称方向反转。
- 同时看 `target_swap/shift`、`other_swap/shift` 和 KL，排除对照本身带来的表观反转。看 `fixed_history_xslot1` 和 `fixed_history_xslot2` 的方向是否跟随所问物品。相位交换改变的是历史缓存中的目标事件，后续计算仍可受影响。
- `target_swap/changed` 为相对原始输入的救回加误伤，`target_swap/net` 为救回减误伤。`net_swap/both` 是目标处理相对无关处理的双请求正确率差。若多数回答改变而双请求正确率没有增加，就只支持位置敏感性。

## matrix · 共享位置加分能否解释行为前的候选分差

每任务 64 个输入，仅测固定前缀分差。对每个处理对象做十种相位配置。位置 0 与 1 为原本早、晚的 K，记 M(a,b) 为两者分别放在相对坐标 a、b 时的早减晚分差。`raw_` 为目标事件原始效应，`net_` 再减无关处理。

- 若 M(a,b)=C+g(a)−g(b)，则中点偏离 D=M(½,½)−[M(0,1)+M(1,0)]/2 为零。直接请求全任务的 `d0/mean/raw_D` 为优先读数。同期看 `diagonal` 对比 M(0,0)−M(1,1)。
- 若只要求两段位置函数分别相加，`I` 为 M(0,0)+M(1,1)−M(0,1)−M(1,0)，也应为零。`disjoint_I` 用 a∈{0,1} 与 b∈{⅓,⅔} 再做一次交互，两个事件从不占据同一相位位置。`mirror` 则计算两组四分点镜像位置分差之和减原始与互换之和，检验共享位置加分。
- 若只有同位处理异常，先考虑相位碰撞。非零交互可源自 softmax、后续层或内容对位置的调节，不能直接定位到某个头。每个任务需验证无重叠对照的坐标，未通过时停止。

[共同运行与统计约定](README.md)适用于此分支。若同任务反转和严格对照都能复现，再独立更换模板、间隔与模型家族。
