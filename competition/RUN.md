# 运行自然机制实验

[问题、估计量和反证](README.md) · [上一轮发现](../results/WRITEPATHS_PILOT.md)

使用本地完整权重，默认单卡 CUDA、bfloat16、eager attention。每个模型在独立进程顺序运行。需要相互不同的模型目录名。仓库依赖为 PyTorch 2.7.1 和 Transformers 4.53.3，上轮使用 2.6.0+cu124 和 4.56.2。新一轮所有模型统一环境，先做小检查。脚本不会下载权重、执行生成的工具调用或自动启动正式验证。

~~~bash
git fetch origin
git switch codex/natural-competition
python -m pip install -r requirements.txt
bash run_competition_suite.sh smoke
bash run_competition_suite.sh pilot
~~~

默认路径依次为 models/Qwen3-8B、models/Qwen3-4B、models/Hermes-3-Llama-3.1-8B、models/Qwen3-1.7B。可传目录覆盖。OUT、PYTHON、DEVICE 分别指定输出根、解释器和设备。smoke 含不加载权重的 --audit 及真实前向。pilot 两项研究 × 四模型，每项自动生成六份配对比较。

~~~bash
bash run_competition_suite.sh pilot /data/Qwen3-8B /data/Qwen3-4B /data/Hermes-3-Llama-3.1-8B /data/Qwen3-1.7B
python run_competition.py --study natural --models models/Qwen3-8B models/Qwen3-4B --stage smoke --audit
python run_competition.py --study source --model models/Qwen3-8B --stage pilot
python run_competition.py --report outputs/competition/Qwen3-8B/pilot-natural
python run_competition.py --compare outputs/competition/Qwen3-8B/pilot-natural outputs/competition/Qwen3-4B/pilot-natural
~~~

| 阶段 | 基础任务数 | 种子 |
|---|---:|---:|
| smoke | 1 | 1815101 |
| pilot | 64 | 1815102 |
| validate | 192 | 1815103 |

natural 每任务 16 对零跳加 4 对三跳，零跳中预置 8 对做 20 个双向实验。先导最多 20,480 次单请求编辑后完整调用。source 每任务 24 对，8 对 wide 做 6 个相位干预，先导最多 6,144 次单请求编辑后完整调用。还需基线和身份回放。两入口复用部分任务，不能叠加独立样本数。先检查 smoke 的实际可编辑覆盖，再估算运行时间。

## 输出检查

每个基础任务写一个原子压缩文件。相同命令断点续跑，清单不一致需换新 OUT。只在一台机器上写同一模型的同一目录。跨机器保持相同代码与依赖。记录完整命令、GPU 和任何偏离。不要丢弃无法解析的病例。

- manifest.json 保存代码、模型、词表、模板、版本、种子与窗口。保存所有 .json.gz 以便重算。上传紧凑表时保留 manifest、summary、pairs、layers、blocks 和 comparison。原始压缩文件单独归档。未保存全部隐藏张量，另做向量干预需要权重。
- summary.json 先读 coverage、diagnostics，再读 metrics 的 pairs、families、ci95 和 screen 的校正区间。pilot 一律不作正式通过判定。比例换算为百分点要乘 100。x、y、B、R、C 为 logit。pairs.csv 每行一对。行为 net 是相对基线的完整双对变化，未执行编辑者按原输出保留。内部读数和差分缺测留空。
- natural 的 layers.json 是全层直接投影统计。base 中检查 far_a_R、far_m_R、far_m_B、both_helped_by_m、opposed、predicted_order、read_error_0/1 和 lens 对照。再看 mid_early、mid_late、off_success、off_failure 和 hop3。mid_* 标签指两次请求都选择哪一侧。核对每组任务数。
- assigned 下的 a、m、s 分别为注意力顺序、MLP 顺序和 MLP 请求成分。看 a_adjusted_R、s_adjusted_net、feedback_R、interaction_net。original_failure/a_excess_rescue 与 original_success/a_excess_harm 是相对随机对照的额外救回和损害。另核对 early_foil/a_excess_fix_early、original_success/a_excess_induce_early 及相应 s 指标。正负两侧过弱时不宣称双向。
- source 的 blocks.csv 每行一个完整交叉设计单元，记录 complete 和物理分解。base 下的 specific_R、specific_align_R、near_swap_R、all_swap_R 与双对及误伤一起读。先查列名对应干预方向，再解释相位作用。
- comparison/阶段-研究/左模型_minus_右模型/comparison.json 是左减右。common、both_treated 和 blocks/common 给出共同覆盖，off 等条件组按两模型共同满足计算。同键的完整双对净效应保留未执行项。

## 代码自检

~~~bash
python -m unittest discover -s tests
python -m unittest competition.test_stats
python -m competition.test_models models/Qwen3-8B
python experiments/histoflow_h123/test_pollution.py models/Qwen3-8B --tiny
~~~

小模型测试用指定分词器、随机 Qwen3 和 Llama 块、受控输出格式验证所有编辑路径和缓存恢复。没有测量真实权重的机制。
