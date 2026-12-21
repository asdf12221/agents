# 运行和复核

[实验与判据](README.md) · [上轮复核](../results/COMPETITION_PILOT.md) · [命令入口](../run_control.py)

使用 Python 3.11 或以上、仓库锁定的 transformers、PyTorch 和本地模型目录。模型按顺序运行，每个模型用单独进程。默认设备 cuda，要求 eager 全注意力和静态全维 RoPE。建议先在本地权重上做 smoke。用 git clone 下载仓库时同时保留 git 版本信息。

~~~bash
git fetch origin
git switch codex/bias-amplification
python -m pip install -r requirements.txt
bash run_control_suite.sh smoke
bash run_control_suite.sh pilot
~~~

默认模型依次为 models/Qwen3-8B、models/Qwen3-4B、models/Hermes-3-Llama-3.1-8B、models/Qwen3-1.7B。可在阶段后追加实际路径。默认主模型识别使用目录末名 Qwen3-8B。只有 validate 阶段且满足门槛才评估预定方向。

~~~bash
AUDIT_ONLY=1 bash run_control_suite.sh pilot
OUT=outputs/controlprobe DEVICE=cuda:0 bash run_control_suite.sh pilot models/Qwen3-8B models/Qwen3-4B
python run_control.py --study gain --stage pilot --model models/Qwen3-8B
python run_control.py --report outputs/controlprobe/Qwen3-8B/pilot-gain
python run_control.py --compare outputs/controlprobe/Qwen3-8B/pilot-gain outputs/controlprobe/Qwen3-4B/pilot-gain
python join_control.py --stage pilot --models models/Qwen3-8B models/Qwen3-4B
~~~

AUDIT_ONLY 只核对输入构造、语义签名与跨模型配对。smoke 自动先 audit 后跑真实推理。三阶段分别为 1、64、192 个独立任务，种子 2041101、2041102、2041103，独立供体种子另加 30000。正式验证需要单独运行 `bash run_control_suite.sh validate`。若先导后更改指标或调参，先另行记录再使用留出任务。

## 计算规模

|每模型 pilot|请求对|编辑规模|
|---|---:|---|
|gain|512|最多 24,576 次单请求编辑并生成后缀|
|layout|3072|Wide 和 Back 共 1,024 对各 18 臂，36,864 次固定前缀单请求编辑|
|separate|1024|最多 57,344 次单请求编辑并生成后缀|

还需基线、前缀、供体和身份复现前向。先导可先单跑 gain。每完成一个基础任务即原子写入，使用相同命令恢复。manifest 冻结代码、版本、模型权重散列、分词器、命令参数和窗口。修改条件后改用新的 OUT。可在不同设备分别运行单模型，然后用 --compare 和 join_control.py 复核，跨模型比较要求 settings 中的 device 字符串相同。分布到不同 GPU 时可用 CUDA_VISIBLE_DEVICES 指定物理卡并保持 DEVICE=cuda。

## 输出

- `outputs/controlprobe/<模型>/<阶段>-<研究>/` 中保留 manifest.json、逐任务 .json.gz、pairs.csv 和 summary.json。每次编辑的原始记录含终点、剂量或缓存条件。pairs.csv 中的 S_plus_B 等为相对自然基线的变化，F_* 为固定读出的绝对水平。wide/ 是主分析，wide_code/ 和 wide_flag/ 分层。每项均有 pairs 和 families。
- `<阶段>-joined/` 有逐任务匹配和探索区间。布局变化造成的错误组按 Wide 正确、Back 失败定义。跨模型只对全量同键作差，不把不同模型各自的失败组直接相减。
- `comparison/<阶段>-<研究>/<左模型>_minus_<右模型>/comparison.json`。四模型应有 18 份研究比较和 6 份联合比较。核对变体是否一致及 common、both_edited、common_F_base_candidate。布局没有自然编辑，both_edited 在此项不适用。
- 建议上传各模型 compact 文件以及 comparison，保留本地全部原始压缩记录。下面命令仅打包指定结果目录下的 pilot 报告，执行前核对 OUT。文件仍需由实验者决定上传位置。

~~~bash
python -m unittest discover -s tests
python -m unittest controlprobe.test_stats competition.test_stats
python -m controlprobe.test_models models/Qwen3-8B
python pack_control.py --out outputs/controlprobe --stage pilot --dest control-pilot.zip
~~~

小模型测试使用真实分词器和随机初始化的两种架构，通过脚本固定工具调用以覆盖所有编辑。不能将其成功率用于研究。
