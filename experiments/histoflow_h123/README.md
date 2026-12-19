# 四项研究的代码地图

[当前进度](../../STATUS.md) · [研究主线](SOURCE_CONTROL.md) · [运行和判读](SOURCE_CONTROL_RUN.md) · [数据出处](../../results/README.md)

根目录的 [run.py](../../run.py) 与 [pollution_suite.py](pollution_suite.py) 调用同一个启动函数。目录名沿用原实验路径，方便已有脚本和断点续跑。修改时按任务选择文件即可。

| 需要做什么 | 入口 | 先检查什么 |
|---|---|---|
| 改研究分组、阶段或结果包 | [pollution_suite.py](pollution_suite.py) | `STUDIES`、`PRESETS`、`summarize` |
| 改任务、交换位置或重接路由 | [pollution_design.py](pollution_design.py) | `arms`、`family`、`batch` 的长度、词元和标签检查 |
| 改生成、回放和缓存 | [pollution_run.py](pollution_run.py) | `Context`、`trace`、`run_family` 和运行清单 |
| 改来源读出 | [pollution_probe.py](pollution_probe.py) | `folds` 按任务分组，`decode` 配对重接 |
| 改移植、位置相位或写入 | [pollution_intervene.py](pollution_intervene.py) | `patch`、`phase_swap`、`attend` 的自移植与恢复对照 |
| 改主对比、汇总和区间 | [pollution_report.py](pollution_report.py) | `PRIMARY`、`behavior`、`intervention`、`trajectory`、`estimates` |
| 改跨模板或外部测试 | [pollution_transfer.py](pollution_transfer.py) · [pollution_external.py](pollution_external.py) | 完整调用、首个代码、配对覆盖和跳过原因 |
| 复算历史 | [pollution_history.py](pollution_history.py) | 仅标准库，读取旧 CSV 和汇总 |
| 验证改动 | [test_pollution.py](test_pollution.py) · [仓库检查](../../tests/test_mainline.py) | 改动涉及的对照、缓存恢复、统计量与文档入口 |

## 共享依赖

以下模块由四项研究直接或间接导入。保留文件名与实现，便于核对模型运行清单里的源码哈希。

- 数据、任务和序列化使用 `datasets_h123.py`、`design.py`、`binding_data.py`、`source_mechanism.py`。
- 分词、前向、写入测量与输出解析使用 `binding_screen.py`、`cf_trace.py`、`measure.py`、`probe.py`。
- 注意力和缓存干预使用 `discovery_write.py`、`discovery_carry.py`、`source_report.py`。

## 验证顺序

从仓库根目录运行。第一行仅需 Python 标准库。第二行需要项目依赖。第三行使用本地分词器，在 CPU 上构造随机微型模型，无需预训练权重。

~~~bash
python -m unittest discover -s tests
python experiments/histoflow_h123/test_pollution.py
python experiments/histoflow_h123/test_pollution.py models/Qwen3-1.7B --tiny
~~~
