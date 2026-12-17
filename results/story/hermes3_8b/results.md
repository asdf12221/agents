# hermes3_8b · 实验证据记录

表中概率转为 %，差值为百分点。缺失的运行不作推断。

## M5 定位

来源 results/icml_v2_cache/hermes3_8b/module_a_36d_summary.json

| 方法 | Hit@1 | Traj AUC |
| --- | --- | --- |
| A0_Random | 21.39 | 54.58 |
| A1_Recency | 0.00 | 50.00 |
| A2_Mahalanobis | 38.83 | 65.07 |
| A3_kNN | 60.28 | 70.58 |
| A4_IsolationForest | 31.22 | 58.89 |
| A5_GMM | 57.89 | 70.77 |
| A6_Autoencoder | 69.22 | 78.35 |
| A7_RealNVP | 62.89 | 75.62 |
| A8_GRU_NextEvent | 56.00 | 73.68 |
| A3_kNN_JointContext | 56.61 | 66.74 |
| A6_Autoencoder_JointContext | 58.78 | 66.71 |
| A7_RealNVP_JointContext | 45.22 | 66.48 |
| A8_GRU_NextEvent_JointContext | 16.56 | 55.36 |
| A9_PointFlow | 77.56 | 86.96 |
| A10_SeqFlow | 74.22 | 88.89 |
| A11_DualFlow | 81.50 | 90.46 |

## M7 门控

来源 results/icml_v2_cache/hermes3_8b/module_a_36d_summary.json

| 种子 | 预算 | 校准组 | 干净触发 | 污染触发 |
| --- | --- | --- | --- | --- |
| 42 | alpha_01 | 25 | — | — |
| 42 | alpha_05 | 25 | 1.52 | 37.50 |
| 42 | alpha_10 | 25 | 8.54 | 85.06 |
| 43 | alpha_01 | 25 | — | — |
| 43 | alpha_05 | 25 | 0.30 | 22.87 |
| 43 | alpha_10 | 25 | 4.57 | 77.44 |
| 44 | alpha_01 | 25 | — | — |
| 44 | alpha_05 | 25 | 1.52 | 40.24 |
| 44 | alpha_10 | 25 | 4.27 | 58.54 |

## M2 匹配 99/1552

来源 results/story/hermes3_8b/evidence/evidence.json

| 特征块 | RMS 差（原单位） | 胜率 |
| --- | --- | --- |
| structural | 0.1975 | 85.86 |
| dynamic | 0.0142 | 52.53 |
| semantic | -0.0417 | 26.26 |
| acceleration | 0.0413 | 52.53 |
| internal | -0.0013 | 42.42 |

## M3/M5 条件干预 evidence

来源 results/story/hermes3_8b/evidence/evidence.json

| 种子 | 方案 | Hit@1 | Dual−方案 CI | 近义冲突胜率 | 改写胜率 |
| --- | --- | --- | --- | --- | --- |
| 42 | none | 81.83 | -2.67 [-6.59, 1.16] | — | — |
| 42 | origin | 79.17 | 0.00 [-3.90, 3.82] | — | — |
| 42 | current | 80.00 | -0.83 [-4.06, 2.37] | — | — |
| 42 | dual | 79.17 | — | — | — |
| 42 | joint_residual | 77.00 | 2.17 [-2.02, 6.31] | — | — |
| 42 | ridge | 52.00 | 27.17 [22.05, 32.20] | — | — |
| 43 | none | 80.00 | 4.83 [1.04, 8.62] | — | — |
| 43 | origin | 80.50 | 4.33 [0.99, 7.76] | — | — |
| 43 | current | 82.67 | 2.17 [-0.84, 5.19] | — | — |
| 43 | dual | 84.83 | — | — | — |
| 43 | joint_residual | 83.17 | 1.67 [-1.79, 5.12] | — | — |
| 43 | ridge | 52.00 | 32.83 [28.05, 37.54] | — | — |
| 44 | none | 76.00 | 4.50 [0.16, 8.83] | — | — |
| 44 | origin | 78.67 | 1.83 [-2.07, 5.72] | — | — |
| 44 | current | 81.17 | -0.67 [-4.13, 2.78] | — | — |
| 44 | dual | 80.50 | — | — | — |
| 44 | joint_residual | 83.50 | -3.00 [-6.69, 0.67] | — | — |
| 44 | ridge | 52.00 | 28.50 [23.26, 33.72] | — | — |

## M2 匹配 99/1552

来源 results/story/hermes3_8b/internal/evidence.json

| 特征块 | RMS 差（原单位） | 胜率 |
| --- | --- | --- |
| structural | 0.1975 | 85.86 |
| dynamic | 0.0142 | 52.53 |
| semantic | -0.0417 | 26.26 |
| acceleration | 0.0413 | 52.53 |
| internal | -0.0013 | 42.42 |

## M3/M5 条件干预 internal

来源 results/story/hermes3_8b/internal/evidence.json

| 种子 | 方案 | Hit@1 | Dual−方案 CI | 近义冲突胜率 | 改写胜率 |
| --- | --- | --- | --- | --- | --- |
| 42 | none | 85.83 | 2.33 [-1.13, 5.64] | — | — |
| 42 | origin | 82.67 | 5.50 [2.56, 8.46] | — | — |
| 42 | current | 83.83 | 4.33 [1.14, 7.54] | — | — |
| 42 | dual | 88.17 | — | — | — |
| 42 | joint_residual | 82.67 | 5.50 [2.31, 8.70] | — | — |
| 42 | ridge | 66.00 | 22.17 [17.67, 26.45] | — | — |
| 43 | none | 85.33 | 3.33 [0.17, 6.53] | — | — |
| 43 | origin | 79.50 | 9.17 [5.88, 12.54] | — | — |
| 43 | current | 88.00 | 0.67 [-2.05, 3.41] | — | — |
| 43 | dual | 88.67 | — | — | — |
| 43 | joint_residual | 82.83 | 5.83 [2.70, 8.90] | — | — |
| 43 | ridge | 66.00 | 22.67 [18.15, 27.03] | — | — |
| 44 | none | 84.83 | 0.83 [-2.66, 4.40] | — | — |
| 44 | origin | 78.67 | 7.00 [3.41, 10.62] | — | — |
| 44 | current | 85.33 | 0.33 [-2.53, 3.27] | — | — |
| 44 | dual | 85.67 | — | — | — |
| 44 | joint_residual | 82.67 | 3.00 [-0.16, 6.14] | — | — |
| 44 | ridge | 66.00 | 19.67 [15.30, 23.86] | — | — |

## M8 恢复

来源 results/story/hermes3_8b/recovery/recovery.json

| 条件 | 纠错 | 保留 | 恢复 | 同时成功 |
| --- | --- | --- | --- | --- |
| vanilla/free | 100.00 | 100.00 | 100.00 | 100.00 |
| vanilla/fixed | 100.00 | 100.00 | 100.00 | 100.00 |
| orig_d5/free | 100.00 | 100.00 | 100.00 | 100.00 |
| orig_d5/fixed | 100.00 | 100.00 | 100.00 | 100.00 |
| nyquist/free | 100.00 | 100.00 | 100.00 | 100.00 |
| nyquist/fixed | 100.00 | 100.00 | 100.00 | 100.00 |
| adaptive/free | 100.00 | 100.00 | 100.00 | 100.00 |
| adaptive/fixed | 100.00 | 100.00 | 100.00 | 100.00 |
| nyq_adapt/free | 100.00 | 100.00 | 100.00 | 100.00 |
| nyq_adapt/fixed | 100.00 | 100.00 | 100.00 | 100.00 |
| hard_mask/free | 100.00 | 0.00 | 100.00 | 0.00 |
| hard_mask/fixed | 100.00 | 0.00 | 100.00 | 0.00 |
| soft_logit_bias/free | 100.00 | 0.00 | 98.00 | 0.00 |
| soft_logit_bias/fixed | 100.00 | 0.00 | 100.00 | 0.00 |
| delete_reprefill/free | 100.00 | 0.00 | 100.00 | 0.00 |
| delete_reprefill/fixed | 100.00 | 0.00 | 100.00 | 0.00 |
