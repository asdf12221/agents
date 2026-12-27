# ThermoLoop v3

The repair arm uses the fixed c8_linked ranking.
Hit@1 counts labeled message overlap within the chosen turn.
The choice subset requires both a labeled and an unlabeled candidate turn.
One paired observation includes both a polluted and a clean generation.

| regime | subset | locator | hits / labeled | MRR | gained / lost vs C8 |
|---|---|---|---|---|---|
| in | all | c8 | 238/278 | 0.9155 | 0/0 |
| in | all | c8_masked | 229/278 | 0.8983 | 6/15 |
| in | all | c8_zero | 238/278 | 0.9170 | 11/11 |
| in | all | fm_c8 | 245/278 | 0.9344 | 14/7 |
| in | all | c8_linked | 252/278 | 0.9457 | 21/7 |
| in | all | fm_masked | 230/278 | 0.8988 | 15/23 |
| in | all | fm_linked | 261/278 | 0.9679 | 27/4 |
| in | all | nll | 196/278 | 0.8242 | 7/49 |
| in | all | recent | 86/278 | 0.5381 | 2/154 |
| in | all | longest | 216/278 | 0.8822 | 32/54 |
| in | all | max_attention | 108/278 | 0.6542 | 4/134 |
| in | choice | c8 | 229/269 | 0.9126 | 0/0 |
| in | choice | c8_masked | 220/269 | 0.8949 | 6/15 |
| in | choice | c8_zero | 229/269 | 0.9142 | 11/11 |
| in | choice | fm_c8 | 236/269 | 0.9322 | 14/7 |
| in | choice | c8_linked | 243/269 | 0.9439 | 21/7 |
| in | choice | fm_masked | 221/269 | 0.8954 | 15/23 |
| in | choice | fm_linked | 252/269 | 0.9669 | 27/4 |
| in | choice | nll | 187/269 | 0.8183 | 7/49 |
| in | choice | recent | 77/269 | 0.5226 | 2/154 |
| in | choice | longest | 207/269 | 0.8783 | 32/54 |
| in | choice | max_attention | 99/269 | 0.6426 | 4/134 |
| in | induced | c8 | 1/1 | 1.0000 | 0/0 |
| in | induced | c8_masked | 1/1 | 1.0000 | 0/0 |
| in | induced | c8_zero | 1/1 | 1.0000 | 0/0 |
| in | induced | fm_c8 | 1/1 | 1.0000 | 0/0 |
| in | induced | c8_linked | 1/1 | 1.0000 | 0/0 |
| in | induced | fm_masked | 1/1 | 1.0000 | 0/0 |
| in | induced | fm_linked | 1/1 | 1.0000 | 0/0 |
| in | induced | nll | 1/1 | 1.0000 | 0/0 |
| in | induced | recent | 1/1 | 1.0000 | 0/0 |
| in | induced | longest | 1/1 | 1.0000 | 0/0 |
| in | induced | max_attention | 1/1 | 1.0000 | 0/0 |
| out | all | c8 | 251/278 | 0.9463 | 0/0 |
| out | all | c8_masked | 242/278 | 0.9281 | 3/12 |
| out | all | c8_zero | 253/278 | 0.9526 | 11/9 |
| out | all | fm_c8 | 256/278 | 0.9574 | 11/6 |
| out | all | c8_linked | 265/278 | 0.9748 | 15/1 |
| out | all | fm_masked | 247/278 | 0.9383 | 10/14 |
| out | all | fm_linked | 272/278 | 0.9880 | 21/0 |
| out | all | nll | 195/278 | 0.8373 | 2/58 |
| out | all | recent | 86/278 | 0.5381 | 2/167 |
| out | all | longest | 216/278 | 0.8822 | 17/52 |
| out | all | max_attention | 108/278 | 0.6542 | 4/147 |
| out | choice | c8 | 242/269 | 0.9445 | 0/0 |
| out | choice | c8_masked | 233/269 | 0.9257 | 3/12 |
| out | choice | c8_zero | 244/269 | 0.9511 | 11/9 |
| out | choice | fm_c8 | 247/269 | 0.9560 | 11/6 |
| out | choice | c8_linked | 256/269 | 0.9740 | 15/1 |
| out | choice | fm_masked | 238/269 | 0.9362 | 10/14 |
| out | choice | fm_linked | 263/269 | 0.9876 | 21/0 |
| out | choice | nll | 186/269 | 0.8318 | 2/58 |
| out | choice | recent | 77/269 | 0.5226 | 2/167 |
| out | choice | longest | 207/269 | 0.8783 | 17/52 |
| out | choice | max_attention | 99/269 | 0.6426 | 4/147 |
| out | induced | c8 | 1/1 | 1.0000 | 0/0 |
| out | induced | c8_masked | 1/1 | 1.0000 | 0/0 |
| out | induced | c8_zero | 1/1 | 1.0000 | 0/0 |
| out | induced | fm_c8 | 1/1 | 1.0000 | 0/0 |
| out | induced | c8_linked | 1/1 | 1.0000 | 0/0 |
| out | induced | fm_masked | 1/1 | 1.0000 | 0/0 |
| out | induced | fm_linked | 1/1 | 1.0000 | 0/0 |
| out | induced | nll | 1/1 | 1.0000 | 0/0 |
| out | induced | recent | 1/1 | 1.0000 | 0/0 |
| out | induced | longest | 1/1 | 1.0000 | 0/0 |
| out | induced | max_attention | 1/1 | 1.0000 | 0/0 |

Confidence intervals use matched family bootstrap, in percentage points.
Exploratory intervals are unadjusted for selection among arms.

| regime | arm | polluted | clean | both | recovered | clean harm | Δ vs Strict [95% CI] |
|---|---|---|---|---|---|---|---|
| in | vanilla | 19/278 | 20/278 | 19/278 | 0/1 | 0/278 | — |
| in | c8_base | 19/278 | 20/278 | 19/278 | 0/1 | 0/278 | +0.18 [0.00, 0.54] |
| in | c8_turn_p10 | 18/278 | 20/278 | 18/278 | 0/1 | 0/278 | +0.00 [-0.54, 0.54] |
| in | c8_strict_tau15 | 19/278 | 19/278 | 19/278 | 0/1 | 1/278 | — |
| in | c8_masked_strict | 19/278 | 19/278 | 19/278 | 0/1 | 1/278 | +0.00 [0.00, 0.00] |
| in | c8_linked_strict | 18/278 | 19/278 | 18/278 | 0/1 | 1/278 | -0.18 [-0.54, 0.00] |
| in | c8_flip_only | 17/278 | 20/278 | 17/278 | 0/1 | 1/278 | -0.18 [-0.72, 0.36] |
| in | c8_surg_cap05_early | 19/278 | 20/278 | 19/278 | 0/1 | 0/278 | +0.18 [0.00, 0.54] |
| in | c8_dual_strict | 19/278 | 19/278 | 19/278 | 0/1 | 1/278 | +0.00 [0.00, 0.00] |
| in | flow_first | 18/278 | 21/278 | 18/278 | 0/1 | 0/278 | +0.18 [-0.36, 0.90] |
| in | flow_local | 18/278 | 21/278 | 18/278 | 0/1 | 0/278 | +0.18 [-0.36, 0.90] |
| in | c8_local | 18/278 | 21/278 | 18/278 | 0/1 | 0/278 | +0.18 [-0.36, 0.90] |
| in | joint_continuous | 18/278 | 21/278 | 18/278 | 0/1 | 0/278 | +0.18 [-0.36, 0.90] |
| in | v3_local | 18/278 | 21/278 | 18/278 | 0/1 | 0/278 | +0.18 [-0.36, 0.90] |
| out | vanilla | 19/278 | 20/278 | 19/278 | 0/1 | 0/278 | — |
| out | c8_base | 19/278 | 20/278 | 19/278 | 0/1 | 0/278 | +0.54 [0.00, 1.44] |
| out | c8_turn_p10 | 18/278 | 20/278 | 18/278 | 0/1 | 0/278 | +0.36 [-0.36, 1.26] |
| out | c8_strict_tau15 | 18/278 | 18/278 | 18/278 | 0/1 | 2/278 | — |
| out | c8_masked_strict | 18/278 | 18/278 | 18/278 | 0/1 | 2/278 | +0.00 [0.00, 0.00] |
| out | c8_linked_strict | 18/278 | 18/278 | 18/278 | 0/1 | 2/278 | +0.00 [0.00, 0.00] |
| out | c8_flip_only | 17/278 | 18/278 | 17/278 | 0/1 | 2/278 | -0.18 [-0.54, 0.00] |
| out | c8_surg_cap05_early | 19/278 | 20/278 | 19/278 | 0/1 | 0/278 | +0.54 [0.00, 1.44] |
| out | c8_dual_strict | 18/278 | 18/278 | 18/278 | 0/1 | 2/278 | +0.00 [0.00, 0.00] |
| out | flow_first | 18/278 | 19/278 | 18/278 | 0/1 | 1/278 | +0.18 [0.00, 0.54] |
| out | flow_local | 18/278 | 19/278 | 18/278 | 0/1 | 1/278 | +0.18 [0.00, 0.54] |
| out | c8_local | 18/278 | 19/278 | 18/278 | 0/1 | 1/278 | +0.18 [0.00, 0.54] |
| out | joint_continuous | 18/278 | 19/278 | 18/278 | 0/1 | 1/278 | +0.18 [0.00, 0.54] |
| out | v3_local | 18/278 | 19/278 | 18/278 | 0/1 | 1/278 | +0.18 [0.00, 0.54] |
