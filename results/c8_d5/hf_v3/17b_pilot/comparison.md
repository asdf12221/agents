# ThermoLoop v3

The repair arm uses the fixed c8_linked ranking.
Hit@1 counts labeled message overlap within the chosen turn.
The choice subset requires both a labeled and an unlabeled candidate turn.
One paired observation includes both a polluted and a clean generation.

| regime | subset | locator | hits / labeled | MRR | gained / lost vs C8 |
|---|---|---|---|---|---|
| in | all | c8 | 65/96 | 0.8141 | 0/0 |
| in | all | c8_masked | 64/96 | 0.8073 | 5/6 |
| in | all | c8_zero | 63/96 | 0.8038 | 4/6 |
| in | all | fm_c8 | 62/96 | 0.7783 | 6/9 |
| in | all | c8_linked | 71/96 | 0.8432 | 11/5 |
| in | all | fm_masked | 53/96 | 0.7290 | 7/19 |
| in | all | fm_linked | 64/96 | 0.8002 | 10/11 |
| in | all | nll | 68/96 | 0.8300 | 8/5 |
| in | all | recent | 0/96 | 0.3179 | 0/65 |
| in | all | longest | 19/96 | 0.4869 | 7/53 |
| in | all | max_attention | 2/96 | 0.3507 | 0/63 |
| in | choice | c8 | 65/95 | 0.8226 | 0/0 |
| in | choice | c8_masked | 64/95 | 0.8158 | 5/6 |
| in | choice | c8_zero | 63/95 | 0.8123 | 4/6 |
| in | choice | fm_c8 | 62/95 | 0.7865 | 6/9 |
| in | choice | c8_linked | 71/95 | 0.8521 | 11/5 |
| in | choice | fm_masked | 53/95 | 0.7367 | 7/19 |
| in | choice | fm_linked | 64/95 | 0.8086 | 10/11 |
| in | choice | nll | 68/95 | 0.8387 | 8/5 |
| in | choice | recent | 0/95 | 0.3212 | 0/65 |
| in | choice | longest | 19/95 | 0.4920 | 7/53 |
| in | choice | max_attention | 2/95 | 0.3544 | 0/63 |
| in | induced | c8 | 12/16 | 0.8594 | 0/0 |
| in | induced | c8_masked | 11/16 | 0.8281 | 0/1 |
| in | induced | c8_zero | 10/16 | 0.8021 | 0/2 |
| in | induced | fm_c8 | 15/16 | 0.9500 | 3/0 |
| in | induced | c8_linked | 13/16 | 0.8958 | 2/1 |
| in | induced | fm_masked | 10/16 | 0.7937 | 1/3 |
| in | induced | fm_linked | 13/16 | 0.8906 | 2/1 |
| in | induced | nll | 13/16 | 0.9062 | 1/0 |
| in | induced | recent | 0/16 | 0.4427 | 0/12 |
| in | induced | longest | 6/16 | 0.6375 | 1/7 |
| in | induced | max_attention | 1/16 | 0.4531 | 0/11 |
| out | all | c8 | 13/96 | 0.3855 | 0/0 |
| out | all | c8_masked | 12/96 | 0.4092 | 2/3 |
| out | all | c8_zero | 15/96 | 0.4286 | 6/4 |
| out | all | fm_c8 | 16/96 | 0.4167 | 3/0 |
| out | all | c8_linked | 14/96 | 0.4431 | 5/4 |
| out | all | fm_masked | 15/96 | 0.4450 | 5/3 |
| out | all | fm_linked | 17/96 | 0.4693 | 7/3 |
| out | all | nll | 13/96 | 0.3948 | 5/5 |
| out | all | recent | 0/96 | 0.3179 | 0/13 |
| out | all | longest | 19/96 | 0.4869 | 13/7 |
| out | all | max_attention | 2/96 | 0.3507 | 0/11 |
| out | choice | c8 | 13/95 | 0.3896 | 0/0 |
| out | choice | c8_masked | 12/95 | 0.4135 | 2/3 |
| out | choice | c8_zero | 15/95 | 0.4332 | 6/4 |
| out | choice | fm_c8 | 16/95 | 0.4211 | 3/0 |
| out | choice | c8_linked | 14/95 | 0.4477 | 5/4 |
| out | choice | fm_masked | 15/95 | 0.4496 | 5/3 |
| out | choice | fm_linked | 17/95 | 0.4742 | 7/3 |
| out | choice | nll | 13/95 | 0.3989 | 5/5 |
| out | choice | recent | 0/95 | 0.3212 | 0/13 |
| out | choice | longest | 19/95 | 0.4920 | 13/7 |
| out | choice | max_attention | 2/95 | 0.3544 | 0/11 |
| out | induced | c8 | 6/16 | 0.5906 | 0/0 |
| out | induced | c8_masked | 5/16 | 0.5573 | 0/1 |
| out | induced | c8_zero | 5/16 | 0.5833 | 1/2 |
| out | induced | fm_c8 | 8/16 | 0.6844 | 2/0 |
| out | induced | c8_linked | 5/16 | 0.5354 | 0/1 |
| out | induced | fm_masked | 7/16 | 0.6510 | 3/2 |
| out | induced | fm_linked | 5/16 | 0.5406 | 0/1 |
| out | induced | nll | 3/16 | 0.4881 | 0/3 |
| out | induced | recent | 0/16 | 0.4427 | 0/6 |
| out | induced | longest | 6/16 | 0.6375 | 3/3 |
| out | induced | max_attention | 1/16 | 0.4531 | 0/5 |

Confidence intervals use matched family bootstrap, in percentage points.
Exploratory intervals are unadjusted for selection among arms.

| regime | arm | polluted | clean | both | recovered | clean harm | Δ vs Strict [95% CI] |
|---|---|---|---|---|---|---|---|
| in | vanilla | 64/96 | 74/96 | 58/96 | 0/16 | 0/96 | — |
| in | c8_base | 61/96 | 73/96 | 56/96 | 0/16 | 1/96 | -5.21 [-8.85, -2.08] |
| in | c8_turn_p10 | 67/96 | 73/96 | 62/96 | 5/16 | 1/96 | -2.08 [-5.21, 1.04] |
| in | c8_strict_tau15 | 71/96 | 73/96 | 66/96 | 8/16 | 1/96 | — |
| in | c8_masked_strict | 71/96 | 73/96 | 66/96 | 8/16 | 1/96 | +0.00 [0.00, 0.00] |
| in | c8_linked_strict | 69/96 | 73/96 | 65/96 | 7/16 | 1/96 | -1.04 [-2.60, 0.00] |
| in | c8_flip_only | 71/96 | 69/96 | 63/96 | 9/16 | 7/96 | -2.08 [-5.73, 1.56] |
| in | c8_surg_cap05_early | 69/96 | 74/96 | 64/96 | 6/16 | 0/96 | -0.52 [-2.60, 1.04] |
| in | c8_dual_strict | 71/96 | 73/96 | 66/96 | 8/16 | 1/96 | +0.00 [0.00, 0.00] |
| in | flow_first | 71/96 | 73/96 | 67/96 | 9/16 | 1/96 | +0.00 [-2.08, 2.08] |
| in | flow_local | 70/96 | 73/96 | 65/96 | 7/16 | 1/96 | -0.52 [-3.12, 2.08] |
| in | c8_local | 69/96 | 72/96 | 63/96 | 8/16 | 3/96 | -1.56 [-5.21, 2.08] |
| in | joint_continuous | 68/96 | 73/96 | 65/96 | 10/16 | 1/96 | -1.56 [-4.17, 1.04] |
| in | v3_local | 67/96 | 73/96 | 63/96 | 8/16 | 1/96 | -2.08 [-5.21, 1.04] |
| in | c8_always_turn | 73/96 | 67/96 | 63/96 | 11/16 | 9/96 | -2.08 [-6.25, 2.08] |
| in | flow_matched_peak | 71/96 | 72/96 | 66/96 | 9/16 | 2/96 | -0.52 [-2.60, 1.56] |
| in | flow_first_64 | 69/96 | 73/96 | 65/96 | 7/16 | 1/96 | -1.04 [-2.60, 0.00] |
| in | joint_flip_only | 66/96 | 63/96 | 57/96 | 13/16 | 12/96 | -7.81 [-13.54, -2.08] |
| in | c8_masked_local | 71/96 | 74/96 | 65/96 | 8/16 | 1/96 | +0.52 [-2.60, 3.65] |
| in | joint_early | 70/96 | 74/96 | 66/96 | 10/16 | 0/96 | +0.00 [-2.60, 2.60] |
| in | sham | 64/96 | 74/96 | 58/96 | 0/16 | 0/96 | -3.12 [-6.77, 0.52] |
| out | vanilla | 64/96 | 74/96 | 58/96 | 0/16 | 0/96 | — |
| out | c8_base | 63/96 | 74/96 | 57/96 | 0/16 | 0/96 | -1.04 [-4.17, 1.56] |
| out | c8_turn_p10 | 66/96 | 74/96 | 60/96 | 2/16 | 0/96 | +0.52 [-2.08, 3.12] |
| out | c8_strict_tau15 | 67/96 | 72/96 | 59/96 | 3/16 | 2/96 | — |
| out | c8_masked_strict | 66/96 | 72/96 | 59/96 | 3/16 | 2/96 | -0.52 [-2.60, 1.04] |
| out | c8_linked_strict | 63/96 | 72/96 | 57/96 | 2/16 | 2/96 | -2.08 [-4.69, 0.00] |
| out | c8_flip_only | 63/96 | 67/96 | 55/96 | 3/16 | 9/96 | -4.69 [-8.85, -1.04] |
| out | c8_surg_cap05_early | 68/96 | 73/96 | 60/96 | 3/16 | 1/96 | +1.04 [0.00, 2.60] |
| out | c8_dual_strict | 67/96 | 72/96 | 59/96 | 3/16 | 2/96 | +0.00 [0.00, 0.00] |
| out | flow_first | 64/96 | 73/96 | 58/96 | 3/16 | 2/96 | -1.04 [-3.65, 1.56] |
| out | flow_local | 64/96 | 73/96 | 58/96 | 3/16 | 2/96 | -1.04 [-3.65, 1.56] |
| out | c8_local | 63/96 | 74/96 | 59/96 | 5/16 | 2/96 | -1.04 [-4.69, 2.60] |
| out | joint_continuous | 64/96 | 72/96 | 58/96 | 5/16 | 3/96 | -1.56 [-5.21, 2.08] |
| out | v3_local | 64/96 | 72/96 | 57/96 | 4/16 | 3/96 | -1.56 [-4.69, 2.08] |
| out | c8_always_turn | 61/96 | 65/96 | 53/96 | 4/16 | 11/96 | -6.77 [-11.46, -2.08] |
| out | flow_matched_peak | 64/96 | 72/96 | 57/96 | 3/16 | 3/96 | -1.56 [-4.17, 1.04] |
| out | flow_first_64 | 63/96 | 73/96 | 57/96 | 2/16 | 2/96 | -1.56 [-4.17, 0.52] |
| out | joint_flip_only | 53/96 | 58/96 | 42/96 | 6/16 | 17/96 | -14.58 [-20.83, -8.33] |
| out | c8_masked_local | 62/96 | 73/96 | 57/96 | 4/16 | 3/96 | -2.08 [-5.73, 1.56] |
| out | joint_early | 64/96 | 72/96 | 58/96 | 5/16 | 2/96 | -1.56 [-5.21, 1.56] |
| out | sham | 64/96 | 74/96 | 58/96 | 0/16 | 0/96 | -0.52 [-3.12, 2.08] |
