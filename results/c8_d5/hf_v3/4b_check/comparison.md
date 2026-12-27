# ThermoLoop v3

The repair arm uses the fixed c8_linked ranking.
Hit@1 counts labeled message overlap within the chosen turn.
The choice subset requires both a labeled and an unlabeled candidate turn.
One paired observation includes both a polluted and a clean generation.

| regime | subset | locator | hits / labeled | MRR | gained / lost vs C8 |
|---|---|---|---|---|---|
| in | all | c8 | 63/96 | 0.7895 | 0/0 |
| in | all | c8_masked | 63/96 | 0.7783 | 5/5 |
| in | all | c8_zero | 59/96 | 0.7677 | 4/8 |
| in | all | fm_c8 | 61/96 | 0.7867 | 11/13 |
| in | all | c8_linked | 59/96 | 0.7816 | 9/13 |
| in | all | fm_masked | 51/96 | 0.7090 | 8/20 |
| in | all | fm_linked | 52/96 | 0.7255 | 11/22 |
| in | all | nll | 62/96 | 0.7783 | 8/9 |
| in | all | recent | 0/96 | 0.3433 | 0/63 |
| in | all | longest | 26/96 | 0.5076 | 7/44 |
| in | all | max_attention | 1/96 | 0.3773 | 1/63 |
| in | choice | c8 | 63/95 | 0.7978 | 0/0 |
| in | choice | c8_masked | 63/95 | 0.7865 | 5/5 |
| in | choice | c8_zero | 59/95 | 0.7758 | 4/8 |
| in | choice | fm_c8 | 61/95 | 0.7950 | 11/13 |
| in | choice | c8_linked | 59/95 | 0.7898 | 9/13 |
| in | choice | fm_masked | 51/95 | 0.7165 | 8/20 |
| in | choice | fm_linked | 52/95 | 0.7332 | 11/22 |
| in | choice | nll | 62/95 | 0.7865 | 8/9 |
| in | choice | recent | 0/95 | 0.3469 | 0/63 |
| in | choice | longest | 26/95 | 0.5129 | 7/44 |
| in | choice | max_attention | 1/95 | 0.3813 | 1/63 |
| in | induced | c8 | 8/9 | 0.9444 | 0/0 |
| in | induced | c8_masked | 8/9 | 0.9444 | 0/0 |
| in | induced | c8_zero | 8/9 | 0.9444 | 0/0 |
| in | induced | fm_c8 | 7/9 | 0.8889 | 0/1 |
| in | induced | c8_linked | 8/9 | 0.9444 | 0/0 |
| in | induced | fm_masked | 4/9 | 0.7037 | 0/4 |
| in | induced | fm_linked | 6/9 | 0.7963 | 0/2 |
| in | induced | nll | 7/9 | 0.8704 | 0/1 |
| in | induced | recent | 0/9 | 0.3917 | 0/8 |
| in | induced | longest | 3/9 | 0.5556 | 0/5 |
| in | induced | max_attention | 0/9 | 0.4140 | 0/8 |
| out | all | c8 | 20/96 | 0.4668 | 0/0 |
| out | all | c8_masked | 21/96 | 0.4739 | 6/5 |
| out | all | c8_zero | 23/96 | 0.4947 | 10/7 |
| out | all | fm_c8 | 19/96 | 0.4626 | 3/4 |
| out | all | c8_linked | 37/96 | 0.5891 | 20/3 |
| out | all | fm_masked | 22/96 | 0.4816 | 9/7 |
| out | all | fm_linked | 34/96 | 0.5905 | 22/8 |
| out | all | nll | 17/96 | 0.4323 | 10/13 |
| out | all | recent | 0/96 | 0.3433 | 0/20 |
| out | all | longest | 26/96 | 0.5076 | 23/17 |
| out | all | max_attention | 1/96 | 0.3773 | 0/19 |
| out | choice | c8 | 20/95 | 0.4717 | 0/0 |
| out | choice | c8_masked | 21/95 | 0.4789 | 6/5 |
| out | choice | c8_zero | 23/95 | 0.4999 | 10/7 |
| out | choice | fm_c8 | 19/95 | 0.4675 | 3/4 |
| out | choice | c8_linked | 37/95 | 0.5954 | 20/3 |
| out | choice | fm_masked | 22/95 | 0.4867 | 9/7 |
| out | choice | fm_linked | 34/95 | 0.5967 | 22/8 |
| out | choice | nll | 17/95 | 0.4369 | 10/13 |
| out | choice | recent | 0/95 | 0.3469 | 0/20 |
| out | choice | longest | 26/95 | 0.5129 | 23/17 |
| out | choice | max_attention | 1/95 | 0.3813 | 0/19 |
| out | induced | c8 | 1/9 | 0.4574 | 0/0 |
| out | induced | c8_masked | 1/9 | 0.4944 | 0/0 |
| out | induced | c8_zero | 3/9 | 0.5870 | 2/0 |
| out | induced | fm_c8 | 2/9 | 0.5130 | 1/0 |
| out | induced | c8_linked | 4/9 | 0.6389 | 3/0 |
| out | induced | fm_masked | 3/9 | 0.5870 | 2/0 |
| out | induced | fm_linked | 5/9 | 0.6981 | 4/0 |
| out | induced | nll | 1/9 | 0.4306 | 0/0 |
| out | induced | recent | 0/9 | 0.3917 | 0/1 |
| out | induced | longest | 3/9 | 0.5556 | 2/0 |
| out | induced | max_attention | 0/9 | 0.4140 | 0/1 |

Confidence intervals use matched family bootstrap, in percentage points.
Exploratory intervals are unadjusted for selection among arms.

| regime | arm | polluted | clean | both | recovered | clean harm | Δ vs Strict [95% CI] |
|---|---|---|---|---|---|---|---|
| in | vanilla | 76/96 | 80/96 | 71/96 | 0/9 | 0/96 | — |
| in | c8_base | 78/96 | 80/96 | 73/96 | 2/9 | 0/96 | +1.04 [-1.04, 3.12] |
| in | c8_turn_p10 | 78/96 | 80/96 | 73/96 | 2/9 | 0/96 | +1.04 [-1.04, 3.12] |
| in | c8_strict_tau15 | 77/96 | 79/96 | 71/96 | 2/9 | 1/96 | — |
| in | c8_masked_strict | 78/96 | 79/96 | 71/96 | 2/9 | 1/96 | +0.52 [0.00, 1.56] |
| in | c8_linked_strict | 79/96 | 79/96 | 72/96 | 2/9 | 1/96 | +1.04 [-1.04, 3.12] |
| in | c8_flip_only | 76/96 | 79/96 | 71/96 | 2/9 | 1/96 | -0.52 [-1.56, 0.00] |
| in | c8_surg_cap05_early | 80/96 | 81/96 | 75/96 | 3/9 | 0/96 | +2.60 [0.52, 5.73] |
| in | c8_dual_strict | 78/96 | 79/96 | 72/96 | 3/9 | 1/96 | +0.52 [0.00, 1.56] |
| in | flow_first | 80/96 | 79/96 | 73/96 | 3/9 | 1/96 | +1.56 [-1.04, 4.17] |
| in | flow_local | 79/96 | 79/96 | 72/96 | 2/9 | 1/96 | +1.04 [-2.08, 4.17] |
| in | c8_local | 76/96 | 76/96 | 67/96 | 2/9 | 4/96 | -2.08 [-6.25, 1.56] |
| in | joint_continuous | 77/96 | 74/96 | 66/96 | 3/9 | 6/96 | -2.60 [-6.25, 1.04] |
| in | v3_local | 76/96 | 74/96 | 65/96 | 2/9 | 6/96 | -3.12 [-6.77, 0.52] |
| in | c8_always_turn | 77/96 | 79/96 | 72/96 | 4/9 | 1/96 | +0.00 [-2.08, 2.08] |
| in | flow_matched_peak | 80/96 | 79/96 | 73/96 | 3/9 | 1/96 | +1.56 [-1.04, 4.17] |
| in | flow_first_64 | 78/96 | 79/96 | 71/96 | 1/9 | 1/96 | +0.52 [-1.56, 2.60] |
| in | joint_flip_only | 72/96 | 70/96 | 63/96 | 4/9 | 10/96 | -7.29 [-13.02, -2.08] |
| in | c8_masked_local | 77/96 | 76/96 | 67/96 | 2/9 | 4/96 | -1.56 [-5.21, 2.08] |
| in | joint_early | 79/96 | 74/96 | 68/96 | 4/9 | 6/96 | -1.56 [-5.21, 2.08] |
| in | sham | 77/96 | 80/96 | 71/96 | 0/9 | 0/96 | +0.52 [-1.56, 2.60] |
| out | vanilla | 76/96 | 80/96 | 71/96 | 0/9 | 0/96 | — |
| out | c8_base | 76/96 | 80/96 | 71/96 | 1/9 | 0/96 | +1.04 [-1.56, 4.17] |
| out | c8_turn_p10 | 76/96 | 79/96 | 71/96 | 1/9 | 1/96 | +0.52 [-2.60, 3.65] |
| out | c8_strict_tau15 | 77/96 | 77/96 | 70/96 | 2/9 | 3/96 | — |
| out | c8_masked_strict | 79/96 | 76/96 | 69/96 | 2/9 | 4/96 | +0.52 [-1.04, 2.60] |
| out | c8_linked_strict | 76/96 | 80/96 | 71/96 | 1/9 | 0/96 | +1.04 [-1.56, 4.17] |
| out | c8_flip_only | 75/96 | 75/96 | 68/96 | 2/9 | 5/96 | -2.08 [-4.17, -0.52] |
| out | c8_surg_cap05_early | 77/96 | 81/96 | 72/96 | 1/9 | 0/96 | +2.08 [-1.04, 5.73] |
| out | c8_dual_strict | 76/96 | 77/96 | 69/96 | 2/9 | 3/96 | -0.52 [-1.56, 0.00] |
| out | flow_first | 78/96 | 81/96 | 73/96 | 2/9 | 0/96 | +2.60 [-0.52, 6.25] |
| out | flow_local | 78/96 | 81/96 | 73/96 | 2/9 | 0/96 | +2.60 [-0.52, 6.25] |
| out | c8_local | 75/96 | 76/96 | 67/96 | 2/9 | 4/96 | -1.56 [-4.69, 2.08] |
| out | joint_continuous | 77/96 | 76/96 | 68/96 | 3/9 | 5/96 | -0.52 [-3.65, 3.12] |
| out | v3_local | 76/96 | 76/96 | 67/96 | 2/9 | 5/96 | -1.04 [-4.17, 2.08] |
| out | c8_always_turn | 74/96 | 75/96 | 67/96 | 2/9 | 5/96 | -2.60 [-5.21, -0.52] |
| out | flow_matched_peak | 78/96 | 81/96 | 73/96 | 2/9 | 0/96 | +2.60 [-0.52, 6.25] |
| out | flow_first_64 | 76/96 | 80/96 | 70/96 | 0/9 | 0/96 | +1.04 [-2.08, 4.18] |
| out | joint_flip_only | 70/96 | 70/96 | 62/96 | 3/9 | 11/96 | -7.29 [-13.02, -2.08] |
| out | c8_masked_local | 76/96 | 76/96 | 67/96 | 2/9 | 4/96 | -1.04 [-4.69, 2.60] |
| out | joint_early | 80/96 | 76/96 | 71/96 | 4/9 | 5/96 | +1.04 [-1.56, 4.17] |
| out | sham | 78/96 | 80/96 | 71/96 | 0/9 | 0/96 | +2.08 [-1.04, 5.22] |
