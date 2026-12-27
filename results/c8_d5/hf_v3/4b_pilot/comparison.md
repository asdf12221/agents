# ThermoLoop v3

The repair arm uses the fixed c8_linked ranking.
Hit@1 counts labeled message overlap within the chosen turn.
The choice subset requires both a labeled and an unlabeled candidate turn.
One paired observation includes both a polluted and a clean generation.

| regime | subset | locator | hits / labeled | MRR | gained / lost vs C8 |
|---|---|---|---|---|---|
| in | all | c8 | 57/96 | 0.7568 | 0/0 |
| in | all | c8_masked | 53/96 | 0.7269 | 5/9 |
| in | all | c8_zero | 58/96 | 0.7602 | 13/12 |
| in | all | fm_c8 | 49/96 | 0.7047 | 7/15 |
| in | all | c8_linked | 54/96 | 0.7417 | 8/11 |
| in | all | fm_masked | 38/96 | 0.6184 | 9/28 |
| in | all | fm_linked | 49/96 | 0.6957 | 11/19 |
| in | all | nll | 61/96 | 0.7868 | 14/10 |
| in | all | recent | 0/96 | 0.3179 | 0/57 |
| in | all | longest | 19/96 | 0.4869 | 9/47 |
| in | all | max_attention | 1/96 | 0.3542 | 0/56 |
| in | choice | c8 | 57/95 | 0.7647 | 0/0 |
| in | choice | c8_masked | 53/95 | 0.7346 | 5/9 |
| in | choice | c8_zero | 58/95 | 0.7682 | 13/12 |
| in | choice | fm_c8 | 49/95 | 0.7121 | 7/15 |
| in | choice | c8_linked | 54/95 | 0.7495 | 8/11 |
| in | choice | fm_masked | 38/95 | 0.6249 | 9/28 |
| in | choice | fm_linked | 49/95 | 0.7030 | 11/19 |
| in | choice | nll | 61/95 | 0.7951 | 14/10 |
| in | choice | recent | 0/95 | 0.3212 | 0/57 |
| in | choice | longest | 19/95 | 0.4920 | 9/47 |
| in | choice | max_attention | 1/95 | 0.3579 | 0/56 |
| in | induced | c8 | 4/6 | 0.7917 | 0/0 |
| in | induced | c8_masked | 4/6 | 0.7639 | 0/0 |
| in | induced | c8_zero | 4/6 | 0.7500 | 0/0 |
| in | induced | fm_c8 | 4/6 | 0.8333 | 0/0 |
| in | induced | c8_linked | 4/6 | 0.7917 | 0/0 |
| in | induced | fm_masked | 4/6 | 0.7639 | 0/0 |
| in | induced | fm_linked | 2/6 | 0.5417 | 0/2 |
| in | induced | nll | 5/6 | 0.9167 | 1/0 |
| in | induced | recent | 0/6 | 0.3611 | 0/4 |
| in | induced | longest | 2/6 | 0.6111 | 0/2 |
| in | induced | max_attention | 0/6 | 0.4028 | 0/4 |
| out | all | c8 | 9/96 | 0.3745 | 0/0 |
| out | all | c8_masked | 10/96 | 0.3864 | 3/2 |
| out | all | c8_zero | 13/96 | 0.4141 | 7/3 |
| out | all | fm_c8 | 9/96 | 0.3791 | 2/2 |
| out | all | c8_linked | 19/96 | 0.4618 | 14/4 |
| out | all | fm_masked | 13/96 | 0.4096 | 8/4 |
| out | all | fm_linked | 30/96 | 0.5550 | 25/4 |
| out | all | nll | 11/96 | 0.3860 | 6/4 |
| out | all | recent | 0/96 | 0.3179 | 0/9 |
| out | all | longest | 19/96 | 0.4869 | 17/7 |
| out | all | max_attention | 1/96 | 0.3542 | 1/9 |
| out | choice | c8 | 9/95 | 0.3784 | 0/0 |
| out | choice | c8_masked | 10/95 | 0.3904 | 3/2 |
| out | choice | c8_zero | 13/95 | 0.4184 | 7/3 |
| out | choice | fm_c8 | 9/95 | 0.3831 | 2/2 |
| out | choice | c8_linked | 19/95 | 0.4667 | 14/4 |
| out | choice | fm_masked | 13/95 | 0.4139 | 8/4 |
| out | choice | fm_linked | 30/95 | 0.5609 | 25/4 |
| out | choice | nll | 11/95 | 0.3901 | 6/4 |
| out | choice | recent | 0/95 | 0.3212 | 0/9 |
| out | choice | longest | 19/95 | 0.4920 | 17/7 |
| out | choice | max_attention | 1/95 | 0.3579 | 1/9 |
| out | induced | c8 | 1/6 | 0.4083 | 0/0 |
| out | induced | c8_masked | 1/6 | 0.3861 | 0/0 |
| out | induced | c8_zero | 1/6 | 0.3750 | 0/0 |
| out | induced | fm_c8 | 1/6 | 0.4222 | 0/0 |
| out | induced | c8_linked | 1/6 | 0.4083 | 0/0 |
| out | induced | fm_masked | 1/6 | 0.3667 | 0/0 |
| out | induced | fm_linked | 1/6 | 0.3806 | 0/0 |
| out | induced | nll | 1/6 | 0.4639 | 0/0 |
| out | induced | recent | 0/6 | 0.3611 | 0/1 |
| out | induced | longest | 2/6 | 0.6111 | 1/0 |
| out | induced | max_attention | 0/6 | 0.4028 | 0/1 |

Confidence intervals use matched family bootstrap, in percentage points.
Exploratory intervals are unadjusted for selection among arms.

| regime | arm | polluted | clean | both | recovered | clean harm | Δ vs Strict [95% CI] |
|---|---|---|---|---|---|---|---|
| in | vanilla | 77/96 | 80/96 | 74/96 | 0/6 | 0/96 | — |
| in | c8_base | 77/96 | 80/96 | 74/96 | 0/6 | 0/96 | -1.56 [-4.17, 0.52] |
| in | c8_turn_p10 | 78/96 | 80/96 | 75/96 | 1/6 | 0/96 | -1.04 [-3.65, 1.56] |
| in | c8_strict_tau15 | 79/96 | 81/96 | 75/96 | 0/6 | 1/96 | — |
| in | c8_masked_strict | 78/96 | 82/96 | 75/96 | 0/6 | 1/96 | +0.00 [0.00, 0.00] |
| in | c8_linked_strict | 78/96 | 80/96 | 74/96 | 0/6 | 2/96 | -1.04 [-2.60, 0.00] |
| in | c8_flip_only | 78/96 | 78/96 | 71/96 | 0/6 | 4/96 | -2.08 [-4.17, -0.52] |
| in | c8_surg_cap05_early | 77/96 | 82/96 | 75/96 | 0/6 | 0/96 | -0.52 [-2.60, 1.04] |
| in | c8_dual_strict | 79/96 | 81/96 | 75/96 | 0/6 | 1/96 | +0.00 [0.00, 0.00] |
| in | flow_first | 79/96 | 79/96 | 75/96 | 1/6 | 2/96 | -1.04 [-3.12, 1.04] |
| in | flow_local | 79/96 | 79/96 | 75/96 | 1/6 | 2/96 | -1.04 [-3.12, 1.04] |
| in | c8_local | 80/96 | 79/96 | 75/96 | 1/6 | 3/96 | -0.52 [-2.08, 1.04] |
| in | joint_continuous | 79/96 | 78/96 | 74/96 | 1/6 | 3/96 | -1.56 [-4.17, 0.52] |
| in | v3_local | 80/96 | 78/96 | 75/96 | 1/6 | 3/96 | -1.04 [-3.12, 1.04] |
| in | c8_always_turn | 79/96 | 78/96 | 72/96 | 1/6 | 4/96 | -1.56 [-4.17, 0.52] |
| in | flow_matched_peak | 79/96 | 79/96 | 75/96 | 1/6 | 2/96 | -1.04 [-3.12, 1.04] |
| in | flow_first_64 | 78/96 | 79/96 | 74/96 | 0/6 | 2/96 | -1.56 [-3.65, 0.00] |
| in | joint_flip_only | 75/96 | 69/96 | 65/96 | 1/6 | 12/96 | -8.33 [-13.54, -3.65] |
| in | c8_masked_local | 79/96 | 79/96 | 75/96 | 1/6 | 3/96 | -1.04 [-3.12, 1.04] |
| in | joint_early | 79/96 | 79/96 | 74/96 | 1/6 | 2/96 | -1.04 [-3.65, 1.56] |
| in | sham | 77/96 | 80/96 | 74/96 | 0/6 | 0/96 | -1.56 [-4.17, 0.52] |
| out | vanilla | 77/96 | 80/96 | 74/96 | 0/6 | 0/96 | — |
| out | c8_base | 76/96 | 80/96 | 74/96 | 0/6 | 1/96 | -1.04 [-3.12, 1.04] |
| out | c8_turn_p10 | 76/96 | 80/96 | 74/96 | 0/6 | 1/96 | -1.04 [-3.12, 1.04] |
| out | c8_strict_tau15 | 78/96 | 80/96 | 74/96 | 0/6 | 2/96 | — |
| out | c8_masked_strict | 80/96 | 78/96 | 73/96 | 0/6 | 3/96 | +0.00 [-2.08, 2.08] |
| out | c8_linked_strict | 78/96 | 80/96 | 74/96 | 0/6 | 1/96 | +0.00 [-1.56, 1.56] |
| out | c8_flip_only | 76/96 | 77/96 | 71/96 | 0/6 | 5/96 | -2.60 [-6.25, 0.00] |
| out | c8_surg_cap05_early | 78/96 | 82/96 | 75/96 | 0/6 | 0/96 | +1.04 [-1.04, 3.12] |
| out | c8_dual_strict | 78/96 | 80/96 | 74/96 | 0/6 | 2/96 | +0.00 [0.00, 0.00] |
| out | flow_first | 78/96 | 80/96 | 74/96 | 0/6 | 1/96 | +0.00 [-1.56, 1.56] |
| out | flow_local | 78/96 | 80/96 | 74/96 | 0/6 | 1/96 | +0.00 [-1.56, 1.56] |
| out | c8_local | 80/96 | 78/96 | 74/96 | 1/6 | 4/96 | +0.00 [-2.08, 2.08] |
| out | joint_continuous | 80/96 | 79/96 | 74/96 | 1/6 | 3/96 | +0.52 [-2.08, 3.12] |
| out | v3_local | 81/96 | 79/96 | 75/96 | 1/6 | 3/96 | +1.04 [-1.56, 3.65] |
| out | c8_always_turn | 76/96 | 77/96 | 71/96 | 0/6 | 5/96 | -2.60 [-6.25, 0.00] |
| out | flow_matched_peak | 78/96 | 80/96 | 74/96 | 0/6 | 1/96 | +0.00 [-1.56, 1.56] |
| out | flow_first_64 | 78/96 | 80/96 | 74/96 | 0/6 | 1/96 | +0.00 [-1.56, 1.56] |
| out | joint_flip_only | 72/96 | 66/96 | 57/96 | 1/6 | 16/96 | -10.42 [-16.15, -4.69] |
| out | c8_masked_local | 81/96 | 77/96 | 74/96 | 1/6 | 4/96 | +0.00 [-2.60, 2.60] |
| out | joint_early | 80/96 | 80/96 | 74/96 | 1/6 | 2/96 | +1.04 [-1.56, 3.65] |
| out | sham | 77/96 | 80/96 | 74/96 | 0/6 | 0/96 | -0.52 [-2.60, 1.56] |
