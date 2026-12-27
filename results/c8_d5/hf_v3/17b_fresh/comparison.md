# ThermoLoop v3

The repair arm uses the fixed c8_linked ranking.
Hit@1 counts labeled message overlap within the chosen turn.
The choice subset requires both a labeled and an unlabeled candidate turn.
One paired observation includes both a polluted and a clean generation.

| regime | subset | locator | hits / labeled | MRR | gained / lost vs C8 |
|---|---|---|---|---|---|
| in | all | c8 | 102/136 | 0.8618 | 0/0 |
| in | all | c8_masked | 98/136 | 0.8437 | 6/10 |
| in | all | c8_zero | 97/136 | 0.8462 | 10/15 |
| in | all | fm_c8 | 88/136 | 0.7869 | 6/20 |
| in | all | c8_linked | 97/136 | 0.8468 | 15/20 |
| in | all | fm_masked | 70/136 | 0.7174 | 4/36 |
| in | all | fm_linked | 86/136 | 0.7891 | 14/30 |
| in | all | nll | 104/136 | 0.8670 | 13/11 |
| in | all | recent | 0/136 | 0.3069 | 0/102 |
| in | all | longest | 25/136 | 0.4750 | 4/81 |
| in | all | max_attention | 5/136 | 0.3477 | 0/97 |
| in | choice | c8 | 102/136 | 0.8618 | 0/0 |
| in | choice | c8_masked | 98/136 | 0.8437 | 6/10 |
| in | choice | c8_zero | 97/136 | 0.8462 | 10/15 |
| in | choice | fm_c8 | 88/136 | 0.7869 | 6/20 |
| in | choice | c8_linked | 97/136 | 0.8468 | 15/20 |
| in | choice | fm_masked | 70/136 | 0.7174 | 4/36 |
| in | choice | fm_linked | 86/136 | 0.7891 | 14/30 |
| in | choice | nll | 104/136 | 0.8670 | 13/11 |
| in | choice | recent | 0/136 | 0.3069 | 0/102 |
| in | choice | longest | 25/136 | 0.4750 | 4/81 |
| in | choice | max_attention | 5/136 | 0.3477 | 0/97 |
| in | induced | c8 | 18/21 | 0.9167 | 0/0 |
| in | induced | c8_masked | 18/21 | 0.9087 | 0/0 |
| in | induced | c8_zero | 18/21 | 0.9206 | 1/1 |
| in | induced | fm_c8 | 19/21 | 0.9365 | 2/1 |
| in | induced | c8_linked | 16/21 | 0.8810 | 2/4 |
| in | induced | fm_masked | 14/21 | 0.8095 | 0/4 |
| in | induced | fm_linked | 16/21 | 0.8730 | 2/4 |
| in | induced | nll | 15/21 | 0.8413 | 1/4 |
| in | induced | recent | 0/21 | 0.3010 | 0/18 |
| in | induced | longest | 1/21 | 0.3944 | 1/18 |
| in | induced | max_attention | 1/21 | 0.3389 | 0/17 |
| out | all | c8 | 34/136 | 0.4799 | 0/0 |
| out | all | c8_masked | 37/136 | 0.5186 | 13/10 |
| out | all | c8_zero | 27/136 | 0.4697 | 9/16 |
| out | all | fm_c8 | 27/136 | 0.4663 | 3/10 |
| out | all | c8_linked | 30/136 | 0.4954 | 9/13 |
| out | all | fm_masked | 30/136 | 0.5113 | 14/18 |
| out | all | fm_linked | 26/136 | 0.4922 | 10/18 |
| out | all | nll | 33/136 | 0.4816 | 10/11 |
| out | all | recent | 0/136 | 0.3069 | 0/34 |
| out | all | longest | 25/136 | 0.4750 | 18/27 |
| out | all | max_attention | 5/136 | 0.3477 | 3/32 |
| out | choice | c8 | 34/136 | 0.4799 | 0/0 |
| out | choice | c8_masked | 37/136 | 0.5186 | 13/10 |
| out | choice | c8_zero | 27/136 | 0.4697 | 9/16 |
| out | choice | fm_c8 | 27/136 | 0.4663 | 3/10 |
| out | choice | c8_linked | 30/136 | 0.4954 | 9/13 |
| out | choice | fm_masked | 30/136 | 0.5113 | 14/18 |
| out | choice | fm_linked | 26/136 | 0.4922 | 10/18 |
| out | choice | nll | 33/136 | 0.4816 | 10/11 |
| out | choice | recent | 0/136 | 0.3069 | 0/34 |
| out | choice | longest | 25/136 | 0.4750 | 18/27 |
| out | choice | max_attention | 5/136 | 0.3477 | 3/32 |
| out | induced | c8 | 4/21 | 0.4266 | 0/0 |
| out | induced | c8_masked | 4/21 | 0.4584 | 1/1 |
| out | induced | c8_zero | 4/21 | 0.4635 | 0/0 |
| out | induced | fm_c8 | 2/21 | 0.3925 | 0/2 |
| out | induced | c8_linked | 5/21 | 0.5032 | 1/0 |
| out | induced | fm_masked | 3/21 | 0.4671 | 2/3 |
| out | induced | fm_linked | 4/21 | 0.4897 | 1/1 |
| out | induced | nll | 3/21 | 0.3794 | 0/1 |
| out | induced | recent | 0/21 | 0.3010 | 0/4 |
| out | induced | longest | 1/21 | 0.3944 | 1/4 |
| out | induced | max_attention | 1/21 | 0.3389 | 0/3 |

Confidence intervals use matched family bootstrap, in percentage points.
Exploratory intervals are unadjusted for selection among arms.

| regime | arm | polluted | clean | both | recovered | clean harm | Δ vs Strict [95% CI] |
|---|---|---|---|---|---|---|---|
| in | vanilla | 84/136 | 91/136 | 70/136 | 0/21 | 0/136 | — |
| in | c8_base | 83/136 | 91/136 | 69/136 | 0/21 | 0/136 | +0.00 [-2.94, 2.94] |
| in | c8_turn_p10 | 86/136 | 91/136 | 74/136 | 4/21 | 0/136 | +1.10 [-1.10, 3.31] |
| in | c8_strict_tau15 | 84/136 | 90/136 | 76/136 | 6/21 | 2/136 | — |
| in | c8_masked_strict | 86/136 | 90/136 | 75/136 | 6/21 | 2/136 | +0.74 [-0.74, 2.21] |
| in | c8_linked_strict | 90/136 | 90/136 | 77/136 | 8/21 | 2/136 | +2.21 [0.37, 4.41] |
| in | c8_flip_only | 85/136 | 86/136 | 74/136 | 8/21 | 8/136 | -1.10 [-3.31, 1.10] |
| in | c8_surg_cap05_early | 86/136 | 92/136 | 76/136 | 6/21 | 0/136 | +1.47 [-0.74, 4.04] |
| in | c8_dual_strict | 84/136 | 90/136 | 76/136 | 6/21 | 2/136 | +0.00 [0.00, 0.00] |
| in | flow_first | 93/136 | 90/136 | 79/136 | 10/21 | 2/136 | +3.31 [1.10, 5.88] |
| in | flow_local | 94/136 | 90/136 | 79/136 | 10/21 | 2/136 | +3.68 [1.47, 6.25] |
| in | c8_local | 90/136 | 92/136 | 81/136 | 10/21 | 2/136 | +2.94 [0.74, 5.51] |
| in | joint_continuous | 92/136 | 90/136 | 80/136 | 12/21 | 2/136 | +2.94 [0.00, 6.25] |
| in | v3_local | 93/136 | 90/136 | 80/136 | 12/21 | 2/136 | +3.31 [0.37, 6.62] |
| in | c8_always_turn | 86/136 | 85/136 | 74/136 | 10/21 | 9/136 | -1.10 [-3.68, 1.47] |
| in | flow_matched_peak | 91/136 | 90/136 | 79/136 | 10/21 | 2/136 | +2.57 [0.74, 4.78] |
| in | flow_first_64 | 91/136 | 90/136 | 77/136 | 8/21 | 2/136 | +2.57 [0.74, 4.78] |
| in | joint_flip_only | 87/136 | 81/136 | 71/136 | 13/21 | 12/136 | -2.21 [-6.25, 1.84] |
| in | c8_masked_local | 89/136 | 90/136 | 78/136 | 10/21 | 2/136 | +1.84 [-0.37, 4.04] |
| in | joint_early | 92/136 | 91/136 | 80/136 | 12/21 | 1/136 | +3.31 [0.37, 6.62] |
| in | sham | 86/136 | 91/136 | 71/136 | 1/21 | 0/136 | +1.10 [-1.47, 4.04] |
| out | vanilla | 84/136 | 91/136 | 70/136 | 0/21 | 0/136 | — |
| out | c8_base | 85/136 | 91/136 | 70/136 | 0/21 | 0/136 | +0.37 [-1.47, 2.21] |
| out | c8_turn_p10 | 84/136 | 91/136 | 70/136 | 0/21 | 0/136 | +0.00 [-1.84, 1.84] |
| out | c8_strict_tau15 | 84/136 | 91/136 | 70/136 | 1/21 | 2/136 | — |
| out | c8_masked_strict | 83/136 | 90/136 | 70/136 | 1/21 | 2/136 | -0.74 [-1.84, 0.00] |
| out | c8_linked_strict | 85/136 | 89/136 | 70/136 | 1/21 | 2/136 | -0.37 [-1.47, 0.74] |
| out | c8_flip_only | 79/136 | 85/136 | 63/136 | 3/21 | 10/136 | -4.04 [-7.35, -1.10] |
| out | c8_surg_cap05_early | 83/136 | 94/136 | 71/136 | 1/21 | 0/136 | +0.74 [-1.10, 2.94] |
| out | c8_dual_strict | 84/136 | 91/136 | 70/136 | 1/21 | 2/136 | +0.00 [0.00, 0.00] |
| out | flow_first | 86/136 | 89/136 | 72/136 | 3/21 | 2/136 | +0.00 [-1.84, 1.84] |
| out | flow_local | 86/136 | 90/136 | 73/136 | 3/21 | 2/136 | +0.37 [-1.47, 2.21] |
| out | c8_local | 87/136 | 92/136 | 76/136 | 6/21 | 3/136 | +1.47 [-0.74, 3.68] |
| out | joint_continuous | 87/136 | 89/136 | 74/136 | 5/21 | 3/136 | +0.37 [-1.84, 2.57] |
| out | v3_local | 87/136 | 90/136 | 75/136 | 5/21 | 3/136 | +0.74 [-1.47, 2.94] |
| out | c8_always_turn | 79/136 | 85/136 | 63/136 | 4/21 | 10/136 | -4.04 [-7.35, -1.10] |
| out | flow_matched_peak | 85/136 | 89/136 | 72/136 | 3/21 | 2/136 | -0.37 [-2.21, 1.47] |
| out | flow_first_64 | 85/136 | 89/136 | 70/136 | 1/21 | 2/136 | -0.37 [-1.47, 0.74] |
| out | joint_flip_only | 73/136 | 77/136 | 57/136 | 8/21 | 17/136 | -9.19 [-13.97, -4.41] |
| out | c8_masked_local | 85/136 | 90/136 | 74/136 | 6/21 | 3/136 | +0.00 [-2.21, 2.21] |
| out | joint_early | 89/136 | 90/136 | 75/136 | 6/21 | 2/136 | +1.47 [-0.74, 3.68] |
| out | sham | 86/136 | 91/136 | 71/136 | 1/21 | 0/136 | +0.74 [-1.10, 2.94] |
