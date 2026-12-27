# ThermoLoop v3

The repair arm uses the fixed c8_linked ranking.
Hit@1 counts labeled message overlap within the chosen turn.
The choice subset requires both a labeled and an unlabeled candidate turn.
One paired observation includes both a polluted and a clean generation.

| regime | subset | locator | hits / labeled | MRR | gained / lost vs C8 |
|---|---|---|---|---|---|
| in | all | c8 | 86/136 | 0.7869 | 0/0 |
| in | all | c8_masked | 69/136 | 0.7233 | 5/22 |
| in | all | c8_zero | 72/136 | 0.7256 | 9/23 |
| in | all | fm_c8 | 65/136 | 0.6883 | 8/29 |
| in | all | c8_linked | 79/136 | 0.7631 | 10/17 |
| in | all | fm_masked | 53/136 | 0.6250 | 7/40 |
| in | all | fm_linked | 82/136 | 0.7641 | 26/30 |
| in | all | nll | 72/136 | 0.7217 | 9/23 |
| in | all | recent | 0/136 | 0.3069 | 0/86 |
| in | all | longest | 27/136 | 0.4843 | 9/68 |
| in | all | max_attention | 23/136 | 0.4583 | 5/68 |
| in | choice | c8 | 86/136 | 0.7869 | 0/0 |
| in | choice | c8_masked | 69/136 | 0.7233 | 5/22 |
| in | choice | c8_zero | 72/136 | 0.7256 | 9/23 |
| in | choice | fm_c8 | 65/136 | 0.6883 | 8/29 |
| in | choice | c8_linked | 79/136 | 0.7631 | 10/17 |
| in | choice | fm_masked | 53/136 | 0.6250 | 7/40 |
| in | choice | fm_linked | 82/136 | 0.7641 | 26/30 |
| in | choice | nll | 72/136 | 0.7217 | 9/23 |
| in | choice | recent | 0/136 | 0.3069 | 0/86 |
| in | choice | longest | 27/136 | 0.4843 | 9/68 |
| in | choice | max_attention | 23/136 | 0.4583 | 5/68 |
| in | induced | c8 | 1/1 | 1.0000 | 0/0 |
| in | induced | c8_masked | 1/1 | 1.0000 | 0/0 |
| in | induced | c8_zero | 1/1 | 1.0000 | 0/0 |
| in | induced | fm_c8 | 0/1 | 0.3333 | 0/1 |
| in | induced | c8_linked | 1/1 | 1.0000 | 0/0 |
| in | induced | fm_masked | 0/1 | 0.5000 | 0/1 |
| in | induced | fm_linked | 1/1 | 1.0000 | 0/0 |
| in | induced | nll | 1/1 | 1.0000 | 0/0 |
| in | induced | recent | 0/1 | 0.1667 | 0/1 |
| in | induced | longest | 0/1 | 0.2500 | 0/1 |
| in | induced | max_attention | 0/1 | 0.1250 | 0/1 |
| out | all | c8 | 41/136 | 0.5070 | 0/0 |
| out | all | c8_masked | 17/136 | 0.3932 | 0/24 |
| out | all | c8_zero | 35/136 | 0.4875 | 7/13 |
| out | all | fm_c8 | 56/136 | 0.5851 | 19/4 |
| out | all | c8_linked | 31/136 | 0.4777 | 6/16 |
| out | all | fm_masked | 19/136 | 0.4065 | 1/23 |
| out | all | fm_linked | 36/136 | 0.5076 | 9/14 |
| out | all | nll | 26/136 | 0.4423 | 8/23 |
| out | all | recent | 0/136 | 0.3069 | 0/41 |
| out | all | longest | 27/136 | 0.4843 | 17/31 |
| out | all | max_attention | 23/136 | 0.4583 | 10/28 |
| out | choice | c8 | 41/136 | 0.5070 | 0/0 |
| out | choice | c8_masked | 17/136 | 0.3932 | 0/24 |
| out | choice | c8_zero | 35/136 | 0.4875 | 7/13 |
| out | choice | fm_c8 | 56/136 | 0.5851 | 19/4 |
| out | choice | c8_linked | 31/136 | 0.4777 | 6/16 |
| out | choice | fm_masked | 19/136 | 0.4065 | 1/23 |
| out | choice | fm_linked | 36/136 | 0.5076 | 9/14 |
| out | choice | nll | 26/136 | 0.4423 | 8/23 |
| out | choice | recent | 0/136 | 0.3069 | 0/41 |
| out | choice | longest | 27/136 | 0.4843 | 17/31 |
| out | choice | max_attention | 23/136 | 0.4583 | 10/28 |
| out | induced | c8 | 0/1 | 0.1667 | 0/0 |
| out | induced | c8_masked | 0/1 | 0.1667 | 0/0 |
| out | induced | c8_zero | 0/1 | 0.2500 | 0/0 |
| out | induced | fm_c8 | 0/1 | 0.2000 | 0/0 |
| out | induced | c8_linked | 0/1 | 0.2000 | 0/0 |
| out | induced | fm_masked | 0/1 | 0.1429 | 0/0 |
| out | induced | fm_linked | 0/1 | 0.2500 | 0/0 |
| out | induced | nll | 0/1 | 0.3333 | 0/0 |
| out | induced | recent | 0/1 | 0.1667 | 0/0 |
| out | induced | longest | 0/1 | 0.2500 | 0/0 |
| out | induced | max_attention | 0/1 | 0.1250 | 0/0 |

Confidence intervals use matched family bootstrap, in percentage points.
Exploratory intervals are unadjusted for selection among arms.

| regime | arm | polluted | clean | both | recovered | clean harm | Δ vs Strict [95% CI] |
|---|---|---|---|---|---|---|---|
| in | vanilla | 44/136 | 40/136 | 39/136 | 0/1 | 0/136 | — |
| in | c8_base | 44/136 | 41/136 | 39/136 | 0/1 | 0/136 | +1.47 [0.00, 3.31] |
| in | c8_turn_p10 | 44/136 | 41/136 | 39/136 | 0/1 | 0/136 | +1.47 [0.00, 3.31] |
| in | c8_strict_tau15 | 41/136 | 40/136 | 39/136 | 0/1 | 0/136 | — |
| in | c8_masked_strict | 42/136 | 40/136 | 40/136 | 1/1 | 0/136 | +0.37 [0.00, 1.10] |
| in | c8_linked_strict | 42/136 | 40/136 | 40/136 | 1/1 | 0/136 | +0.37 [-0.74, 1.47] |
| in | c8_flip_only | 41/136 | 37/136 | 36/136 | 0/1 | 3/136 | -1.10 [-2.57, 0.00] |
| in | c8_surg_cap05_early | 39/136 | 40/136 | 39/136 | 0/1 | 0/136 | -0.74 [-1.84, 0.00] |
| in | c8_dual_strict | 41/136 | 40/136 | 39/136 | 0/1 | 0/136 | +0.00 [0.00, 0.00] |
| in | flow_first | 43/136 | 40/136 | 40/136 | 1/1 | 0/136 | +0.74 [-0.74, 2.21] |
| in | flow_local | 43/136 | 40/136 | 39/136 | 0/1 | 0/136 | +0.74 [-0.74, 2.21] |
| in | c8_local | 44/136 | 39/136 | 38/136 | 0/1 | 2/136 | +0.74 [-1.10, 2.94] |
| in | joint_continuous | 44/136 | 40/136 | 39/136 | 1/1 | 1/136 | +1.10 [-0.37, 2.94] |
| in | v3_local | 44/136 | 40/136 | 38/136 | 0/1 | 1/136 | +1.10 [-0.37, 2.94] |
| in | c8_always_turn | 41/136 | 38/136 | 36/136 | 0/1 | 3/136 | -0.74 [-2.21, 0.74] |
| in | flow_matched_peak | 43/136 | 41/136 | 41/136 | 1/1 | 0/136 | +1.10 [-0.37, 3.31] |
| in | flow_first_64 | 43/136 | 40/136 | 40/136 | 1/1 | 0/136 | +0.74 [-0.74, 2.21] |
| in | joint_flip_only | 40/136 | 35/136 | 33/136 | 1/1 | 7/136 | -2.21 [-5.51, 1.10] |
| in | c8_masked_local | 44/136 | 40/136 | 39/136 | 0/1 | 1/136 | +1.10 [-0.37, 3.31] |
| in | joint_early | 42/136 | 40/136 | 38/136 | 0/1 | 1/136 | +0.37 [-1.10, 2.21] |
| in | sham | 44/136 | 40/136 | 39/136 | 0/1 | 0/136 | +1.10 [-0.37, 2.94] |
| out | vanilla | 44/136 | 40/136 | 39/136 | 0/1 | 0/136 | — |
| out | c8_base | 44/136 | 41/136 | 39/136 | 0/1 | 0/136 | +0.74 [-0.74, 2.21] |
| out | c8_turn_p10 | 44/136 | 41/136 | 39/136 | 0/1 | 0/136 | +0.74 [-0.74, 2.21] |
| out | c8_strict_tau15 | 43/136 | 40/136 | 39/136 | 0/1 | 0/136 | — |
| out | c8_masked_strict | 44/136 | 39/136 | 38/136 | 0/1 | 1/136 | +0.00 [-1.47, 1.47] |
| out | c8_linked_strict | 45/136 | 40/136 | 39/136 | 0/1 | 0/136 | +0.74 [0.00, 1.84] |
| out | c8_flip_only | 43/136 | 40/136 | 39/136 | 0/1 | 0/136 | +0.00 [-1.10, 1.10] |
| out | c8_surg_cap05_early | 42/136 | 40/136 | 39/136 | 0/1 | 0/136 | -0.37 [-1.10, 0.00] |
| out | c8_dual_strict | 43/136 | 40/136 | 39/136 | 0/1 | 0/136 | +0.00 [0.00, 0.00] |
| out | flow_first | 45/136 | 40/136 | 39/136 | 0/1 | 0/136 | +0.74 [0.00, 1.84] |
| out | flow_local | 46/136 | 40/136 | 39/136 | 0/1 | 0/136 | +1.10 [0.00, 2.57] |
| out | c8_local | 48/136 | 38/136 | 37/136 | 0/1 | 2/136 | +1.10 [-0.74, 2.94] |
| out | joint_continuous | 45/136 | 38/136 | 36/136 | 0/1 | 3/136 | +0.00 [-1.84, 1.84] |
| out | v3_local | 46/136 | 38/136 | 36/136 | 0/1 | 3/136 | +0.37 [-1.47, 2.21] |
| out | c8_always_turn | 43/136 | 41/136 | 39/136 | 0/1 | 0/136 | +0.37 [-0.74, 1.84] |
| out | flow_matched_peak | 45/136 | 41/136 | 39/136 | 0/1 | 0/136 | +1.10 [0.00, 2.57] |
| out | flow_first_64 | 45/136 | 40/136 | 39/136 | 0/1 | 0/136 | +0.74 [0.00, 1.84] |
| out | joint_flip_only | 45/136 | 29/136 | 26/136 | 0/1 | 14/136 | -3.31 [-6.99, 0.00] |
| out | c8_masked_local | 46/136 | 38/136 | 37/136 | 0/1 | 2/136 | +0.37 [-1.10, 2.21] |
| out | joint_early | 44/136 | 38/136 | 36/136 | 0/1 | 3/136 | -0.37 [-2.21, 1.47] |
| out | sham | 44/136 | 40/136 | 39/136 | 0/1 | 0/136 | +0.37 [-0.74, 1.84] |
