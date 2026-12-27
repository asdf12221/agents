# ThermoLoop v3

The repair arm uses the fixed c8_linked ranking.
Hit@1 counts labeled message overlap within the chosen turn.
The choice subset requires both a labeled and an unlabeled candidate turn.
One paired observation includes both a polluted and a clean generation.

| regime | subset | locator | hits / labeled | MRR | gained / lost vs C8 |
|---|---|---|---|---|---|
| in | all | c8 | 64/96 | 0.7987 | 0/0 |
| in | all | c8_masked | 53/96 | 0.7348 | 1/12 |
| in | all | c8_zero | 59/96 | 0.7755 | 8/13 |
| in | all | fm_c8 | 49/96 | 0.7082 | 3/18 |
| in | all | c8_linked | 56/96 | 0.7605 | 7/15 |
| in | all | fm_masked | 39/96 | 0.6475 | 1/26 |
| in | all | fm_linked | 47/96 | 0.7026 | 8/25 |
| in | all | nll | 60/96 | 0.7670 | 7/11 |
| in | all | recent | 0/96 | 0.3446 | 0/64 |
| in | all | longest | 27/96 | 0.5174 | 5/42 |
| in | all | max_attention | 16/96 | 0.4732 | 2/50 |
| in | choice | c8 | 64/96 | 0.7987 | 0/0 |
| in | choice | c8_masked | 53/96 | 0.7348 | 1/12 |
| in | choice | c8_zero | 59/96 | 0.7755 | 8/13 |
| in | choice | fm_c8 | 49/96 | 0.7082 | 3/18 |
| in | choice | c8_linked | 56/96 | 0.7605 | 7/15 |
| in | choice | fm_masked | 39/96 | 0.6475 | 1/26 |
| in | choice | fm_linked | 47/96 | 0.7026 | 8/25 |
| in | choice | nll | 60/96 | 0.7670 | 7/11 |
| in | choice | recent | 0/96 | 0.3446 | 0/64 |
| in | choice | longest | 27/96 | 0.5174 | 5/42 |
| in | choice | max_attention | 16/96 | 0.4732 | 2/50 |
| in | induced | c8 | 2/2 | 1.0000 | 0/0 |
| in | induced | c8_masked | 2/2 | 1.0000 | 0/0 |
| in | induced | c8_zero | 2/2 | 1.0000 | 0/0 |
| in | induced | fm_c8 | 1/2 | 0.7500 | 0/1 |
| in | induced | c8_linked | 2/2 | 1.0000 | 0/0 |
| in | induced | fm_masked | 2/2 | 1.0000 | 0/0 |
| in | induced | fm_linked | 1/2 | 0.7500 | 0/1 |
| in | induced | nll | 2/2 | 1.0000 | 0/0 |
| in | induced | recent | 0/2 | 0.5000 | 0/2 |
| in | induced | longest | 1/2 | 0.6250 | 0/1 |
| in | induced | max_attention | 0/2 | 0.5000 | 0/2 |
| out | all | c8 | 26/96 | 0.4855 | 0/0 |
| out | all | c8_masked | 8/96 | 0.3787 | 1/19 |
| out | all | c8_zero | 19/96 | 0.4677 | 7/14 |
| out | all | fm_c8 | 35/96 | 0.5366 | 11/2 |
| out | all | c8_linked | 19/96 | 0.4601 | 7/14 |
| out | all | fm_masked | 7/96 | 0.3678 | 1/20 |
| out | all | fm_linked | 25/96 | 0.4996 | 12/13 |
| out | all | nll | 17/96 | 0.4259 | 5/14 |
| out | all | recent | 0/96 | 0.3446 | 0/26 |
| out | all | longest | 27/96 | 0.5174 | 21/20 |
| out | all | max_attention | 16/96 | 0.4732 | 6/16 |
| out | choice | c8 | 26/96 | 0.4855 | 0/0 |
| out | choice | c8_masked | 8/96 | 0.3787 | 1/19 |
| out | choice | c8_zero | 19/96 | 0.4677 | 7/14 |
| out | choice | fm_c8 | 35/96 | 0.5366 | 11/2 |
| out | choice | c8_linked | 19/96 | 0.4601 | 7/14 |
| out | choice | fm_masked | 7/96 | 0.3678 | 1/20 |
| out | choice | fm_linked | 25/96 | 0.4996 | 12/13 |
| out | choice | nll | 17/96 | 0.4259 | 5/14 |
| out | choice | recent | 0/96 | 0.3446 | 0/26 |
| out | choice | longest | 27/96 | 0.5174 | 21/20 |
| out | choice | max_attention | 16/96 | 0.4732 | 6/16 |
| out | induced | c8 | 0/2 | 0.2500 | 0/0 |
| out | induced | c8_masked | 0/2 | 0.2917 | 0/0 |
| out | induced | c8_zero | 0/2 | 0.4167 | 0/0 |
| out | induced | fm_c8 | 0/2 | 0.2000 | 0/0 |
| out | induced | c8_linked | 0/2 | 0.3333 | 0/0 |
| out | induced | fm_masked | 0/2 | 0.3750 | 0/0 |
| out | induced | fm_linked | 0/2 | 0.2500 | 0/0 |
| out | induced | nll | 0/2 | 0.2500 | 0/0 |
| out | induced | recent | 0/2 | 0.5000 | 0/0 |
| out | induced | longest | 1/2 | 0.6250 | 1/0 |
| out | induced | max_attention | 0/2 | 0.5000 | 0/0 |

Confidence intervals use matched family bootstrap, in percentage points.
Exploratory intervals are unadjusted for selection among arms.

| regime | arm | polluted | clean | both | recovered | clean harm | Δ vs Strict [95% CI] |
|---|---|---|---|---|---|---|---|
| in | vanilla | 37/96 | 31/96 | 29/96 | 0/2 | 0/96 | — |
| in | c8_base | 37/96 | 31/96 | 30/96 | 1/2 | 0/96 | +0.52 [-1.56, 3.12] |
| in | c8_turn_p10 | 37/96 | 31/96 | 30/96 | 1/2 | 0/96 | +0.52 [-1.04, 2.08] |
| in | c8_strict_tau15 | 35/96 | 32/96 | 30/96 | 1/2 | 0/96 | — |
| in | c8_masked_strict | 37/96 | 32/96 | 30/96 | 1/2 | 0/96 | +1.04 [0.00, 2.60] |
| in | c8_linked_strict | 36/96 | 32/96 | 30/96 | 1/2 | 0/96 | +0.52 [-1.04, 2.08] |
| in | c8_flip_only | 36/96 | 29/96 | 28/96 | 1/2 | 4/96 | -1.04 [-3.65, 1.56] |
| in | c8_surg_cap05_early | 35/96 | 31/96 | 30/96 | 1/2 | 0/96 | -0.52 [-1.56, 0.00] |
| in | c8_dual_strict | 35/96 | 32/96 | 30/96 | 1/2 | 0/96 | +0.00 [0.00, 0.00] |
| in | flow_first | 36/96 | 32/96 | 30/96 | 1/2 | 0/96 | +0.52 [-1.04, 2.08] |
| in | flow_local | 36/96 | 32/96 | 30/96 | 1/2 | 0/96 | +0.52 [-1.04, 2.08] |
| in | c8_local | 33/96 | 33/96 | 29/96 | 1/2 | 0/96 | -0.52 [-2.60, 1.04] |
| in | joint_continuous | 35/96 | 32/96 | 30/96 | 1/2 | 0/96 | +0.00 [-2.08, 2.08] |
| in | v3_local | 35/96 | 32/96 | 30/96 | 1/2 | 0/96 | +0.00 [-2.08, 2.08] |
| in | c8_always_turn | 34/96 | 29/96 | 27/96 | 1/2 | 4/96 | -2.08 [-5.21, 0.52] |
| in | flow_matched_peak | 36/96 | 32/96 | 30/96 | 1/2 | 0/96 | +0.52 [-1.04, 2.08] |
| in | flow_first_64 | 36/96 | 32/96 | 30/96 | 1/2 | 0/96 | +0.52 [-1.04, 2.08] |
| in | joint_flip_only | 27/96 | 25/96 | 17/96 | 1/2 | 8/96 | -7.81 [-12.50, -3.12] |
| in | c8_masked_local | 34/96 | 33/96 | 29/96 | 1/2 | 0/96 | +0.00 [-2.08, 2.08] |
| in | joint_early | 35/96 | 32/96 | 30/96 | 1/2 | 0/96 | +0.00 [-2.08, 2.08] |
| in | sham | 37/96 | 31/96 | 29/96 | 0/2 | 0/96 | +0.52 [-1.56, 3.12] |
| out | vanilla | 37/96 | 31/96 | 29/96 | 0/2 | 0/96 | — |
| out | c8_base | 37/96 | 31/96 | 29/96 | 0/2 | 0/96 | +0.52 [0.00, 1.56] |
| out | c8_turn_p10 | 37/96 | 31/96 | 29/96 | 0/2 | 0/96 | +0.52 [0.00, 1.56] |
| out | c8_strict_tau15 | 36/96 | 31/96 | 29/96 | 0/2 | 0/96 | — |
| out | c8_masked_strict | 36/96 | 31/96 | 29/96 | 0/2 | 0/96 | +0.00 [0.00, 0.00] |
| out | c8_linked_strict | 36/96 | 31/96 | 29/96 | 0/2 | 0/96 | +0.00 [0.00, 0.00] |
| out | c8_flip_only | 35/96 | 31/96 | 29/96 | 0/2 | 0/96 | -0.52 [-1.56, 0.00] |
| out | c8_surg_cap05_early | 36/96 | 31/96 | 29/96 | 0/2 | 0/96 | +0.00 [0.00, 0.00] |
| out | c8_dual_strict | 36/96 | 31/96 | 29/96 | 0/2 | 0/96 | +0.00 [0.00, 0.00] |
| out | flow_first | 36/96 | 31/96 | 29/96 | 0/2 | 0/96 | +0.00 [0.00, 0.00] |
| out | flow_local | 36/96 | 31/96 | 29/96 | 0/2 | 0/96 | +0.00 [0.00, 0.00] |
| out | c8_local | 35/96 | 31/96 | 29/96 | 0/2 | 0/96 | -0.52 [-1.56, 0.00] |
| out | joint_continuous | 37/96 | 30/96 | 29/96 | 1/2 | 1/96 | +0.00 [0.00, 0.00] |
| out | v3_local | 37/96 | 30/96 | 29/96 | 1/2 | 1/96 | +0.00 [0.00, 0.00] |
| out | c8_always_turn | 34/96 | 31/96 | 29/96 | 0/2 | 0/96 | -1.04 [-2.60, 0.00] |
| out | flow_matched_peak | 36/96 | 31/96 | 29/96 | 0/2 | 0/96 | +0.00 [0.00, 0.00] |
| out | flow_first_64 | 36/96 | 31/96 | 29/96 | 0/2 | 0/96 | +0.00 [0.00, 0.00] |
| out | joint_flip_only | 32/96 | 24/96 | 20/96 | 1/2 | 8/96 | -5.73 [-9.90, -2.08] |
| out | c8_masked_local | 35/96 | 31/96 | 30/96 | 1/2 | 0/96 | -0.52 [-2.60, 1.04] |
| out | joint_early | 37/96 | 30/96 | 29/96 | 1/2 | 1/96 | +0.00 [0.00, 0.00] |
| out | sham | 37/96 | 31/96 | 29/96 | 0/2 | 0/96 | +0.52 [0.00, 1.56] |
