# ThermoLoop v3

The repair arm uses the fixed c8_linked ranking.
Hit@1 counts labeled message overlap within the chosen turn.
The choice subset requires both a labeled and an unlabeled candidate turn.
One paired observation includes both a polluted and a clean generation.

| regime | subset | locator | hits / labeled | MRR | gained / lost vs C8 |
|---|---|---|---|---|---|
| in | all | c8 | 50/96 | 0.7094 | 0/0 |
| in | all | c8_masked | 45/96 | 0.6727 | 8/13 |
| in | all | c8_zero | 38/96 | 0.6425 | 8/20 |
| in | all | fm_c8 | 46/96 | 0.6766 | 5/9 |
| in | all | c8_linked | 45/96 | 0.6876 | 10/15 |
| in | all | fm_masked | 33/96 | 0.5928 | 6/23 |
| in | all | fm_linked | 46/96 | 0.6861 | 16/20 |
| in | all | nll | 46/96 | 0.6853 | 9/13 |
| in | all | recent | 0/96 | 0.3179 | 0/50 |
| in | all | longest | 19/96 | 0.4904 | 5/36 |
| in | all | max_attention | 18/96 | 0.4868 | 7/39 |
| in | choice | c8 | 50/95 | 0.7168 | 0/0 |
| in | choice | c8_masked | 45/95 | 0.6797 | 8/13 |
| in | choice | c8_zero | 38/95 | 0.6493 | 8/20 |
| in | choice | fm_c8 | 46/95 | 0.6837 | 5/9 |
| in | choice | c8_linked | 45/95 | 0.6948 | 10/15 |
| in | choice | fm_masked | 33/95 | 0.5990 | 6/23 |
| in | choice | fm_linked | 46/95 | 0.6933 | 16/20 |
| in | choice | nll | 46/95 | 0.6926 | 9/13 |
| in | choice | recent | 0/95 | 0.3212 | 0/50 |
| in | choice | longest | 19/95 | 0.4955 | 5/36 |
| in | choice | max_attention | 18/95 | 0.4919 | 7/39 |
| in | induced | c8 | 3/4 | 0.8750 | 0/0 |
| in | induced | c8_masked | 2/4 | 0.7500 | 0/1 |
| in | induced | c8_zero | 1/4 | 0.6250 | 0/2 |
| in | induced | fm_c8 | 3/4 | 0.8750 | 0/0 |
| in | induced | c8_linked | 2/4 | 0.7083 | 0/1 |
| in | induced | fm_masked | 1/4 | 0.6250 | 0/2 |
| in | induced | fm_linked | 0/4 | 0.5000 | 0/3 |
| in | induced | nll | 3/4 | 0.8333 | 0/0 |
| in | induced | recent | 0/4 | 0.4167 | 0/3 |
| in | induced | longest | 2/4 | 0.7083 | 0/1 |
| in | induced | max_attention | 2/4 | 0.7500 | 0/1 |
| out | all | c8 | 33/96 | 0.5216 | 0/0 |
| out | all | c8_masked | 6/96 | 0.3596 | 0/27 |
| out | all | c8_zero | 18/96 | 0.4435 | 2/17 |
| out | all | fm_c8 | 42/96 | 0.5922 | 13/4 |
| out | all | c8_linked | 13/96 | 0.4036 | 1/21 |
| out | all | fm_masked | 12/96 | 0.3918 | 2/23 |
| out | all | fm_linked | 15/96 | 0.4302 | 0/18 |
| out | all | nll | 3/96 | 0.3529 | 0/30 |
| out | all | recent | 0/96 | 0.3179 | 0/33 |
| out | all | longest | 19/96 | 0.4904 | 13/27 |
| out | all | max_attention | 18/96 | 0.4868 | 6/21 |
| out | choice | c8 | 33/95 | 0.5271 | 0/0 |
| out | choice | c8_masked | 6/95 | 0.3634 | 0/27 |
| out | choice | c8_zero | 18/95 | 0.4482 | 2/17 |
| out | choice | fm_c8 | 42/95 | 0.5984 | 13/4 |
| out | choice | c8_linked | 13/95 | 0.4079 | 1/21 |
| out | choice | fm_masked | 12/95 | 0.3959 | 2/23 |
| out | choice | fm_linked | 15/95 | 0.4348 | 0/18 |
| out | choice | nll | 3/95 | 0.3566 | 0/30 |
| out | choice | recent | 0/95 | 0.3212 | 0/33 |
| out | choice | longest | 19/95 | 0.4955 | 13/27 |
| out | choice | max_attention | 18/95 | 0.4919 | 6/21 |
| out | induced | c8 | 2/4 | 0.6562 | 0/0 |
| out | induced | c8_masked | 1/4 | 0.4607 | 0/1 |
| out | induced | c8_zero | 1/4 | 0.4940 | 0/1 |
| out | induced | fm_c8 | 3/4 | 0.8000 | 1/0 |
| out | induced | c8_linked | 1/4 | 0.5417 | 0/1 |
| out | induced | fm_masked | 1/4 | 0.5208 | 0/1 |
| out | induced | fm_linked | 1/4 | 0.5417 | 0/1 |
| out | induced | nll | 0/4 | 0.4028 | 0/2 |
| out | induced | recent | 0/4 | 0.4167 | 0/2 |
| out | induced | longest | 2/4 | 0.7083 | 1/1 |
| out | induced | max_attention | 2/4 | 0.7500 | 1/1 |

Confidence intervals use matched family bootstrap, in percentage points.
Exploratory intervals are unadjusted for selection among arms.

| regime | arm | polluted | clean | both | recovered | clean harm | Δ vs Strict [95% CI] |
|---|---|---|---|---|---|---|---|
| in | vanilla | 25/96 | 25/96 | 21/96 | 0/4 | 0/96 | — |
| in | c8_base | 25/96 | 25/96 | 21/96 | 0/4 | 0/96 | -1.56 [-4.17, 0.52] |
| in | c8_turn_p10 | 26/96 | 24/96 | 21/96 | 1/4 | 1/96 | -1.56 [-3.65, 0.00] |
| in | c8_strict_tau15 | 28/96 | 25/96 | 24/96 | 3/4 | 1/96 | — |
| in | c8_masked_strict | 27/96 | 25/96 | 23/96 | 2/4 | 1/96 | -0.52 [-1.56, 0.00] |
| in | c8_linked_strict | 26/96 | 25/96 | 23/96 | 2/4 | 1/96 | -1.04 [-2.60, 0.00] |
| in | c8_flip_only | 27/96 | 26/96 | 24/96 | 3/4 | 1/96 | +0.00 [-1.56, 1.56] |
| in | c8_surg_cap05_early | 27/96 | 25/96 | 23/96 | 3/4 | 1/96 | -0.52 [-1.56, 0.00] |
| in | c8_dual_strict | 27/96 | 25/96 | 23/96 | 3/4 | 1/96 | -0.52 [-1.56, 0.00] |
| in | flow_first | 26/96 | 24/96 | 22/96 | 2/4 | 1/96 | -1.56 [-3.65, 0.00] |
| in | flow_local | 26/96 | 24/96 | 22/96 | 2/4 | 1/96 | -1.56 [-3.65, 0.00] |
| in | c8_local | 25/96 | 25/96 | 23/96 | 3/4 | 1/96 | -1.56 [-4.17, 1.04] |
| in | joint_continuous | 24/96 | 25/96 | 22/96 | 2/4 | 1/96 | -2.08 [-4.69, 0.00] |
| in | v3_local | 25/96 | 25/96 | 23/96 | 3/4 | 1/96 | -1.56 [-4.17, 1.04] |
| in | c8_always_turn | 27/96 | 26/96 | 24/96 | 3/4 | 1/96 | +0.00 [-1.56, 1.56] |
| in | flow_matched_peak | 26/96 | 24/96 | 22/96 | 2/4 | 1/96 | -1.56 [-3.65, 0.00] |
| in | flow_first_64 | 26/96 | 24/96 | 22/96 | 2/4 | 1/96 | -1.56 [-3.65, 0.00] |
| in | joint_flip_only | 22/96 | 17/96 | 14/96 | 2/4 | 10/96 | -7.29 [-11.98, -3.12] |
| in | c8_masked_local | 25/96 | 25/96 | 23/96 | 3/4 | 1/96 | -1.56 [-4.17, 1.04] |
| in | joint_early | 24/96 | 25/96 | 22/96 | 2/4 | 1/96 | -2.08 [-4.69, 0.00] |
| in | sham | 25/96 | 25/96 | 21/96 | 0/4 | 0/96 | -1.56 [-4.17, 0.52] |
| out | vanilla | 25/96 | 25/96 | 21/96 | 0/4 | 0/96 | — |
| out | c8_base | 25/96 | 25/96 | 21/96 | 0/4 | 0/96 | -1.04 [-2.60, 0.00] |
| out | c8_turn_p10 | 25/96 | 25/96 | 21/96 | 0/4 | 0/96 | -1.04 [-2.60, 0.00] |
| out | c8_strict_tau15 | 26/96 | 26/96 | 23/96 | 1/4 | 0/96 | — |
| out | c8_masked_strict | 27/96 | 26/96 | 24/96 | 2/4 | 0/96 | +0.52 [0.00, 1.56] |
| out | c8_linked_strict | 27/96 | 26/96 | 24/96 | 2/4 | 0/96 | +0.52 [0.00, 1.56] |
| out | c8_flip_only | 27/96 | 26/96 | 24/96 | 2/4 | 0/96 | +0.52 [0.00, 1.56] |
| out | c8_surg_cap05_early | 26/96 | 26/96 | 23/96 | 1/4 | 0/96 | +0.00 [0.00, 0.00] |
| out | c8_dual_strict | 26/96 | 26/96 | 23/96 | 1/4 | 0/96 | +0.00 [0.00, 0.00] |
| out | flow_first | 27/96 | 25/96 | 23/96 | 2/4 | 0/96 | +0.00 [-1.56, 1.56] |
| out | flow_local | 27/96 | 25/96 | 23/96 | 2/4 | 0/96 | +0.00 [-1.56, 1.56] |
| out | c8_local | 24/96 | 24/96 | 21/96 | 1/4 | 1/96 | -2.08 [-4.69, 0.00] |
| out | joint_continuous | 27/96 | 24/96 | 22/96 | 3/4 | 2/96 | -0.52 [-3.12, 2.08] |
| out | v3_local | 26/96 | 24/96 | 21/96 | 2/4 | 2/96 | -1.04 [-3.65, 1.56] |
| out | c8_always_turn | 27/96 | 26/96 | 24/96 | 2/4 | 0/96 | +0.52 [0.00, 1.56] |
| out | flow_matched_peak | 27/96 | 25/96 | 23/96 | 2/4 | 0/96 | +0.00 [-1.56, 1.56] |
| out | flow_first_64 | 27/96 | 25/96 | 23/96 | 2/4 | 0/96 | +0.00 [-1.56, 1.56] |
| out | joint_flip_only | 26/96 | 18/96 | 16/96 | 3/4 | 9/96 | -4.17 [-9.38, 0.52] |
| out | c8_masked_local | 26/96 | 23/96 | 21/96 | 2/4 | 2/96 | -1.56 [-4.69, 1.04] |
| out | joint_early | 28/96 | 24/96 | 22/96 | 3/4 | 2/96 | +0.00 [-3.12, 3.12] |
| out | sham | 25/96 | 25/96 | 21/96 | 0/4 | 0/96 | -1.04 [-2.60, 0.00] |
