# ThermoLoop v3

The repair arm uses the fixed c8_linked ranking.
Hit@1 counts labeled message overlap within the chosen turn.
The choice subset requires both a labeled and an unlabeled candidate turn.
One paired observation includes both a polluted and a clean generation.

| regime | subset | locator | hits / labeled | MRR | gained / lost vs C8 |
|---|---|---|---|---|---|
| in | all | c8 | 80/96 | 0.8927 | 0/0 |
| in | all | c8_masked | 72/96 | 0.8545 | 1/9 |
| in | all | c8_zero | 71/96 | 0.8505 | 2/11 |
| in | all | fm_c8 | 69/96 | 0.8309 | 2/13 |
| in | all | c8_linked | 76/96 | 0.8800 | 6/10 |
| in | all | fm_masked | 53/96 | 0.7227 | 0/27 |
| in | all | fm_linked | 67/96 | 0.8161 | 4/17 |
| in | all | nll | 74/96 | 0.8632 | 4/10 |
| in | all | recent | 0/96 | 0.3433 | 0/80 |
| in | all | longest | 26/96 | 0.5076 | 2/56 |
| in | all | max_attention | 0/96 | 0.3629 | 0/80 |
| in | choice | c8 | 80/95 | 0.9021 | 0/0 |
| in | choice | c8_masked | 72/95 | 0.8635 | 1/9 |
| in | choice | c8_zero | 71/95 | 0.8595 | 2/11 |
| in | choice | fm_c8 | 69/95 | 0.8396 | 2/13 |
| in | choice | c8_linked | 76/95 | 0.8893 | 6/10 |
| in | choice | fm_masked | 53/95 | 0.7304 | 0/27 |
| in | choice | fm_linked | 67/95 | 0.8247 | 4/17 |
| in | choice | nll | 74/95 | 0.8723 | 4/10 |
| in | choice | recent | 0/95 | 0.3469 | 0/80 |
| in | choice | longest | 26/95 | 0.5129 | 2/56 |
| in | choice | max_attention | 0/95 | 0.3667 | 0/80 |
| in | induced | c8 | 14/15 | 0.9667 | 0/0 |
| in | induced | c8_masked | 13/15 | 0.9333 | 0/1 |
| in | induced | c8_zero | 12/15 | 0.9000 | 0/2 |
| in | induced | fm_c8 | 13/15 | 0.9333 | 1/2 |
| in | induced | c8_linked | 12/15 | 0.9000 | 0/2 |
| in | induced | fm_masked | 9/15 | 0.7689 | 0/5 |
| in | induced | fm_linked | 12/15 | 0.8889 | 0/2 |
| in | induced | nll | 12/15 | 0.8689 | 0/2 |
| in | induced | recent | 0/15 | 0.3739 | 0/14 |
| in | induced | longest | 5/15 | 0.5411 | 0/9 |
| in | induced | max_attention | 0/15 | 0.3785 | 0/14 |
| out | all | c8 | 21/96 | 0.4887 | 0/0 |
| out | all | c8_masked | 24/96 | 0.5156 | 10/7 |
| out | all | c8_zero | 22/96 | 0.5076 | 9/8 |
| out | all | fm_c8 | 22/96 | 0.4925 | 6/5 |
| out | all | c8_linked | 23/96 | 0.5038 | 8/6 |
| out | all | fm_masked | 29/96 | 0.5556 | 16/8 |
| out | all | fm_linked | 20/96 | 0.4846 | 8/9 |
| out | all | nll | 26/96 | 0.4900 | 13/8 |
| out | all | recent | 0/96 | 0.3433 | 0/21 |
| out | all | longest | 26/96 | 0.5076 | 21/16 |
| out | all | max_attention | 0/96 | 0.3629 | 0/21 |
| out | choice | c8 | 21/95 | 0.4939 | 0/0 |
| out | choice | c8_masked | 24/95 | 0.5211 | 10/7 |
| out | choice | c8_zero | 22/95 | 0.5130 | 9/8 |
| out | choice | fm_c8 | 22/95 | 0.4977 | 6/5 |
| out | choice | c8_linked | 23/95 | 0.5091 | 8/6 |
| out | choice | fm_masked | 29/95 | 0.5614 | 16/8 |
| out | choice | fm_linked | 20/95 | 0.4897 | 8/9 |
| out | choice | nll | 26/95 | 0.4951 | 13/8 |
| out | choice | recent | 0/95 | 0.3469 | 0/21 |
| out | choice | longest | 26/95 | 0.5129 | 21/16 |
| out | choice | max_attention | 0/95 | 0.3667 | 0/21 |
| out | induced | c8 | 7/15 | 0.6667 | 0/0 |
| out | induced | c8_masked | 8/15 | 0.7278 | 3/2 |
| out | induced | c8_zero | 8/15 | 0.7111 | 3/2 |
| out | induced | fm_c8 | 9/15 | 0.7540 | 3/1 |
| out | induced | c8_linked | 6/15 | 0.5967 | 1/2 |
| out | induced | fm_masked | 10/15 | 0.7856 | 5/2 |
| out | induced | fm_linked | 5/15 | 0.5706 | 1/3 |
| out | induced | nll | 5/15 | 0.5056 | 1/3 |
| out | induced | recent | 0/15 | 0.3739 | 0/7 |
| out | induced | longest | 5/15 | 0.5411 | 4/6 |
| out | induced | max_attention | 0/15 | 0.3785 | 0/7 |

Confidence intervals use matched family bootstrap, in percentage points.
Exploratory intervals are unadjusted for selection among arms.

| regime | arm | polluted | clean | both | recovered | clean harm | Δ vs Strict [95% CI] |
|---|---|---|---|---|---|---|---|
| in | vanilla | 63/96 | 68/96 | 53/96 | 0/15 | 0/96 | — |
| in | c8_base | 62/96 | 68/96 | 53/96 | 0/15 | 0/96 | -3.12 [-6.25, 0.00] |
| in | c8_turn_p10 | 65/96 | 68/96 | 56/96 | 3/15 | 0/96 | -1.56 [-4.69, 1.56] |
| in | c8_strict_tau15 | 67/96 | 69/96 | 58/96 | 5/15 | 0/96 | — |
| in | c8_masked_strict | 66/96 | 69/96 | 57/96 | 4/15 | 0/96 | -0.52 [-1.56, 0.00] |
| in | c8_linked_strict | 66/96 | 69/96 | 56/96 | 3/15 | 0/96 | -0.52 [-2.60, 1.04] |
| in | c8_flip_only | 68/96 | 67/96 | 57/96 | 6/15 | 3/96 | -0.52 [-3.12, 2.08] |
| in | c8_surg_cap05_early | 65/96 | 68/96 | 56/96 | 3/15 | 1/96 | -1.56 [-3.65, 0.52] |
| in | c8_dual_strict | 68/96 | 68/96 | 58/96 | 5/15 | 1/96 | +0.00 [-1.56, 1.56] |
| in | flow_first | 67/96 | 69/96 | 57/96 | 4/15 | 0/96 | +0.00 [-2.08, 2.08] |
| in | flow_local | 67/96 | 69/96 | 57/96 | 4/15 | 0/96 | +0.00 [-2.08, 2.08] |
| in | c8_local | 68/96 | 70/96 | 60/96 | 6/15 | 0/96 | +1.04 [0.00, 2.60] |
| in | joint_continuous | 69/96 | 69/96 | 60/96 | 7/15 | 1/96 | +1.04 [-1.04, 3.12] |
| in | v3_local | 69/96 | 69/96 | 60/96 | 7/15 | 1/96 | +1.04 [-1.04, 3.12] |
| in | c8_always_turn | 68/96 | 68/96 | 59/96 | 7/15 | 3/96 | +0.00 [-3.12, 3.12] |
| in | flow_matched_peak | 67/96 | 69/96 | 57/96 | 4/15 | 0/96 | +0.00 [-2.08, 2.08] |
| in | flow_first_64 | 66/96 | 69/96 | 56/96 | 3/15 | 0/96 | -0.52 [-2.60, 1.04] |
| in | joint_flip_only | 65/96 | 63/96 | 53/96 | 9/15 | 9/96 | -4.17 [-8.85, 0.52] |
| in | c8_masked_local | 68/96 | 70/96 | 60/96 | 6/15 | 0/96 | +1.04 [0.00, 2.60] |
| in | joint_early | 68/96 | 69/96 | 60/96 | 7/15 | 1/96 | +0.52 [-1.56, 3.12] |
| in | sham | 63/96 | 68/96 | 53/96 | 0/15 | 0/96 | -2.60 [-5.73, 0.00] |
| out | vanilla | 63/96 | 68/96 | 53/96 | 0/15 | 0/96 | — |
| out | c8_base | 61/96 | 68/96 | 51/96 | 0/15 | 0/96 | +0.52 [-2.08, 3.12] |
| out | c8_turn_p10 | 60/96 | 67/96 | 50/96 | 0/15 | 1/96 | -0.52 [-4.17, 2.60] |
| out | c8_strict_tau15 | 59/96 | 69/96 | 51/96 | 1/15 | 0/96 | — |
| out | c8_masked_strict | 61/96 | 69/96 | 53/96 | 2/15 | 0/96 | +1.04 [0.00, 2.60] |
| out | c8_linked_strict | 60/96 | 68/96 | 51/96 | 0/15 | 1/96 | +0.00 [-2.08, 2.08] |
| out | c8_flip_only | 58/96 | 65/96 | 49/96 | 1/15 | 5/96 | -2.60 [-6.25, 0.52] |
| out | c8_surg_cap05_early | 60/96 | 68/96 | 51/96 | 1/15 | 1/96 | +0.00 [-1.56, 1.56] |
| out | c8_dual_strict | 60/96 | 68/96 | 51/96 | 1/15 | 1/96 | +0.00 [-1.56, 1.56] |
| out | flow_first | 60/96 | 68/96 | 51/96 | 0/15 | 1/96 | +0.00 [-2.08, 2.08] |
| out | flow_local | 60/96 | 68/96 | 51/96 | 0/15 | 1/96 | +0.00 [-2.08, 2.08] |
| out | c8_local | 61/96 | 67/96 | 51/96 | 4/15 | 2/96 | +0.00 [-3.12, 3.12] |
| out | joint_continuous | 62/96 | 67/96 | 52/96 | 3/15 | 2/96 | +0.52 [-2.60, 3.65] |
| out | v3_local | 62/96 | 67/96 | 52/96 | 3/15 | 2/96 | +0.52 [-2.60, 3.65] |
| out | c8_always_turn | 59/96 | 65/96 | 49/96 | 2/15 | 5/96 | -2.08 [-5.73, 1.04] |
| out | flow_matched_peak | 60/96 | 67/96 | 51/96 | 0/15 | 2/96 | -0.52 [-3.12, 1.56] |
| out | flow_first_64 | 60/96 | 68/96 | 51/96 | 0/15 | 1/96 | +0.00 [-2.08, 2.08] |
| out | joint_flip_only | 47/96 | 53/96 | 36/96 | 3/15 | 17/96 | -14.58 [-20.83, -8.33] |
| out | c8_masked_local | 63/96 | 67/96 | 53/96 | 5/15 | 2/96 | +1.04 [-2.08, 4.17] |
| out | joint_early | 62/96 | 67/96 | 52/96 | 3/15 | 2/96 | +0.52 [-2.08, 3.12] |
| out | sham | 62/96 | 68/96 | 52/96 | 0/15 | 0/96 | +1.04 [-1.56, 3.65] |
