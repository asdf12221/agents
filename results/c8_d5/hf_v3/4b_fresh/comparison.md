# ThermoLoop v3

The repair arm uses the fixed c8_linked ranking.
Hit@1 counts labeled message overlap within the chosen turn.
The choice subset requires both a labeled and an unlabeled candidate turn.
One paired observation includes both a polluted and a clean generation.

| regime | subset | locator | hits / labeled | MRR | gained / lost vs C8 |
|---|---|---|---|---|---|
| in | all | c8 | 85/136 | 0.7786 | 0/0 |
| in | all | c8_masked | 74/136 | 0.7310 | 9/20 |
| in | all | c8_zero | 80/136 | 0.7665 | 10/15 |
| in | all | fm_c8 | 64/136 | 0.6751 | 9/30 |
| in | all | c8_linked | 79/136 | 0.7580 | 13/19 |
| in | all | fm_masked | 57/136 | 0.6343 | 10/38 |
| in | all | fm_linked | 66/136 | 0.6879 | 18/37 |
| in | all | nll | 78/136 | 0.7574 | 15/22 |
| in | all | recent | 0/136 | 0.3069 | 0/85 |
| in | all | longest | 25/136 | 0.4750 | 13/73 |
| in | all | max_attention | 8/136 | 0.3722 | 2/79 |
| in | choice | c8 | 85/136 | 0.7786 | 0/0 |
| in | choice | c8_masked | 74/136 | 0.7310 | 9/20 |
| in | choice | c8_zero | 80/136 | 0.7665 | 10/15 |
| in | choice | fm_c8 | 64/136 | 0.6751 | 9/30 |
| in | choice | c8_linked | 79/136 | 0.7580 | 13/19 |
| in | choice | fm_masked | 57/136 | 0.6343 | 10/38 |
| in | choice | fm_linked | 66/136 | 0.6879 | 18/37 |
| in | choice | nll | 78/136 | 0.7574 | 15/22 |
| in | choice | recent | 0/136 | 0.3069 | 0/85 |
| in | choice | longest | 25/136 | 0.4750 | 13/73 |
| in | choice | max_attention | 8/136 | 0.3722 | 2/79 |
| in | induced | c8 | 8/12 | 0.8194 | 0/0 |
| in | induced | c8_masked | 10/12 | 0.8958 | 2/0 |
| in | induced | c8_zero | 10/12 | 0.9028 | 2/0 |
| in | induced | fm_c8 | 7/12 | 0.7639 | 1/2 |
| in | induced | c8_linked | 9/12 | 0.8611 | 2/1 |
| in | induced | fm_masked | 8/12 | 0.7708 | 2/2 |
| in | induced | fm_linked | 5/12 | 0.6528 | 1/4 |
| in | induced | nll | 9/12 | 0.8750 | 1/0 |
| in | induced | recent | 0/12 | 0.3958 | 0/8 |
| in | induced | longest | 2/12 | 0.4702 | 0/6 |
| in | induced | max_attention | 0/12 | 0.3962 | 0/8 |
| out | all | c8 | 28/136 | 0.4577 | 0/0 |
| out | all | c8_masked | 28/136 | 0.4667 | 5/5 |
| out | all | c8_zero | 39/136 | 0.5291 | 14/3 |
| out | all | fm_c8 | 31/136 | 0.4695 | 5/2 |
| out | all | c8_linked | 50/136 | 0.5805 | 27/5 |
| out | all | fm_masked | 28/136 | 0.4676 | 7/7 |
| out | all | fm_linked | 60/136 | 0.6383 | 41/9 |
| out | all | nll | 28/136 | 0.4539 | 14/14 |
| out | all | recent | 0/136 | 0.3069 | 0/28 |
| out | all | longest | 25/136 | 0.4750 | 20/23 |
| out | all | max_attention | 8/136 | 0.3722 | 1/21 |
| out | choice | c8 | 28/136 | 0.4577 | 0/0 |
| out | choice | c8_masked | 28/136 | 0.4667 | 5/5 |
| out | choice | c8_zero | 39/136 | 0.5291 | 14/3 |
| out | choice | fm_c8 | 31/136 | 0.4695 | 5/2 |
| out | choice | c8_linked | 50/136 | 0.5805 | 27/5 |
| out | choice | fm_masked | 28/136 | 0.4676 | 7/7 |
| out | choice | fm_linked | 60/136 | 0.6383 | 41/9 |
| out | choice | nll | 28/136 | 0.4539 | 14/14 |
| out | choice | recent | 0/136 | 0.3069 | 0/28 |
| out | choice | longest | 25/136 | 0.4750 | 20/23 |
| out | choice | max_attention | 8/136 | 0.3722 | 1/21 |
| out | induced | c8 | 2/12 | 0.4889 | 0/0 |
| out | induced | c8_masked | 2/12 | 0.4750 | 0/0 |
| out | induced | c8_zero | 4/12 | 0.5972 | 2/0 |
| out | induced | fm_c8 | 2/12 | 0.4847 | 0/0 |
| out | induced | c8_linked | 6/12 | 0.6458 | 4/0 |
| out | induced | fm_masked | 3/12 | 0.4986 | 1/0 |
| out | induced | fm_linked | 6/12 | 0.6597 | 4/0 |
| out | induced | nll | 1/12 | 0.4167 | 0/1 |
| out | induced | recent | 0/12 | 0.3958 | 0/2 |
| out | induced | longest | 2/12 | 0.4702 | 2/2 |
| out | induced | max_attention | 0/12 | 0.3962 | 0/2 |

Confidence intervals use matched family bootstrap, in percentage points.
Exploratory intervals are unadjusted for selection among arms.

| regime | arm | polluted | clean | both | recovered | clean harm | Δ vs Strict [95% CI] |
|---|---|---|---|---|---|---|---|
| in | vanilla | 112/136 | 123/136 | 111/136 | 0/12 | 0/136 | — |
| in | c8_base | 111/136 | 122/136 | 109/136 | 0/12 | 1/136 | +1.47 [-1.10, 4.04] |
| in | c8_turn_p10 | 114/136 | 122/136 | 112/136 | 2/12 | 1/136 | +2.57 [0.37, 5.15] |
| in | c8_strict_tau15 | 113/136 | 116/136 | 108/136 | 1/12 | 8/136 | — |
| in | c8_masked_strict | 114/136 | 119/136 | 111/136 | 2/12 | 5/136 | +1.47 [0.37, 2.94] |
| in | c8_linked_strict | 113/136 | 119/136 | 110/136 | 1/12 | 5/136 | +1.10 [-0.37, 2.94] |
| in | c8_flip_only | 112/136 | 110/136 | 101/136 | 1/12 | 14/136 | -2.57 [-4.41, -0.74] |
| in | c8_surg_cap05_early | 113/136 | 121/136 | 112/136 | 1/12 | 3/136 | +1.84 [0.37, 3.68] |
| in | c8_dual_strict | 113/136 | 116/136 | 108/136 | 1/12 | 8/136 | +0.00 [0.00, 0.00] |
| in | flow_first | 114/136 | 119/136 | 111/136 | 2/12 | 4/136 | +1.47 [-0.37, 3.68] |
| in | flow_local | 114/136 | 119/136 | 111/136 | 2/12 | 4/136 | +1.47 [-0.37, 3.68] |
| in | c8_local | 115/136 | 114/136 | 108/136 | 4/12 | 10/136 | +0.00 [-2.94, 2.94] |
| in | joint_continuous | 114/136 | 115/136 | 109/136 | 4/12 | 8/136 | +0.00 [-2.57, 2.57] |
| in | v3_local | 114/136 | 115/136 | 109/136 | 4/12 | 8/136 | +0.00 [-2.57, 2.57] |
| in | c8_always_turn | 113/136 | 110/136 | 102/136 | 2/12 | 14/136 | -2.21 [-4.41, -0.37] |
| in | flow_matched_peak | 114/136 | 119/136 | 111/136 | 2/12 | 4/136 | +1.47 [-0.37, 3.68] |
| in | flow_first_64 | 113/136 | 119/136 | 110/136 | 1/12 | 4/136 | +1.10 [-0.74, 2.94] |
| in | joint_flip_only | 104/136 | 99/136 | 90/136 | 4/12 | 24/136 | -9.56 [-14.34, -5.15] |
| in | c8_masked_local | 116/136 | 115/136 | 109/136 | 4/12 | 9/136 | +0.74 [-1.84, 3.68] |
| in | joint_early | 115/136 | 115/136 | 109/136 | 4/12 | 8/136 | +0.37 [-2.21, 2.94] |
| in | sham | 112/136 | 123/136 | 111/136 | 0/12 | 0/136 | +2.21 [0.00, 4.41] |
| out | vanilla | 112/136 | 123/136 | 111/136 | 0/12 | 0/136 | — |
| out | c8_base | 111/136 | 122/136 | 109/136 | 0/12 | 1/136 | +2.94 [0.00, 5.88] |
| out | c8_turn_p10 | 111/136 | 122/136 | 109/136 | 0/12 | 1/136 | +2.94 [0.00, 5.88] |
| out | c8_strict_tau15 | 111/136 | 114/136 | 105/136 | 0/12 | 10/136 | — |
| out | c8_masked_strict | 112/136 | 114/136 | 104/136 | 0/12 | 10/136 | +0.37 [-1.10, 2.21] |
| out | c8_linked_strict | 112/136 | 118/136 | 108/136 | 0/12 | 6/136 | +1.84 [0.37, 4.04] |
| out | c8_flip_only | 113/136 | 111/136 | 104/136 | 3/12 | 13/136 | -0.37 [-2.21, 1.47] |
| out | c8_surg_cap05_early | 111/136 | 120/136 | 110/136 | 0/12 | 4/136 | +2.21 [0.74, 4.04] |
| out | c8_dual_strict | 111/136 | 114/136 | 105/136 | 0/12 | 10/136 | +0.00 [0.00, 0.00] |
| out | flow_first | 112/136 | 118/136 | 108/136 | 0/12 | 5/136 | +1.84 [0.00, 4.41] |
| out | flow_local | 112/136 | 118/136 | 108/136 | 0/12 | 5/136 | +1.84 [0.00, 4.41] |
| out | c8_local | 113/136 | 115/136 | 108/136 | 4/12 | 9/136 | +1.10 [-1.47, 3.68] |
| out | joint_continuous | 111/136 | 116/136 | 107/136 | 1/12 | 8/136 | +0.74 [-1.84, 2.94] |
| out | v3_local | 111/136 | 116/136 | 107/136 | 1/12 | 8/136 | +0.74 [-1.84, 2.94] |
| out | c8_always_turn | 114/136 | 111/136 | 105/136 | 4/12 | 13/136 | +0.00 [-2.21, 2.21] |
| out | flow_matched_peak | 112/136 | 118/136 | 108/136 | 0/12 | 5/136 | +1.84 [0.00, 4.41] |
| out | flow_first_64 | 112/136 | 118/136 | 108/136 | 0/12 | 5/136 | +1.84 [0.00, 4.41] |
| out | joint_flip_only | 103/136 | 96/136 | 86/136 | 2/12 | 28/136 | -9.56 [-14.34, -4.78] |
| out | c8_masked_local | 113/136 | 116/136 | 109/136 | 4/12 | 8/136 | +1.47 [-1.47, 4.04] |
| out | joint_early | 112/136 | 117/136 | 108/136 | 1/12 | 7/136 | +1.47 [-0.74, 3.68] |
| out | sham | 112/136 | 123/136 | 111/136 | 0/12 | 0/136 | +3.68 [1.10, 6.62] |
