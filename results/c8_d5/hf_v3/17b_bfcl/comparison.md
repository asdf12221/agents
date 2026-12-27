# ThermoLoop v3

The repair arm uses the fixed c8_linked ranking.
Hit@1 counts labeled message overlap within the chosen turn.
The choice subset requires both a labeled and an unlabeled candidate turn.
One paired observation includes both a polluted and a clean generation.

| regime | subset | locator | hits / labeled | MRR | gained / lost vs C8 |
|---|---|---|---|---|---|
| in | all | c8 | 232/237 | 0.9895 | 0/0 |
| in | all | c8_masked | 228/237 | 0.9810 | 2/6 |
| in | all | c8_zero | 225/237 | 0.9747 | 2/9 |
| in | all | fm_c8 | 231/237 | 0.9866 | 2/3 |
| in | all | c8_linked | 235/237 | 0.9951 | 3/0 |
| in | all | fm_masked | 229/237 | 0.9824 | 3/6 |
| in | all | fm_linked | 234/237 | 0.9930 | 3/1 |
| in | all | nll | 212/237 | 0.9444 | 3/23 |
| in | all | recent | 220/237 | 0.9620 | 3/15 |
| in | all | longest | 157/237 | 0.7864 | 2/77 |
| in | all | max_attention | 221/237 | 0.9634 | 3/14 |
| in | choice | c8 | 181/186 | 0.9866 | 0/0 |
| in | choice | c8_masked | 177/186 | 0.9758 | 2/6 |
| in | choice | c8_zero | 174/186 | 0.9677 | 2/9 |
| in | choice | fm_c8 | 180/186 | 0.9830 | 2/3 |
| in | choice | c8_linked | 184/186 | 0.9937 | 3/0 |
| in | choice | fm_masked | 178/186 | 0.9776 | 3/6 |
| in | choice | fm_linked | 183/186 | 0.9910 | 3/1 |
| in | choice | nll | 161/186 | 0.9292 | 3/23 |
| in | choice | recent | 169/186 | 0.9516 | 3/15 |
| in | choice | longest | 106/186 | 0.7278 | 2/77 |
| in | choice | max_attention | 170/186 | 0.9534 | 3/14 |
| in | induced | c8 | 4/4 | 1.0000 | 0/0 |
| in | induced | c8_masked | 4/4 | 1.0000 | 0/0 |
| in | induced | c8_zero | 4/4 | 1.0000 | 0/0 |
| in | induced | fm_c8 | 4/4 | 1.0000 | 0/0 |
| in | induced | c8_linked | 4/4 | 1.0000 | 0/0 |
| in | induced | fm_masked | 4/4 | 1.0000 | 0/0 |
| in | induced | fm_linked | 4/4 | 1.0000 | 0/0 |
| in | induced | nll | 3/4 | 0.8333 | 0/1 |
| in | induced | recent | 4/4 | 1.0000 | 0/0 |
| in | induced | longest | 2/4 | 0.7083 | 0/2 |
| in | induced | max_attention | 4/4 | 1.0000 | 0/0 |
| out | all | c8 | 188/237 | 0.8866 | 0/0 |
| out | all | c8_masked | 173/237 | 0.8537 | 6/21 |
| out | all | c8_zero | 184/237 | 0.8767 | 14/18 |
| out | all | fm_c8 | 193/237 | 0.8947 | 25/20 |
| out | all | c8_linked | 206/237 | 0.9283 | 25/7 |
| out | all | fm_masked | 172/237 | 0.8480 | 17/33 |
| out | all | fm_linked | 212/237 | 0.9409 | 39/15 |
| out | all | nll | 161/237 | 0.8219 | 9/36 |
| out | all | recent | 220/237 | 0.9620 | 43/11 |
| out | all | longest | 157/237 | 0.7864 | 21/52 |
| out | all | max_attention | 221/237 | 0.9634 | 44/11 |
| out | choice | c8 | 137/186 | 0.8555 | 0/0 |
| out | choice | c8_masked | 122/186 | 0.8136 | 6/21 |
| out | choice | c8_zero | 133/186 | 0.8429 | 14/18 |
| out | choice | fm_c8 | 142/186 | 0.8658 | 25/20 |
| out | choice | c8_linked | 155/186 | 0.9086 | 25/7 |
| out | choice | fm_masked | 121/186 | 0.8064 | 17/33 |
| out | choice | fm_linked | 161/186 | 0.9247 | 39/15 |
| out | choice | nll | 110/186 | 0.7730 | 9/36 |
| out | choice | recent | 169/186 | 0.9516 | 43/11 |
| out | choice | longest | 106/186 | 0.7278 | 21/52 |
| out | choice | max_attention | 170/186 | 0.9534 | 44/11 |
| out | induced | c8 | 2/4 | 0.7083 | 0/0 |
| out | induced | c8_masked | 1/4 | 0.5833 | 0/1 |
| out | induced | c8_zero | 2/4 | 0.6458 | 0/0 |
| out | induced | fm_c8 | 4/4 | 1.0000 | 2/0 |
| out | induced | c8_linked | 2/4 | 0.7083 | 0/0 |
| out | induced | fm_masked | 3/4 | 0.8750 | 2/1 |
| out | induced | fm_linked | 3/4 | 0.8333 | 2/1 |
| out | induced | nll | 1/4 | 0.5083 | 0/1 |
| out | induced | recent | 4/4 | 1.0000 | 2/0 |
| out | induced | longest | 2/4 | 0.7083 | 1/1 |
| out | induced | max_attention | 4/4 | 1.0000 | 2/0 |

Confidence intervals use matched family bootstrap, in percentage points.
Exploratory intervals are unadjusted for selection among arms.

| regime | arm | polluted | clean | both | recovered | clean harm | Δ vs Strict [95% CI] |
|---|---|---|---|---|---|---|---|
| in | vanilla | 13/237 | 13/237 | 9/237 | 0/4 | 0/237 | — |
| in | c8_base | 14/237 | 13/237 | 9/237 | 0/4 | 0/237 | +0.42 [-0.42, 1.27] |
| in | c8_turn_p10 | 13/237 | 13/237 | 9/237 | 0/4 | 0/237 | +0.21 [-0.42, 1.05] |
| in | c8_strict_tau15 | 13/237 | 12/237 | 9/237 | 1/4 | 1/237 | — |
| in | c8_masked_strict | 13/237 | 12/237 | 9/237 | 1/4 | 1/237 | +0.00 [0.00, 0.00] |
| in | c8_linked_strict | 13/237 | 12/237 | 9/237 | 1/4 | 1/237 | +0.00 [0.00, 0.00] |
| in | c8_flip_only | 13/237 | 12/237 | 9/237 | 1/4 | 1/237 | +0.00 [0.00, 0.00] |
| in | c8_surg_cap05_early | 13/237 | 12/237 | 8/237 | 0/4 | 1/237 | +0.00 [-0.63, 0.63] |
| in | c8_dual_strict | 13/237 | 12/237 | 9/237 | 1/4 | 1/237 | +0.00 [0.00, 0.00] |
| in | flow_first | 13/237 | 12/237 | 9/237 | 1/4 | 1/237 | +0.00 [0.00, 0.00] |
| in | flow_local | 13/237 | 12/237 | 9/237 | 1/4 | 1/237 | +0.00 [0.00, 0.00] |
| in | c8_local | 12/237 | 12/237 | 9/237 | 1/4 | 1/237 | -0.21 [-0.63, 0.00] |
| in | joint_continuous | 12/237 | 12/237 | 9/237 | 1/4 | 1/237 | -0.21 [-0.63, 0.00] |
| in | v3_local | 12/237 | 12/237 | 9/237 | 1/4 | 1/237 | -0.21 [-0.63, 0.00] |
| out | vanilla | 13/237 | 13/237 | 9/237 | 0/4 | 0/237 | — |
| out | c8_base | 13/237 | 13/237 | 9/237 | 0/4 | 0/237 | +0.63 [0.00, 1.69] |
| out | c8_turn_p10 | 13/237 | 13/237 | 9/237 | 0/4 | 0/237 | +0.63 [0.00, 1.69] |
| out | c8_strict_tau15 | 11/237 | 12/237 | 8/237 | 0/4 | 1/237 | — |
| out | c8_masked_strict | 12/237 | 12/237 | 8/237 | 0/4 | 1/237 | +0.21 [0.00, 0.63] |
| out | c8_linked_strict | 13/237 | 12/237 | 9/237 | 1/4 | 1/237 | +0.42 [0.00, 1.05] |
| out | c8_flip_only | 11/237 | 12/237 | 8/237 | 0/4 | 1/237 | +0.00 [0.00, 0.00] |
| out | c8_surg_cap05_early | 12/237 | 12/237 | 8/237 | 0/4 | 1/237 | +0.21 [0.00, 0.63] |
| out | c8_dual_strict | 11/237 | 12/237 | 8/237 | 0/4 | 1/237 | +0.00 [0.00, 0.00] |
| out | flow_first | 12/237 | 12/237 | 9/237 | 1/4 | 1/237 | +0.21 [-0.42, 1.05] |
| out | flow_local | 12/237 | 12/237 | 9/237 | 1/4 | 1/237 | +0.21 [-0.42, 1.05] |
| out | c8_local | 10/237 | 12/237 | 8/237 | 0/4 | 1/237 | -0.21 [-0.63, 0.00] |
| out | joint_continuous | 12/237 | 12/237 | 9/237 | 1/4 | 1/237 | +0.21 [-0.42, 1.05] |
| out | v3_local | 12/237 | 12/237 | 9/237 | 1/4 | 1/237 | +0.21 [-0.42, 1.05] |
