# Paired replay

Legacy archive check — no_prior_rows

Each row reports counts per side. The same tasks recur across detector seeds.

| run | arm | n | poll_invalid | clean_invalid | poll_ok | clean_ok | both_ok | rescue | harm | clean_harm | induced_rescue | induced |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| in_42 | vanilla | 96 | 0 | 0 | 63 | 68 | 53 | 0 | 0 | 0 | 0 | 15 |
| in_42 | old_d5_fixed_tail | 96 | 1 | 1 | 68 | 68 | 57 | 8 | 3 | 4 | 6 | 15 |
| in_42 | exact_tau15_early | 96 | 1 | 0 | 69 | 67 | 62 | 12 | 6 | 3 | 11 | 15 |
| in_42 | d3_decode | 96 | 1 | 0 | 69 | 66 | 59 | 11 | 5 | 4 | 10 | 15 |
| in_42 | d3_phase_decode | 96 | 1 | 0 | 69 | 67 | 57 | 9 | 3 | 4 | 7 | 15 |
| in_42 | gt_decode | 96 | 1 | — | 69 | — | — | 11 | 5 | — | 10 | 15 |
| in_42 | c8_gate_d3_early | 96 | 0 | 0 | 67 | 68 | 58 | 5 | 1 | 0 | 5 | 15 |
| in_42 | d3_top1_decode | 96 | 0 | 0 | 62 | 69 | 53 | 0 | 1 | 0 | 0 | 15 |
| in_42 | c8_decode | 96 | 0 | 0 | 62 | 68 | 53 | 0 | 1 | 0 | 0 | 15 |
| in_42 | maxattn_decode | 96 | 0 | 0 | 59 | 68 | 48 | 1 | 5 | 0 | 0 | 15 |
| in_42 | random_decode | 96 | 0 | 0 | 60 | 69 | 51 | 0 | 3 | 0 | 0 | 15 |
| in_42 | longest_decode | 96 | 0 | 0 | 62 | 68 | 52 | 0 | 1 | 0 | 0 | 15 |
| in_42 | recent_decode | 96 | 0 | 0 | 59 | 68 | 48 | 1 | 5 | 0 | 0 | 15 |
| in_42 | c8_always_decode | 96 | 0 | 0 | 60 | 67 | 51 | 2 | 5 | 4 | 2 | 15 |
| in_42 | c8_early | 96 | 0 | 0 | 61 | 68 | 53 | 0 | 2 | 0 | 0 | 15 |
| in_42 | c8_turn_decode | 96 | 0 | 0 | 65 | 68 | 56 | 3 | 1 | 0 | 3 | 15 |
| in_42 | sham_decode | 96 | 0 | 0 | 62 | 68 | 52 | 0 | 1 | 0 | 0 | 15 |
| out_42 | vanilla | 96 | 0 | 0 | 63 | 68 | 53 | 0 | 0 | 0 | 0 | 15 |
| out_42 | old_d5_fixed_tail | 96 | 1 | 1 | 68 | 68 | 57 | 8 | 3 | 4 | 6 | 15 |
| out_42 | exact_tau15_early | 96 | 1 | 0 | 69 | 67 | 62 | 12 | 6 | 3 | 11 | 15 |
| out_42 | d3_decode | 96 | 1 | 0 | 69 | 66 | 59 | 11 | 5 | 4 | 10 | 15 |
| out_42 | d3_phase_decode | 96 | 1 | 0 | 69 | 67 | 57 | 9 | 3 | 4 | 7 | 15 |
| out_42 | gt_decode | 96 | 1 | — | 69 | — | — | 11 | 5 | — | 10 | 15 |
| out_42 | c8_gate_d3_early | 96 | 0 | 0 | 65 | 68 | 55 | 2 | 0 | 0 | 2 | 15 |
| out_42 | d3_top1_decode | 96 | 0 | 0 | 62 | 68 | 53 | 0 | 1 | 0 | 0 | 15 |
| out_42 | c8_decode | 96 | 0 | 0 | 60 | 68 | 51 | 0 | 3 | 0 | 0 | 15 |
| out_42 | maxattn_decode | 96 | 0 | 0 | 61 | 68 | 51 | 0 | 2 | 0 | 0 | 15 |
| out_42 | random_decode | 96 | 0 | 0 | 61 | 67 | 52 | 0 | 2 | 1 | 0 | 15 |
| out_42 | longest_decode | 96 | 0 | 0 | 61 | 68 | 51 | 0 | 2 | 0 | 0 | 15 |
| out_42 | recent_decode | 96 | 0 | 0 | 61 | 68 | 51 | 0 | 2 | 0 | 0 | 15 |
| out_42 | c8_always_decode | 96 | 0 | 0 | 57 | 68 | 48 | 0 | 6 | 2 | 0 | 15 |
| out_42 | c8_early | 96 | 0 | 0 | 61 | 68 | 52 | 0 | 2 | 0 | 0 | 15 |
| out_42 | c8_turn_decode | 96 | 0 | 0 | 60 | 67 | 50 | 0 | 3 | 1 | 0 | 15 |
| out_42 | sham_decode | 96 | 0 | 0 | 62 | 68 | 52 | 0 | 1 | 0 | 0 | 15 |
