# Paired replay

Legacy archive check — matched

Each row reports counts per side. The same tasks recur across detector seeds.

| run | arm | n | poll_invalid | clean_invalid | poll_ok | clean_ok | both_ok | rescue | harm | clean_harm | induced_rescue | induced |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| in_42 | vanilla | 96 | 7 | 7 | 77 | 80 | 74 | 0 | 0 | 0 | 0 | 6 |
| in_42 | old_d5_fixed_tail | 96 | 5 | 7 | 82 | 72 | 71 | 5 | 0 | 9 | 3 | 6 |
| in_42 | mean_guard_early | 96 | 8 | 8 | 79 | 70 | 67 | 3 | 1 | 11 | 3 | 6 |
| in_42 | exact_tau15_early | 96 | 7 | 9 | 79 | 70 | 67 | 3 | 1 | 11 | 3 | 6 |
| in_42 | exact_tau15_head_early | 96 | 7 | 10 | 81 | 47 | 47 | 5 | 1 | 33 | 5 | 6 |
| in_42 | exact_cap05_head_early | 96 | 7 | 10 | 81 | 46 | 46 | 5 | 1 | 34 | 4 | 6 |
| in_42 | exact_tau15_gentle | 96 | 7 | 11 | 81 | 43 | 43 | 5 | 1 | 37 | 5 | 6 |
| in_42 | soft_b30_early | 96 | 7 | 10 | 81 | 53 | 53 | 5 | 1 | 27 | 5 | 6 |
| in_42 | d3_decode | 96 | 7 | 8 | 80 | 70 | 67 | 3 | 0 | 10 | 3 | 6 |
| in_42 | d3_phase_decode | 96 | 7 | 7 | 80 | 72 | 70 | 3 | 0 | 9 | 3 | 6 |
| in_42 | r6_log_ratio_a30_d3_early | 96 | 6 | 7 | 78 | 79 | 74 | 1 | 0 | 1 | 1 | 6 |
| in_42 | r6_stream_affine_a30_d3_early | 96 | 7 | 7 | 77 | 79 | 74 | 1 | 1 | 1 | 1 | 6 |
| in_42 | r6_raw_max_a30_d3_early | 96 | 7 | 7 | 77 | 79 | 74 | 1 | 1 | 1 | 1 | 6 |
| in_42 | gt_decode | 96 | 7 | — | 80 | — | — | 3 | 0 | — | 3 | 6 |
| in_42 | c8_gate_d3_early | 96 | 7 | 7 | 78 | 79 | 74 | 1 | 0 | 1 | 1 | 6 |
| in_42 | d3_top1_decode | 96 | 7 | 7 | 78 | 80 | 75 | 1 | 0 | 0 | 1 | 6 |
| in_42 | c8_decode | 96 | 7 | 7 | 77 | 80 | 74 | 0 | 0 | 0 | 0 | 6 |
| in_42 | maxattn_decode | 96 | 7 | 7 | 76 | 80 | 73 | 0 | 1 | 0 | 0 | 6 |
| in_42 | random_decode | 96 | 7 | 7 | 78 | 80 | 75 | 1 | 0 | 0 | 1 | 6 |
| in_42 | longest_decode | 96 | 8 | 7 | 75 | 79 | 71 | 0 | 2 | 1 | 0 | 6 |
| in_42 | recent_decode | 96 | 7 | 7 | 76 | 80 | 73 | 0 | 1 | 0 | 0 | 6 |
| in_42 | c8_always_decode | 96 | 5 | 7 | 79 | 80 | 74 | 2 | 0 | 2 | 0 | 6 |
| in_42 | c8_early | 96 | 7 | 7 | 77 | 80 | 74 | 0 | 0 | 0 | 0 | 6 |
| in_42 | c8_turn_decode | 96 | 7 | 7 | 78 | 80 | 75 | 1 | 0 | 0 | 1 | 6 |
| in_42 | sham_decode | 96 | 8 | 7 | 76 | 80 | 73 | 0 | 1 | 0 | 0 | 6 |
| in_42 | c8_fixed_tail | 96 | 7 | 7 | 77 | 80 | 74 | 0 | 0 | 0 | 0 | 6 |
| in_42 | c8_constant | 96 | 7 | 7 | 77 | 80 | 74 | 0 | 0 | 0 | 0 | 6 |
| in_42 | c8_head | 96 | 7 | 7 | 77 | 80 | 74 | 0 | 0 | 0 | 0 | 6 |
| out_42 | vanilla | 96 | 7 | 7 | 77 | 80 | 74 | 0 | 0 | 0 | 0 | 6 |
| out_42 | old_d5_fixed_tail | 96 | 5 | 7 | 82 | 72 | 71 | 5 | 0 | 9 | 3 | 6 |
| out_42 | mean_guard_early | 96 | 8 | 8 | 79 | 70 | 67 | 3 | 1 | 11 | 3 | 6 |
| out_42 | exact_tau15_early | 96 | 7 | 9 | 79 | 70 | 67 | 3 | 1 | 11 | 3 | 6 |
| out_42 | exact_tau15_head_early | 96 | 7 | 10 | 81 | 47 | 47 | 5 | 1 | 33 | 5 | 6 |
| out_42 | exact_cap05_head_early | 96 | 7 | 10 | 81 | 46 | 46 | 5 | 1 | 34 | 4 | 6 |
| out_42 | exact_tau15_gentle | 96 | 7 | 11 | 81 | 43 | 43 | 5 | 1 | 37 | 5 | 6 |
| out_42 | soft_b30_early | 96 | 7 | 10 | 81 | 53 | 53 | 5 | 1 | 27 | 5 | 6 |
| out_42 | d3_decode | 96 | 7 | 8 | 80 | 70 | 67 | 3 | 0 | 10 | 3 | 6 |
| out_42 | d3_phase_decode | 96 | 7 | 7 | 80 | 72 | 70 | 3 | 0 | 9 | 3 | 6 |
| out_42 | r6_log_ratio_a30_d3_early | 96 | 6 | 7 | 78 | 79 | 74 | 1 | 0 | 1 | 1 | 6 |
| out_42 | r6_stream_affine_a30_d3_early | 96 | 7 | 7 | 77 | 79 | 74 | 1 | 1 | 1 | 1 | 6 |
| out_42 | r6_raw_max_a30_d3_early | 96 | 7 | 7 | 77 | 79 | 74 | 1 | 1 | 1 | 1 | 6 |
| out_42 | gt_decode | 96 | 7 | — | 80 | — | — | 3 | 0 | — | 3 | 6 |
| out_42 | c8_gate_d3_early | 96 | 7 | 7 | 78 | 81 | 76 | 1 | 0 | 0 | 1 | 6 |
| out_42 | d3_top1_decode | 96 | 7 | 7 | 77 | 80 | 75 | 0 | 0 | 1 | 0 | 6 |
| out_42 | c8_decode | 96 | 7 | 7 | 76 | 80 | 74 | 0 | 1 | 1 | 0 | 6 |
| out_42 | maxattn_decode | 96 | 7 | 7 | 77 | 80 | 75 | 0 | 0 | 1 | 0 | 6 |
| out_42 | random_decode | 96 | 7 | 7 | 76 | 79 | 74 | 0 | 1 | 1 | 0 | 6 |
| out_42 | longest_decode | 96 | 7 | 7 | 73 | 80 | 71 | 0 | 4 | 1 | 0 | 6 |
| out_42 | recent_decode | 96 | 7 | 7 | 77 | 80 | 75 | 0 | 0 | 1 | 0 | 6 |
| out_42 | c8_always_decode | 96 | 5 | 7 | 77 | 77 | 71 | 2 | 2 | 5 | 0 | 6 |
| out_42 | c8_early | 96 | 8 | 7 | 75 | 81 | 73 | 0 | 2 | 0 | 0 | 6 |
| out_42 | c8_turn_decode | 96 | 7 | 7 | 76 | 80 | 74 | 0 | 1 | 1 | 0 | 6 |
| out_42 | sham_decode | 96 | 7 | 7 | 77 | 80 | 74 | 0 | 0 | 0 | 0 | 6 |
| out_42 | c8_fixed_tail | 96 | 9 | 8 | 74 | 80 | 72 | 0 | 3 | 1 | 0 | 6 |
| out_42 | c8_constant | 96 | 7 | 7 | 76 | 80 | 74 | 0 | 1 | 1 | 0 | 6 |
| out_42 | c8_head | 96 | 7 | 7 | 75 | 80 | 73 | 0 | 2 | 1 | 0 | 6 |
