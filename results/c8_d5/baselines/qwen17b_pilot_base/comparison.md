# Paired replay

Legacy archive check — matched

Each row reports counts per side. The same tasks recur across detector seeds.

| run | arm | n | poll_invalid | clean_invalid | poll_ok | clean_ok | both_ok | rescue | harm | clean_harm | induced_rescue | induced |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| in_42 | vanilla | 96 | 1 | 0 | 64 | 74 | 58 | 0 | 0 | 0 | 0 | 16 |
| in_42 | old_d5_fixed_tail | 96 | 0 | 2 | 72 | 66 | 59 | 14 | 6 | 9 | 11 | 16 |
| in_42 | mean_guard_early | 96 | 0 | 0 | 75 | 64 | 62 | 17 | 6 | 10 | 14 | 16 |
| in_42 | exact_tau15_early | 96 | 0 | 0 | 76 | 69 | 67 | 17 | 5 | 5 | 14 | 16 |
| in_42 | exact_tau15_head_early | 96 | 0 | 0 | 73 | 61 | 59 | 15 | 6 | 13 | 14 | 16 |
| in_42 | exact_cap05_head_early | 96 | 0 | 0 | 73 | 61 | 59 | 15 | 6 | 13 | 14 | 16 |
| in_42 | exact_tau15_gentle | 96 | 0 | 0 | 72 | 60 | 58 | 15 | 7 | 14 | 14 | 16 |
| in_42 | soft_b30_early | 96 | 0 | 1 | 72 | 60 | 57 | 15 | 7 | 14 | 14 | 16 |
| in_42 | d3_decode | 96 | 1 | 0 | 75 | 66 | 65 | 16 | 5 | 8 | 14 | 16 |
| in_42 | d3_phase_decode | 96 | 1 | 1 | 73 | 67 | 62 | 15 | 6 | 7 | 11 | 16 |
| in_42 | r6_log_ratio_a30_d3_early | 96 | 1 | 0 | 67 | 74 | 63 | 7 | 4 | 0 | 5 | 16 |
| in_42 | r6_stream_affine_a30_d3_early | 96 | 0 | 0 | 71 | 73 | 67 | 11 | 4 | 1 | 10 | 16 |
| in_42 | r6_raw_max_a30_d3_early | 96 | 0 | 0 | 71 | 72 | 67 | 12 | 5 | 2 | 10 | 16 |
| in_42 | gt_decode | 96 | 1 | — | 75 | — | — | 16 | 5 | — | 14 | 16 |
| in_42 | c8_gate_d3_early | 96 | 1 | 0 | 69 | 73 | 63 | 7 | 2 | 1 | 6 | 16 |
| in_42 | d3_top1_decode | 96 | 1 | 0 | 62 | 73 | 57 | 1 | 3 | 1 | 1 | 16 |
| in_42 | c8_decode | 96 | 1 | 0 | 61 | 73 | 56 | 0 | 3 | 1 | 0 | 16 |
| in_42 | random_decode | 96 | 1 | 0 | 65 | 74 | 59 | 2 | 1 | 0 | 2 | 16 |
| in_42 | recent_decode | 96 | 1 | 0 | 61 | 74 | 57 | 0 | 3 | 0 | 0 | 16 |
| in_42 | longest_decode | 96 | 1 | 0 | 63 | 73 | 57 | 0 | 1 | 1 | 0 | 16 |
| in_42 | maxattn_decode | 96 | 1 | 0 | 61 | 74 | 57 | 0 | 3 | 0 | 0 | 16 |
| in_42 | c8_always_decode | 96 | 1 | 0 | 64 | 71 | 58 | 5 | 5 | 5 | 3 | 16 |
| in_42 | c8_early | 96 | 1 | 0 | 62 | 73 | 56 | 0 | 2 | 1 | 0 | 16 |
| in_42 | c8_turn_decode | 96 | 1 | 0 | 67 | 73 | 62 | 5 | 2 | 1 | 5 | 16 |
| in_42 | sham_decode | 96 | 1 | 0 | 64 | 74 | 58 | 0 | 0 | 0 | 0 | 16 |
| in_42 | c8_fixed_tail | 96 | 1 | 0 | 61 | 73 | 56 | 0 | 3 | 1 | 0 | 16 |
| in_42 | c8_constant | 96 | 1 | 0 | 61 | 73 | 56 | 0 | 3 | 1 | 0 | 16 |
| in_42 | c8_head | 96 | 1 | 0 | 61 | 73 | 56 | 0 | 3 | 1 | 0 | 16 |
| out_42 | vanilla | 96 | 1 | 0 | 64 | 74 | 58 | 0 | 0 | 0 | 0 | 16 |
| out_42 | old_d5_fixed_tail | 96 | 0 | 2 | 72 | 66 | 59 | 14 | 6 | 9 | 11 | 16 |
| out_42 | mean_guard_early | 96 | 0 | 0 | 75 | 64 | 62 | 17 | 6 | 10 | 14 | 16 |
| out_42 | exact_tau15_early | 96 | 0 | 0 | 76 | 69 | 67 | 17 | 5 | 5 | 14 | 16 |
| out_42 | exact_tau15_head_early | 96 | 0 | 0 | 73 | 61 | 59 | 15 | 6 | 13 | 14 | 16 |
| out_42 | exact_cap05_head_early | 96 | 0 | 0 | 73 | 61 | 59 | 15 | 6 | 13 | 14 | 16 |
| out_42 | exact_tau15_gentle | 96 | 0 | 0 | 72 | 60 | 58 | 15 | 7 | 14 | 14 | 16 |
| out_42 | soft_b30_early | 96 | 0 | 1 | 72 | 60 | 57 | 15 | 7 | 14 | 14 | 16 |
| out_42 | d3_decode | 96 | 1 | 0 | 75 | 66 | 65 | 16 | 5 | 8 | 14 | 16 |
| out_42 | d3_phase_decode | 96 | 1 | 1 | 73 | 67 | 62 | 15 | 6 | 7 | 11 | 16 |
| out_42 | r6_log_ratio_a30_d3_early | 96 | 1 | 0 | 67 | 74 | 63 | 7 | 4 | 0 | 5 | 16 |
| out_42 | r6_stream_affine_a30_d3_early | 96 | 0 | 0 | 71 | 73 | 67 | 11 | 4 | 1 | 10 | 16 |
| out_42 | r6_raw_max_a30_d3_early | 96 | 0 | 0 | 71 | 72 | 67 | 12 | 5 | 2 | 10 | 16 |
| out_42 | gt_decode | 96 | 1 | — | 75 | — | — | 16 | 5 | — | 14 | 16 |
| out_42 | c8_gate_d3_early | 96 | 1 | 0 | 65 | 74 | 60 | 2 | 1 | 0 | 2 | 16 |
| out_42 | d3_top1_decode | 96 | 1 | 0 | 62 | 74 | 57 | 0 | 2 | 0 | 0 | 16 |
| out_42 | c8_decode | 96 | 1 | 0 | 63 | 75 | 57 | 0 | 1 | 0 | 0 | 16 |
| out_42 | maxattn_decode | 96 | 1 | 0 | 64 | 75 | 58 | 0 | 0 | 0 | 0 | 16 |
| out_42 | random_decode | 96 | 1 | 0 | 64 | 74 | 59 | 1 | 1 | 0 | 1 | 16 |
| out_42 | longest_decode | 96 | 1 | 0 | 64 | 74 | 58 | 0 | 0 | 0 | 0 | 16 |
| out_42 | recent_decode | 96 | 1 | 0 | 64 | 75 | 58 | 0 | 0 | 0 | 0 | 16 |
| out_42 | c8_always_decode | 96 | 1 | 0 | 56 | 68 | 51 | 2 | 10 | 8 | 1 | 16 |
| out_42 | c8_early | 96 | 1 | 0 | 63 | 74 | 57 | 0 | 1 | 0 | 0 | 16 |
| out_42 | c8_turn_decode | 96 | 1 | 0 | 66 | 75 | 60 | 2 | 0 | 0 | 2 | 16 |
| out_42 | sham_decode | 96 | 1 | 0 | 64 | 74 | 58 | 0 | 0 | 0 | 0 | 16 |
| out_42 | c8_fixed_tail | 96 | 1 | 0 | 63 | 74 | 57 | 0 | 1 | 0 | 0 | 16 |
| out_42 | c8_constant | 96 | 1 | 0 | 62 | 75 | 56 | 0 | 2 | 0 | 0 | 16 |
| out_42 | c8_head | 96 | 1 | 0 | 62 | 75 | 56 | 0 | 2 | 0 | 0 | 16 |
