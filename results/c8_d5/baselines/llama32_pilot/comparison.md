# Paired replay

Legacy archive check — no_prior_rows

Each row reports counts per side. The same tasks recur across detector seeds.

| run | arm | n | poll_invalid | clean_invalid | poll_ok | clean_ok | both_ok | rescue | harm | clean_harm | induced_rescue | induced |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| in_42 | vanilla | 96 | 15 | 2 | 25 | 25 | 21 | 0 | 0 | 0 | 0 | 4 |
| in_42 | gt_decode | 96 | 3 | — | 27 | — | — | 4 | 2 | — | 4 | 4 |
| in_42 | c8_decode | 96 | 14 | 2 | 25 | 25 | 21 | 0 | 0 | 0 | 0 | 4 |
| in_42 | maxattn_decode | 96 | 14 | 2 | 25 | 25 | 20 | 1 | 1 | 0 | 0 | 4 |
| in_42 | random_decode | 96 | 14 | 2 | 25 | 25 | 21 | 0 | 0 | 0 | 0 | 4 |
| in_42 | longest_decode | 96 | 14 | 2 | 24 | 25 | 20 | 0 | 1 | 0 | 0 | 4 |
| in_42 | recent_decode | 96 | 15 | 2 | 25 | 25 | 20 | 1 | 1 | 0 | 0 | 4 |
| in_42 | c8_always_decode | 96 | 11 | 2 | 24 | 27 | 22 | 0 | 1 | 0 | 0 | 4 |
| in_42 | c8_early | 96 | 15 | 2 | 25 | 25 | 21 | 0 | 0 | 0 | 0 | 4 |
| in_42 | c8_turn_decode | 96 | 14 | 2 | 26 | 24 | 21 | 1 | 0 | 1 | 1 | 4 |
| in_42 | sham_decode | 96 | 15 | 2 | 25 | 25 | 21 | 0 | 0 | 0 | 0 | 4 |
| out_42 | vanilla | 96 | 15 | 2 | 25 | 25 | 21 | 0 | 0 | 0 | 0 | 4 |
| out_42 | gt_decode | 96 | 3 | — | 27 | — | — | 4 | 2 | — | 4 | 4 |
| out_42 | c8_decode | 96 | 15 | 2 | 25 | 25 | 21 | 0 | 0 | 0 | 0 | 4 |
| out_42 | maxattn_decode | 96 | 15 | 2 | 26 | 25 | 21 | 1 | 0 | 0 | 0 | 4 |
| out_42 | random_decode | 96 | 15 | 2 | 25 | 25 | 21 | 0 | 0 | 0 | 0 | 4 |
| out_42 | longest_decode | 96 | 15 | 2 | 25 | 25 | 21 | 0 | 0 | 0 | 0 | 4 |
| out_42 | recent_decode | 96 | 15 | 2 | 26 | 25 | 21 | 1 | 0 | 0 | 0 | 4 |
| out_42 | c8_always_decode | 96 | 9 | 2 | 25 | 26 | 22 | 0 | 0 | 0 | 0 | 4 |
| out_42 | c8_early | 96 | 15 | 2 | 25 | 25 | 21 | 0 | 0 | 0 | 0 | 4 |
| out_42 | c8_turn_decode | 96 | 14 | 2 | 25 | 25 | 21 | 0 | 0 | 0 | 0 | 4 |
| out_42 | sham_decode | 96 | 15 | 2 | 25 | 25 | 21 | 0 | 0 | 0 | 0 | 4 |
