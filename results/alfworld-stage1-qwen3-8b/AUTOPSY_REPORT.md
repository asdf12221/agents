# ALFWorld Stage 1 Autopsy Report (Qwen3-8B)

- **Episodes**: 60 | **Total Steps**: 2100 | **Overall SR**: **0.0%**
- **Drift Steps**: 90.3% (Invalid: 90.1%, Repeat/PingPong Loop: 11.5%)
- **Failure Taxonomy** (among 60 failed episodes): `{'invalid_action_spam': 59, 'stagnation_or_goal_drift': 1}`
- **Median First-Drift Step**: `0.0`

## Per-Task Success Rate
| Task Type | Episodes | SR | Avg Steps |
|---|---:|---:|---:|
| look_at_obj | 9 | 0.0% | 35.00 |
| pick_and_place | 14 | 0.0% | 35.00 |
| pick_clean_then_place | 9 | 0.0% | 35.00 |
| pick_cool_then_place | 11 | 0.0% | 35.00 |
| pick_heat_then_place | 8 | 0.0% | 35.00 |
| pick_two_obj | 9 | 0.0% | 35.00 |

## White-Box Separability & Early-Warning AUC (5-Fold Episode-Grouped, Zero Leakage)
| Layer | Drift @ t (AUC) | Early Warn t-1 (AUC) | Early Warn t-2 (AUC) | Fail Episode (AUC) | cos(invalid, loop) |
|---:|---:|---:|---:|---:|---:|
| L12 | 0.894 | 0.720 | 0.748 | N/A | N/A |
| L16 | 0.893 | 0.713 | 0.745 | N/A | N/A |
| L20 | 0.916 | 0.737 | 0.759 | N/A | N/A |
| L24 | 0.935 | 0.746 | 0.799 | N/A | N/A |
| L28 | 0.912 | 0.730 | 0.777 | N/A | N/A |
| L32 | 0.935 | 0.730 | 0.784 | N/A | N/A |
