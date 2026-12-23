"""Counterfactual role-conditioned HistoFlow localization (docs/HISTOFLOW_ROLE.md).

Small-model-first implementation (Qwen3-4B & Qwen3-1.7B) with:
- Pre-generation stage-aligned direct attention writes w_{i,l,k}
- Dual-channel representation Z_i = [X_i(q_0), X_i(q) - X_i(q_0)]
- Position-blind primary role-conditioned Flow Matching v_theta(Z_t, t, r, c)
- Antithetic velocity residual (mid & data-end grids) + exact/Hutchinson CNF log-density
- Independent normal calibration split, 4-quadrant attribution, and role-free persistent dominance
"""

ROLE_USE = 0
ROLE_COMPETE = 1

MID_GRID = (0.20, 0.40, 0.60, 0.80)
DATA_GRID = (0.70, 0.80, 0.90, 0.95)

FIELD_TO_ID = {
    "code": 0,
    "flag": 1,
    "mark": 2,
}
