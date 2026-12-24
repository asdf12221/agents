"""Attention-MLP Feedback Imbalance Mechanistic Studies & Flow Matching Transfer."""

from __future__ import annotations

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
_LAB = _ROOT / "experiments" / "histoflow_h123"
for _p in (str(_ROOT), str(_LAB)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

STAGES = {
    "smoke": (2, 2051101),    # 2 seeds * 8 cells = 16 pairs/layout
    "pilot": (16, 2051102),   # 16 seeds * 8 cells = 128 pairs/layout
    "main": (32, 2051103),    # 32 seeds * 8 cells = 256 pairs/layout
}

LAYOUTS = ("wide", "back")

FEEDBACK_FEATURE_NAMES = (
    "margin_abs",
    "attn_dmargin",
    "mlp_dmargin",
    "opp_sign_ratio",
    "net_gain_ratio",
    "attn_norm",
    "mlp_norm",
    "cos_attn_mlp",
    "mlp_to_attn_norm",
    "post_attn_margin_abs",
)
