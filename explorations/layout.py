"""A. Cross item placement with routing depth. Anchor leaves X coordinates fixed."""

from pollution_run import behavior as collect
from explorations.metrics import behavior as metrics

PRIMARY = {"layout": "depth_by_slot/B", "anchor": "d0/s1_minus_s2/B"}
__all__ = ["PRIMARY", "collect", "metrics"]
