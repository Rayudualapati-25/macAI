"""Small statistics helpers."""
from __future__ import annotations

import math

Z_95 = 1.959964


def wilson_interval(passed: float, total: int) -> tuple[float, float]:
    """95% range for a pass rate. Unlike rate ± error, it stays sensible with few trials."""
    if total == 0:
        return 0.0, 1.0
    rate, z2 = passed / total, Z_95**2
    centre = rate + z2 / (2 * total)
    margin = Z_95 * math.sqrt(rate * (1 - rate) / total + z2 / (4 * total**2))
    scale = 1 + z2 / total
    return max(0.0, (centre - margin) / scale), min(1.0, (centre + margin) / scale)
