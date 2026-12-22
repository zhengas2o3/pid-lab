"""Dependency-free ASCII plotting for step responses."""

from __future__ import annotations

import math
from typing import Optional, Sequence


def ascii_plot(t: Sequence[float], y: Sequence[float],
               setpoint: Optional[float] = None,
               width: int = 64, height: int = 15,
               title: Optional[str] = None) -> str:
    """Render ``y(t)`` as an ASCII chart (``*`` = output, ``-`` = setpoint)."""
    if len(t) != len(y) or len(t) < 2:
        raise ValueError("t and y must have the same length >= 2")
    if width < 10 or height < 3:
        raise ValueError("width must be >= 10 and height >= 3")
    if any(not math.isfinite(float(v)) for v in list(t) + list(y)):
        raise ValueError("t and y must contain only finite values")

    values = [float(v) for v in y]
    lo = min(values)
    hi = max(values)
    if setpoint is not None:
        lo = min(lo, float(setpoint))
        hi = max(hi, float(setpoint))
    if hi == lo:
        hi = lo + 1.0
    pad = 0.05 * (hi - lo)
    lo -= pad
    hi += pad

    def row_of(value: float) -> int:
        frac = (value - lo) / (hi - lo)
        return height - 1 - int(round(frac * (height - 1)))

    grid = [[" "] * width for _ in range(height)]
    if setpoint is not None:
        r = row_of(float(setpoint))
        grid[r] = ["-"] * width
    n = len(values)
    for col in range(width):
        # Sample the series at this column (nearest index).
        index = int(round(col * (n - 1) / (width - 1)))
        grid[row_of(values[index])][col] = "*"

    lines = []
    if title:
        lines.append(title)
    label_width = 8
    for r in range(height):
        value = hi - (hi - lo) * r / (height - 1)
        label = f"{value:>{label_width}.3f}" if r in (0, height - 1) else " " * label_width
        lines.append(f"{label} |{''.join(grid[r])}")
    lines.append(" " * label_width + " +" + "-" * width)
    axis = f"t: {float(t[0]):.2f} .. {float(t[-1]):.2f}"
    if setpoint is not None:
        axis += f"   setpoint: {float(setpoint):.3f}"
    lines.append(" " * (label_width + 2) + axis)
    return "\n".join(lines)
