"""Step-response performance metrics."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import List, Optional, Sequence


@dataclass
class StepMetrics:
    """Metrics for a step response toward ``setpoint``.

    Times are relative to the first sample.  ``rise_time`` and
    ``settling_time`` are ``None`` when the response never reaches the
    relevant band within the recorded horizon.
    """

    rise_time: Optional[float]
    overshoot_percent: float
    peak_value: float
    peak_time: float
    settling_time: Optional[float]
    steady_state_error: float
    final_value: float
    iae: float
    ise: float
    itae: float

    def to_dict(self) -> dict:
        return asdict(self)


def _crossing_time(t: Sequence[float], y: Sequence[float],
                   level: float, rising: bool) -> Optional[float]:
    """First interpolated time at which ``y`` crosses ``level``."""
    for i in range(1, len(t)):
        y_prev, y_now = y[i - 1], y[i]
        crossed = (y_prev < level <= y_now) if rising else (y_prev > level >= y_now)
        if crossed:
            if y_now == y_prev:
                return t[i]
            frac = (level - y_prev) / (y_now - y_prev)
            return t[i - 1] + frac * (t[i] - t[i - 1])
    # Already at/past the level at the first sample.
    if (rising and y[0] >= level) or (not rising and y[0] <= level):
        return t[0]
    return None


def _trapz(t: Sequence[float], values: Sequence[float]) -> float:
    total = 0.0
    for i in range(1, len(t)):
        total += 0.5 * (values[i - 1] + values[i]) * (t[i] - t[i - 1])
    return total


def step_metrics(t: Sequence[float], y: Sequence[float],
                 setpoint: float = 1.0,
                 initial: Optional[float] = None,
                 settling_band: float = 0.02) -> StepMetrics:
    """Compute step-response metrics for series ``y`` sampled at ``t``.

    ``initial`` defaults to ``y[0]``; the step size is
    ``setpoint - initial``.  Rise time is the 10%-to-90% time of the
    step, overshoot is relative to the step size, and settling uses a
    ``settling_band`` fraction (default 2%) of the step size around
    the setpoint.  IAE/ISE/ITAE integrate the tracking error with the
    trapezoidal rule (ITAE weights by time since the first sample).
    """
    t = [float(v) for v in t]
    y = [float(v) for v in y]
    if len(t) != len(y):
        raise ValueError("t and y must have the same length")
    if len(t) < 2:
        raise ValueError("need at least two samples")
    if any(not math.isfinite(v) for v in t + y):
        raise ValueError("t and y must contain only finite values")
    if any(t[i] <= t[i - 1] for i in range(1, len(t))):
        raise ValueError("t must be strictly increasing")
    setpoint = float(setpoint)
    if not math.isfinite(setpoint):
        raise ValueError("setpoint must be finite")
    if not (0.0 < settling_band < 1.0):
        raise ValueError("settling_band must be between 0 and 1")
    if initial is None:
        initial = y[0]
    initial = float(initial)
    step = setpoint - initial
    if step == 0:
        raise ValueError("setpoint must differ from the initial value")
    rising = step > 0
    t0 = t[0]

    # Peak in the direction of the step.
    if rising:
        peak_index = max(range(len(y)), key=lambda i: y[i])
        overshoot = max(0.0, (y[peak_index] - setpoint) / abs(step) * 100.0)
    else:
        peak_index = min(range(len(y)), key=lambda i: y[i])
        overshoot = max(0.0, (setpoint - y[peak_index]) / abs(step) * 100.0)

    t10 = _crossing_time(t, y, initial + 0.1 * step, rising)
    t90 = _crossing_time(t, y, initial + 0.9 * step, rising)
    rise_time = None
    if t10 is not None and t90 is not None:
        rise_time = max(0.0, t90 - t10)

    band = settling_band * abs(step)
    last_outside: Optional[int] = None
    for i, value in enumerate(y):
        if abs(value - setpoint) > band:
            last_outside = i
    if last_outside is None:
        settling_time: Optional[float] = 0.0
    elif last_outside == len(y) - 1:
        settling_time = None
    else:
        # Interpolate the band-edge crossing between the last sample
        # outside the band and the next sample inside it.
        i = last_outside
        edge = setpoint + band if y[i] > setpoint else setpoint - band
        if y[i + 1] == y[i]:
            settling_time = t[i + 1] - t0
        else:
            frac = (edge - y[i]) / (y[i + 1] - y[i])
            settling_time = t[i] + frac * (t[i + 1] - t[i]) - t0

    errors = [setpoint - value for value in y]
    iae = _trapz(t, [abs(e) for e in errors])
    ise = _trapz(t, [e * e for e in errors])
    itae = _trapz(t, [(ti - t0) * abs(e) for ti, e in zip(t, errors)])

    return StepMetrics(
        rise_time=rise_time,
        overshoot_percent=overshoot,
        peak_value=y[peak_index],
        peak_time=t[peak_index] - t0,
        settling_time=settling_time,
        steady_state_error=setpoint - y[-1],
        final_value=y[-1],
        iae=iae,
        ise=ise,
        itae=itae,
    )
