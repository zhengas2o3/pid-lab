"""Continuous plant models, stepped exactly under zero-order hold.

Each plant exposes ``step(u, dt) -> y`` (apply constant input ``u`` for
``dt`` seconds and return the new output), ``reset()`` and an
``output`` property.  Where a closed-form state transition exists it
is used, so accuracy does not depend on taking tiny steps: the
first-order lag and the FOPDT lag use the exact exponential update,
and the second-order plant uses the analytic 2x2 matrix exponential.
"""

from __future__ import annotations

import math
from typing import List, Tuple


def _finite(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def _check_dt(dt: float) -> float:
    dt = _finite("dt", dt)
    if dt <= 0:
        raise ValueError("dt must be positive")
    return dt


class Plant:
    """Base class documenting the plant interface."""

    def reset(self, y0: float = 0.0) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def step(self, u: float, dt: float) -> float:  # pragma: no cover
        raise NotImplementedError

    @property
    def output(self) -> float:  # pragma: no cover
        raise NotImplementedError


class FirstOrderLag(Plant):
    """``G(s) = K / (tau*s + 1)`` stepped with the exact ZOH update."""

    def __init__(self, gain: float = 1.0, tau: float = 1.0, y0: float = 0.0):
        self.gain = _finite("gain", gain)
        self.tau = _finite("tau", tau)
        if self.tau <= 0:
            raise ValueError("tau must be positive")
        self.reset(y0)

    def reset(self, y0: float = 0.0) -> None:
        self._y = _finite("y0", y0)

    @property
    def output(self) -> float:
        return self._y

    def step(self, u: float, dt: float) -> float:
        u = _finite("u", u)
        dt = _check_dt(dt)
        target = self.gain * u
        self._y = target + (self._y - target) * math.exp(-dt / self.tau)
        return self._y


class Integrator(Plant):
    """``G(s) = K / s``: output ramps at ``K * u`` per second."""

    def __init__(self, gain: float = 1.0, y0: float = 0.0):
        self.gain = _finite("gain", gain)
        self.reset(y0)

    def reset(self, y0: float = 0.0) -> None:
        self._y = _finite("y0", y0)

    @property
    def output(self) -> float:
        return self._y

    def step(self, u: float, dt: float) -> float:
        u = _finite("u", u)
        dt = _check_dt(dt)
        self._y += self.gain * u * dt
        return self._y


class SecondOrder(Plant):
    """``G(s) = K*wn^2 / (s^2 + 2*zeta*wn*s + wn^2)``.

    Stepped with the exact state transition (analytic matrix
    exponential) about the equilibrium ``y = K*u``.
    """

    def __init__(self, gain: float = 1.0, wn: float = 1.0,
                 zeta: float = 0.7, y0: float = 0.0, v0: float = 0.0):
        self.gain = _finite("gain", gain)
        self.wn = _finite("wn", wn)
        self.zeta = _finite("zeta", zeta)
        if self.wn <= 0:
            raise ValueError("wn must be positive")
        if self.zeta < 0:
            raise ValueError("zeta must be non-negative")
        self._v0 = _finite("v0", v0)
        self.reset(y0)

    def reset(self, y0: float = 0.0) -> None:
        self._y = _finite("y0", y0)
        self._v = self._v0

    @property
    def output(self) -> float:
        return self._y

    @property
    def velocity(self) -> float:
        return self._v

    def _transition(self, dt: float) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        wn, zeta = self.wn, self.zeta
        if zeta < 1.0 - 1e-12:
            wd = wn * math.sqrt(1.0 - zeta * zeta)
            a = zeta * wn
            e = math.exp(-a * dt)
            c, s = math.cos(wd * dt), math.sin(wd * dt)
            return (
                (e * (c + a / wd * s), e * s / wd),
                (e * (-(wn * wn) / wd * s), e * (c - a / wd * s)),
            )
        if zeta > 1.0 + 1e-12:
            disc = math.sqrt(zeta * zeta - 1.0)
            r1 = -wn * (zeta - disc)
            r2 = -wn * (zeta + disc)
            e1, e2 = math.exp(r1 * dt), math.exp(r2 * dt)
            # expm(A dt) = (e1 (A - r2 I) - e2 (A - r1 I)) / (r1 - r2)
            a11, a12 = 0.0, 1.0
            a21, a22 = -wn * wn, -2.0 * zeta * wn
            denom = r1 - r2
            return (
                ((e1 * (a11 - r2) - e2 * (a11 - r1)) / denom,
                 (e1 * a12 - e2 * a12) / denom),
                ((e1 * a21 - e2 * a21) / denom,
                 (e1 * (a22 - r2) - e2 * (a22 - r1)) / denom),
            )
        # Critically damped: expm = e^(r dt) (I + (A - r I) dt), r = -wn.
        r = -wn
        e = math.exp(r * dt)
        return (
            (e * (1.0 - r * dt), e * dt),
            (e * (-(wn * wn) * dt), e * (1.0 + (-2.0 * wn - r) * dt)),
        )

    def step(self, u: float, dt: float) -> float:
        u = _finite("u", u)
        dt = _check_dt(dt)
        equilibrium = self.gain * u
        dy = self._y - equilibrium
        dv = self._v
        (m11, m12), (m21, m22) = self._transition(dt)
        self._y = equilibrium + m11 * dy + m12 * dv
        self._v = m21 * dy + m22 * dv
        return self._y


class FOPDT(Plant):
    """First-order plus dead time: ``G(s) = K e^(-L s) / (tau s + 1)``.

    The input history is kept as constant segments, so a dead time
    that is not a multiple of ``dt`` is handled exactly: the lag is
    integrated over sub-intervals split at delayed-input switch
    points.  The input before ``t = 0`` is ``initial_input``.
    """

    def __init__(self, gain: float = 1.0, tau: float = 1.0,
                 dead_time: float = 0.0, y0: float = 0.0,
                 initial_input: float = 0.0):
        self.gain = _finite("gain", gain)
        self.tau = _finite("tau", tau)
        self.dead_time = _finite("dead_time", dead_time)
        if self.tau <= 0:
            raise ValueError("tau must be positive")
        if self.dead_time < 0:
            raise ValueError("dead_time must be non-negative")
        self.initial_input = _finite("initial_input", initial_input)
        self._y0 = _finite("y0", y0)
        self.reset(y0)

    def reset(self, y0: float = None) -> None:
        self._y = self._y0 if y0 is None else _finite("y0", y0)
        self._time = 0.0
        self._segments: List[Tuple[float, float, float]] = []

    @property
    def output(self) -> float:
        return self._y

    @property
    def time(self) -> float:
        return self._time

    def _delayed_pieces(self, start: float, end: float):
        """Yield (length, u) pieces of the delayed input on [start, end]."""
        cursor = start
        if cursor < 0.0:
            piece_end = min(end, 0.0)
            yield piece_end - cursor, self.initial_input
            cursor = piece_end
        for seg_start, seg_end, u in self._segments:
            if seg_end <= cursor:
                continue
            if seg_start >= end:
                break
            piece_start = max(cursor, seg_start)
            piece_end = min(end, seg_end)
            if piece_end > piece_start:
                if piece_start > cursor:  # gap (should not happen)
                    yield piece_start - cursor, self.initial_input
                yield piece_end - piece_start, u
                cursor = piece_end
            if cursor >= end:
                break
        if cursor < end:
            yield end - cursor, self.initial_input

    def step(self, u: float, dt: float) -> float:
        u = _finite("u", u)
        dt = _check_dt(dt)
        self._segments.append((self._time, self._time + dt, u))
        delayed_start = self._time - self.dead_time
        delayed_end = delayed_start + dt
        for length, delayed_u in self._delayed_pieces(delayed_start, delayed_end):
            if length <= 0:
                continue
            target = self.gain * delayed_u
            self._y = target + (self._y - target) * math.exp(-length / self.tau)
        self._time += dt
        # Prune history that can no longer be seen through the delay.
        horizon = self._time - self.dead_time
        self._segments = [s for s in self._segments if s[1] > horizon]
        return self._y


PLANT_TYPES = {
    "first-order": FirstOrderLag,
    "second-order": SecondOrder,
    "integrator": Integrator,
    "fopdt": FOPDT,
}
