"""Discrete PID controller.

The controller uses the parallel (non-interacting) form

    u(t) = Kp * e(t) + Ki * integral(e dt) + Kd * d/dt

where ``d/dt`` acts on the error by default, or on the measurement
(with a negative sign) when ``derivative_on_measurement`` is enabled.
Derivative-on-measurement avoids the large output spike ("derivative
kick") that otherwise follows a step change in setpoint.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple


def _check_finite(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


class PIDController:
    """A discrete PID controller with anti-windup and output limits.

    Parameters
    ----------
    kp, ki, kd:
        Proportional, integral (per second) and derivative (seconds)
        gains in parallel form.  ``ki = Kc / Ti`` and ``kd = Kc * Td``
        convert from the series/ISA form used by most tuning rules.
    sample_time:
        Default step size in seconds, used when ``update`` is called
        without an explicit ``dt``.
    output_limits:
        ``(low, high)`` saturation limits; either side may be ``None``
        for no limit on that side.
    derivative_on_measurement:
        Differentiate the measurement instead of the error.
    derivative_filter_tau:
        Time constant (seconds) of a first-order low-pass filter on the
        derivative term.  ``0`` disables filtering.
    """

    def __init__(
        self,
        kp: float = 1.0,
        ki: float = 0.0,
        kd: float = 0.0,
        sample_time: float = 0.1,
        output_limits: Tuple[Optional[float], Optional[float]] = (None, None),
        derivative_on_measurement: bool = False,
        derivative_filter_tau: float = 0.0,
    ) -> None:
        self.kp = _check_finite("kp", kp)
        self.ki = _check_finite("ki", ki)
        self.kd = _check_finite("kd", kd)
        self.sample_time = _check_finite("sample_time", sample_time)
        if self.sample_time <= 0:
            raise ValueError("sample_time must be positive")
        if len(output_limits) != 2:
            raise ValueError("output_limits must be a (low, high) pair")
        low, high = output_limits
        self.output_low = None if low is None else _check_finite("output low", low)
        self.output_high = None if high is None else _check_finite("output high", high)
        if (
            self.output_low is not None
            and self.output_high is not None
            and self.output_low > self.output_high
        ):
            raise ValueError("output low limit must not exceed high limit")
        self.derivative_on_measurement = bool(derivative_on_measurement)
        self.derivative_filter_tau = _check_finite(
            "derivative_filter_tau", derivative_filter_tau
        )
        if self.derivative_filter_tau < 0:
            raise ValueError("derivative_filter_tau must be non-negative")
        self.reset()

    @classmethod
    def from_series_form(cls, kc: float, ti: Optional[float] = None,
                         td: float = 0.0, **kwargs) -> "PIDController":
        """Build from ISA/series parameters ``Kc``, ``Ti`` and ``Td``."""
        kc = _check_finite("kc", kc)
        td = _check_finite("td", td)
        if td < 0:
            raise ValueError("td must be non-negative")
        if ti is None:
            ki = 0.0
        else:
            ti = _check_finite("ti", ti)
            if ti <= 0:
                raise ValueError("ti must be positive")
            ki = kc / ti
        return cls(kp=kc, ki=ki, kd=kc * td, **kwargs)

    def reset(self) -> None:
        """Clear integral, derivative and history state."""
        self._integral = 0.0
        self._prev_error: Optional[float] = None
        self._prev_measurement: Optional[float] = None
        self._derivative = 0.0
        self.last_output: Optional[float] = None
        self.last_error: Optional[float] = None

    @property
    def integral(self) -> float:
        """Current value of the integral of error (before ``ki``)."""
        return self._integral

    def _clamp(self, value: float) -> float:
        if self.output_low is not None:
            value = max(self.output_low, value)
        if self.output_high is not None:
            value = min(self.output_high, value)
        return value

    def update(self, setpoint: float, measurement: float,
               dt: Optional[float] = None) -> float:
        """Compute the control output for one sample.

        Anti-windup uses conditional integration: the integral is not
        accumulated while the output is saturated and the error would
        drive it further into saturation.
        """
        setpoint = _check_finite("setpoint", setpoint)
        measurement = _check_finite("measurement", measurement)
        if dt is None:
            dt = self.sample_time
        dt = _check_finite("dt", dt)
        if dt <= 0:
            raise ValueError("dt must be positive")

        error = setpoint - measurement

        # Derivative term (zero on the first sample: no history yet).
        if self.derivative_on_measurement:
            if self._prev_measurement is None:
                raw_derivative = 0.0
            else:
                raw_derivative = -(measurement - self._prev_measurement) / dt
        else:
            if self._prev_error is None:
                raw_derivative = 0.0
            else:
                raw_derivative = (error - self._prev_error) / dt
        if self.derivative_filter_tau > 0:
            alpha = self.derivative_filter_tau / (self.derivative_filter_tau + dt)
            self._derivative = alpha * self._derivative + (1.0 - alpha) * raw_derivative
        else:
            self._derivative = raw_derivative

        proportional = self.kp * error
        derivative = self.kd * self._derivative

        tentative_integral = self._integral + error * dt
        output = proportional + self.ki * tentative_integral + derivative
        clamped = self._clamp(output)

        saturated_high = clamped < output and error > 0
        saturated_low = clamped > output and error < 0
        if saturated_high or saturated_low:
            # Conditional integration: keep the (clamped) output but
            # freeze the integral so it does not wind up further.
            pass
        else:
            self._integral = tentative_integral

        self._prev_error = error
        self._prev_measurement = measurement
        self.last_error = error
        self.last_output = clamped
        return clamped

    __call__ = update

    def components(self) -> dict:
        """Snapshot of controller configuration and state."""
        return {
            "kp": self.kp,
            "ki": self.ki,
            "kd": self.kd,
            "sample_time": self.sample_time,
            "output_limits": (self.output_low, self.output_high),
            "derivative_on_measurement": self.derivative_on_measurement,
            "integral": self._integral,
            "last_output": self.last_output,
            "last_error": self.last_error,
        }
