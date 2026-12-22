"""Closed-loop / open-loop simulation and tuning comparison."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .controller import PIDController
from .metrics import StepMetrics, step_metrics
from .plants import FOPDT, Plant
from .tuning import CANONICAL_METHODS, TuningResult, tune


@dataclass
class SimulationResult:
    """Aligned time / output / control series.

    ``t`` and ``y`` have ``n + 1`` samples (including ``t = 0``);
    ``u[i]`` is the control applied over ``[t[i], t[i+1]]`` and the
    final entry repeats the last applied control so all three series
    have the same length.
    """

    t: List[float]
    y: List[float]
    u: List[float]
    setpoint: float

    def metrics(self) -> StepMetrics:
        return step_metrics(self.t, self.y, setpoint=self.setpoint)

    def to_dict(self, include_series: bool = True) -> dict:
        data = {"setpoint": self.setpoint, "metrics": self.metrics().to_dict()}
        if include_series:
            data["t"] = self.t
            data["y"] = self.y
            data["u"] = self.u
        return data


def _validate_horizon(duration: float, dt: float) -> int:
    duration = float(duration)
    dt = float(dt)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be positive")
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive")
    steps = int(round(duration / dt))
    if steps < 1:
        raise ValueError("duration must be at least one dt")
    return steps


def simulate_closed_loop(plant: Plant, controller: PIDController,
                         setpoint: float = 1.0, duration: float = 30.0,
                         dt: float = 0.05,
                         reset: bool = True) -> SimulationResult:
    """Simulate a setpoint step in closed loop."""
    steps = _validate_horizon(duration, dt)
    if not math.isfinite(float(setpoint)):
        raise ValueError("setpoint must be finite")
    if reset:
        plant.reset()
        controller.reset()
    t = [0.0]
    y = [plant.output]
    u: List[float] = []
    for i in range(steps):
        control = controller.update(setpoint, plant.output, dt=dt)
        u.append(control)
        plant.step(control, dt)
        t.append((i + 1) * dt)
        y.append(plant.output)
    u.append(u[-1])
    return SimulationResult(t=t, y=y, u=u, setpoint=float(setpoint))


def simulate_open_loop(plant: Plant, input_value: float = 1.0,
                       duration: float = 30.0, dt: float = 0.05,
                       reset: bool = True) -> SimulationResult:
    """Simulate a constant-input (open-loop) step response."""
    steps = _validate_horizon(duration, dt)
    if not math.isfinite(float(input_value)):
        raise ValueError("input_value must be finite")
    if reset:
        plant.reset()
    t = [0.0]
    y = [plant.output]
    u = [float(input_value)] * (steps + 1)
    for i in range(steps):
        plant.step(float(input_value), dt)
        t.append((i + 1) * dt)
        y.append(plant.output)
    return SimulationResult(t=t, y=y, u=u, setpoint=float(input_value))


@dataclass
class ComparisonRow:
    name: str
    tuning: Optional[TuningResult]
    kp: float
    ki: float
    kd: float
    metrics: StepMetrics

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "kp": self.kp,
            "ki": self.ki,
            "kd": self.kd,
            "tuning": None if self.tuning is None else self.tuning.to_dict(),
            "metrics": self.metrics.to_dict(),
        }


def compare_tunings(k: float = 1.0, tau: float = 5.0, dead_time: float = 1.0,
                    methods: Sequence[str] = CANONICAL_METHODS,
                    controller_type: str = "pid",
                    lambda_: Optional[float] = None,
                    manual: Optional[Tuple[float, float, float]] = None,
                    setpoint: float = 1.0, duration: float = 40.0,
                    dt: float = 0.05,
                    output_limits: Tuple[Optional[float], Optional[float]] = (None, None),
                    derivative_on_measurement: bool = True) -> List[ComparisonRow]:
    """Simulate several tunings on the same FOPDT plant and rank nothing.

    Rows are returned in the order requested, with the manual gains
    (``(kp, ki, kd)``) last when supplied.  Sorting by a metric is
    left to the caller.
    """
    if not methods and manual is None:
        raise ValueError("provide at least one method or manual gains")
    rows: List[ComparisonRow] = []
    entries = []
    for method in methods:
        result = tune(method, k, tau, dead_time, controller_type,
                      lambda_ if str(method).lower() == "imc" else None)
        entries.append((result.method, result, result.kp, result.ki, result.kd))
    if manual is not None:
        if len(manual) != 3:
            raise ValueError("manual gains must be a (kp, ki, kd) triple")
        kp, ki, kd = (float(v) for v in manual)
        if not all(math.isfinite(v) for v in (kp, ki, kd)):
            raise ValueError("manual gains must be finite")
        entries.append(("manual", None, kp, ki, kd))
    for name, tuning_result, kp, ki, kd in entries:
        plant = FOPDT(gain=k, tau=tau, dead_time=dead_time)
        controller = PIDController(
            kp=kp, ki=ki, kd=kd, sample_time=dt,
            output_limits=output_limits,
            derivative_on_measurement=derivative_on_measurement,
        )
        sim = simulate_closed_loop(plant, controller, setpoint=setpoint,
                                   duration=duration, dt=dt)
        rows.append(ComparisonRow(name=name, tuning=tuning_result,
                                  kp=kp, ki=ki, kd=kd, metrics=sim.metrics()))
    return rows
