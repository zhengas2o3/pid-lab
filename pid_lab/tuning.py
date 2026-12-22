"""Classical PID tuning rules for FOPDT plants.

All rules take a first-order-plus-dead-time model
``G(s) = K e^(-L s) / (tau s + 1)`` and return ISA-form parameters
``(Kc, Ti, Td)`` together with the equivalent parallel gains
``(kp, ki, kd)`` where ``ki = Kc / Ti`` and ``kd = Kc * Td``.

Implemented rules:

- ``ziegler-nichols``: open-loop reaction-curve rules.
- ``cohen-coon``: Cohen-Coon rules (better for larger dead times).
- ``imc``: internal-model-control (lambda) tuning.  ``lambda_`` is
  the desired closed-loop time constant; by default
  ``max(L, 0.25 * tau)``.  Larger lambda gives a slower, more robust
  loop.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Optional


@dataclass
class TuningResult:
    method: str
    controller_type: str
    kc: float
    ti: Optional[float]   # None for P-only
    td: float
    kp: float
    ki: float
    kd: float

    def to_dict(self) -> dict:
        return asdict(self)


def _validate(k: float, tau: float, dead_time: float,
              controller_type: str, need_dead_time: bool) -> None:
    for name, value in (("gain", k), ("tau", tau), ("dead_time", dead_time)):
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite")
    if k <= 0:
        raise ValueError("gain K must be positive for these tuning rules")
    if tau <= 0:
        raise ValueError("tau must be positive")
    if dead_time < 0:
        raise ValueError("dead_time must be non-negative")
    if need_dead_time and dead_time == 0:
        raise ValueError(
            "this tuning rule requires a positive dead time; "
            "use IMC for a plant without dead time"
        )
    if controller_type not in ("p", "pi", "pid"):
        raise ValueError("controller_type must be 'p', 'pi' or 'pid'")


def _result(method: str, controller_type: str, kc: float,
            ti: Optional[float], td: float) -> TuningResult:
    if controller_type == "p":
        ti, td = None, 0.0
    elif controller_type == "pi":
        td = 0.0
    ki = 0.0 if ti is None else kc / ti
    return TuningResult(method=method, controller_type=controller_type,
                        kc=kc, ti=ti, td=td, kp=kc, ki=ki, kd=kc * td)


def ziegler_nichols(k: float, tau: float, dead_time: float,
                    controller_type: str = "pid") -> TuningResult:
    """Ziegler-Nichols reaction-curve tuning.

    PID: ``Kc = 1.2 tau/(K L)``, ``Ti = 2L``, ``Td = 0.5L``.
    PI:  ``Kc = 0.9 tau/(K L)``, ``Ti = L/0.3``.
    P:   ``Kc = tau/(K L)``.
    """
    _validate(k, tau, dead_time, controller_type, need_dead_time=True)
    ratio = tau / (k * dead_time)
    if controller_type == "p":
        return _result("ziegler-nichols", "p", ratio, None, 0.0)
    if controller_type == "pi":
        return _result("ziegler-nichols", "pi", 0.9 * ratio,
                       dead_time / 0.3, 0.0)
    return _result("ziegler-nichols", "pid", 1.2 * ratio,
                   2.0 * dead_time, 0.5 * dead_time)


def cohen_coon(k: float, tau: float, dead_time: float,
               controller_type: str = "pid") -> TuningResult:
    """Cohen-Coon tuning, with ``r = L / tau``.

    PID: ``Kc = (tau/(K L))(4/3 + r/4)``,
         ``Ti = L (32 + 6r)/(13 + 8r)``, ``Td = 4L/(11 + 2r)``.
    PI:  ``Kc = (tau/(K L))(0.9 + r/12)``,
         ``Ti = L (30 + 3r)/(9 + 20r)``.
    P:   ``Kc = (tau/(K L))(1 + r/3)``.
    """
    _validate(k, tau, dead_time, controller_type, need_dead_time=True)
    r = dead_time / tau
    base = tau / (k * dead_time)
    if controller_type == "p":
        return _result("cohen-coon", "p", base * (1.0 + r / 3.0), None, 0.0)
    if controller_type == "pi":
        kc = base * (0.9 + r / 12.0)
        ti = dead_time * (30.0 + 3.0 * r) / (9.0 + 20.0 * r)
        return _result("cohen-coon", "pi", kc, ti, 0.0)
    kc = base * (4.0 / 3.0 + r / 4.0)
    ti = dead_time * (32.0 + 6.0 * r) / (13.0 + 8.0 * r)
    td = dead_time * 4.0 / (11.0 + 2.0 * r)
    return _result("cohen-coon", "pid", kc, ti, td)


def imc(k: float, tau: float, dead_time: float,
        controller_type: str = "pid",
        lambda_: Optional[float] = None) -> TuningResult:
    """IMC (lambda) tuning.

    PID (Pade approximation of the dead time):
        ``Kc = (tau + L/2) / (K (lambda + L/2))``,
        ``Ti = tau + L/2``, ``Td = tau L / (2 tau + L)``.
    PI:
        ``Kc = tau / (K (lambda + L))``, ``Ti = tau``.
    P uses the PI gain with no integral action.

    ``lambda_`` defaults to ``max(L, 0.25 tau)``.
    """
    _validate(k, tau, dead_time, controller_type, need_dead_time=False)
    if lambda_ is None:
        lam = max(dead_time, 0.25 * tau)
    else:
        lam = float(lambda_)
        if not math.isfinite(lam) or lam <= 0:
            raise ValueError("lambda must be positive")
    if controller_type == "pid":
        kc = (tau + dead_time / 2.0) / (k * (lam + dead_time / 2.0))
        ti = tau + dead_time / 2.0
        td = (tau * dead_time / (2.0 * tau + dead_time)) if dead_time > 0 else 0.0
        return _result("imc", "pid", kc, ti, td)
    kc = tau / (k * (lam + dead_time))
    if controller_type == "p":
        return _result("imc", "p", kc, None, 0.0)
    return _result("imc", "pi", kc, tau, 0.0)


METHODS = {
    "ziegler-nichols": ziegler_nichols,
    "zn": ziegler_nichols,
    "cohen-coon": cohen_coon,
    "cc": cohen_coon,
    "imc": imc,
}

CANONICAL_METHODS = ("ziegler-nichols", "cohen-coon", "imc")


def tune(method: str, k: float, tau: float, dead_time: float,
         controller_type: str = "pid",
         lambda_: Optional[float] = None) -> TuningResult:
    """Dispatch to a tuning rule by name (aliases ``zn``/``cc`` work)."""
    key = str(method).strip().lower()
    if key not in METHODS:
        raise ValueError(
            f"unknown tuning method {method!r}; choose from "
            + ", ".join(CANONICAL_METHODS)
        )
    if key == "imc":
        return imc(k, tau, dead_time, controller_type, lambda_)
    if lambda_ is not None:
        raise ValueError("lambda only applies to the IMC method")
    return METHODS[key](k, tau, dead_time, controller_type)
