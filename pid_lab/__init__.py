"""pid-lab: PID controller simulation and tuning toolkit.

Pure Python standard library.  Quick example::

    from pid_lab import FOPDT, PIDController, simulate_closed_loop, tune

    gains = tune("imc", k=1.0, tau=5.0, dead_time=1.0)
    plant = FOPDT(gain=1.0, tau=5.0, dead_time=1.0)
    controller = PIDController(kp=gains.kp, ki=gains.ki, kd=gains.kd,
                               derivative_on_measurement=True)
    result = simulate_closed_loop(plant, controller, duration=40.0)
    print(result.metrics())
"""

from .controller import PIDController
from .metrics import StepMetrics, step_metrics
from .plants import FOPDT, FirstOrderLag, Integrator, Plant, SecondOrder
from .plot import ascii_plot
from .simulate import (
    ComparisonRow,
    SimulationResult,
    compare_tunings,
    simulate_closed_loop,
    simulate_open_loop,
)
from .tuning import TuningResult, cohen_coon, imc, tune, ziegler_nichols

__version__ = "0.1.0"

__all__ = [
    "PIDController",
    "Plant",
    "FirstOrderLag",
    "SecondOrder",
    "Integrator",
    "FOPDT",
    "StepMetrics",
    "step_metrics",
    "TuningResult",
    "tune",
    "ziegler_nichols",
    "cohen_coon",
    "imc",
    "SimulationResult",
    "simulate_closed_loop",
    "simulate_open_loop",
    "ComparisonRow",
    "compare_tunings",
    "ascii_plot",
    "__version__",
]
