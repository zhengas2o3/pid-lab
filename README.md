# pid-lab

[![Python](https://img.shields.io/badge/python-%3E%3D3.9-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen.svg)](pyproject.toml)

A PID controller simulation and tuning toolkit in pure Python (standard
library only, zero third-party dependencies). Simulate closed-loop step
responses, measure them with standard performance metrics, and compare
classical tuning rules — Ziegler–Nichols, Cohen–Coon and IMC — on
first-order-plus-dead-time (FOPDT) plants, from the command line or as a
library.

Plants are stepped with exact zero-order-hold discretizations where a
closed form exists (exponential update for first-order/FOPDT lags,
analytic matrix exponential for the second-order plant), so results stay
accurate even with fairly large sample times. A dead time that is not a
multiple of the sample time is handled exactly by splitting the lag
integration at delayed-input switch points.

## Features

- **Discrete PID controller** (parallel form) with derivative-on-
  measurement option, optional derivative filtering, output saturation
  limits and conditional-integration anti-windup.
- **Plant models**: first-order lag, second-order (`wn`, `zeta`),
  integrator, and FOPDT (first-order plus dead time).
- **Closed-loop and open-loop step simulation** returning aligned
  time/output/control series.
- **Step-response metrics**: 10–90% rise time, percent overshoot, peak,
  2% settling time, steady-state error, IAE, ISE and ITAE.
- **Tuning rules** for FOPDT plants: Ziegler–Nichols reaction curve,
  Cohen–Coon, and IMC (lambda tuning), for P / PI / PID, returning both
  ISA parameters (`Kc`, `Ti`, `Td`) and parallel gains (`kp`, `ki`, `kd`).
- **Compare mode**: simulate several tunings (plus your own manual
  gains) on the same plant and tabulate their metrics.
- **CLI** with `demo`, `simulate`, `tune` and `compare` subcommands,
  `--json` output, and an ASCII step-response plot.
- Input validation throughout, with clear `ValueError`s in the library
  and exit code 2 from the CLI.

## Installation

```bash
git clone https://github.com/zhengas2o3/pid-lab.git
cd pid-lab
pip install .
```

Or run it in place without installing:

```bash
python3 -m pid_lab demo
```

Requires Python 3.9 or newer. There are no third-party dependencies.

## Quickstart

```bash
pid-lab demo
```

```text
pid-lab demo: IMC-tuned PID on FOPDT plant K=1, tau=5 s, L=1 s
  Kc=3.1429  Ti=5.5000 s  Td=0.4545 s
  kp=3.1429  ki=0.5714  kd=1.4286
step response
   1.081 |
         |-------*********************************************************
         |     **
         |    *
         |
         |
         |   *
         |
         |
         |
         |
         |  *
         |
         |**
  -0.051 |
         +----------------------------------------------------------------
          t: 0.00 .. 40.00   setpoint: 1.000
metrics:
  rise time (10-90%) : 1.8431 s
  overshoot          : 2.91 %
  peak               : 1.0291 at 7.00 s
  settling time (2%) : 10.1325 s
  steady-state error : -0.000055
  IAE / ISE / ITAE   : 2.1971 / 1.5598 / 4.7745

tuning comparison (same plant):
method                kp      ki      kd overshoot%   settle      IAE     ITAE
------------------------------------------------------------------------------
ziegler-nichols    6.000   3.000   3.000      67.54     9.85    2.657    5.831
cohen-coon         6.917   3.042   2.427      89.22    12.67    3.289    9.664
imc                3.143   0.571   1.429       2.91    10.13    2.197    4.774
```

The contrast is the point: the classical Ziegler–Nichols and Cohen–Coon
rules are aggressive (large overshoot), while IMC lambda tuning trades a
little speed for a much calmer loop.

More CLI examples:

```bash
# Tuning rules for a plant with K=2, tau=10 s, L=2 s
pid-lab tune --gain 2 --tau 10 --dead-time 2

# Compare tunings, including manual gains, as JSON
pid-lab compare --manual 1,0.2,0 --json

# Simulate a second-order plant with your own gains
pid-lab simulate --plant second-order --wn 1 --zeta 0.5 \
    --kp 2 --ki 1 --kd 0.5 --duration 15

# PI instead of PID, gentler IMC (larger lambda)
pid-lab compare --type pi --lambda 3
```

Library use:

```python
from pid_lab import FOPDT, PIDController, simulate_closed_loop, tune

gains = tune("imc", k=1.0, tau=5.0, dead_time=1.0)
plant = FOPDT(gain=1.0, tau=5.0, dead_time=1.0)
controller = PIDController(
    kp=gains.kp, ki=gains.ki, kd=gains.kd,
    output_limits=(0.0, 10.0),
    derivative_on_measurement=True,
)
result = simulate_closed_loop(plant, controller, setpoint=1.0,
                              duration=40.0, dt=0.05)
metrics = result.metrics()
print(metrics.overshoot_percent, metrics.settling_time, metrics.iae)
```

## Tuning rules

All rules take an FOPDT model `G(s) = K e^(-L s) / (tau s + 1)`.

| Method | PID `Kc` | `Ti` | `Td` |
| --- | --- | --- | --- |
| Ziegler–Nichols | `1.2 tau/(K L)` | `2L` | `0.5L` |
| Cohen–Coon | `(tau/(K L))(4/3 + L/(4 tau))` | `L(32+6r)/(13+8r)`, `r=L/tau` | `4L/(11+2r)` |
| IMC | `(tau+L/2)/(K(lambda+L/2))` | `tau+L/2` | `tau L/(2 tau+L)` |

For IMC, `lambda` is the desired closed-loop time constant and defaults
to `max(L, 0.25 tau)`; increase it for a slower, more robust loop.
Ziegler–Nichols and Cohen–Coon require `L > 0`; IMC also works without
dead time. Parallel gains follow `ki = Kc/Ti`, `kd = Kc*Td`.

## Project structure

```text
pid-lab/
├── pid_lab/
│   ├── __init__.py      # public API
│   ├── __main__.py      # python3 -m pid_lab
│   ├── controller.py    # discrete PID, anti-windup, output limits
│   ├── plants.py        # first/second-order, integrator, FOPDT
│   ├── metrics.py       # rise/overshoot/settling/IAE/ISE/ITAE
│   ├── tuning.py        # Ziegler-Nichols, Cohen-Coon, IMC
│   ├── simulate.py      # closed/open-loop simulation, comparison
│   ├── plot.py          # ASCII step-response plot
│   └── cli.py           # demo / simulate / tune / compare
├── tests/               # unittest suite (96 tests)
├── pyproject.toml
├── LICENSE
└── README.md
```

## Development

```bash
python3 -m unittest discover -s tests
```

The test suite checks hand-computed reference values, including the
first-order step response at `t = tau`, the P-only steady-state error
formula, Ziegler–Nichols/Cohen–Coon/IMC gains for known plants, the
underdamped overshoot formula, and metrics on a synthetic series with
known overshoot and settling time.

## Roadmap

- Relay-feedback (Åström–Hägglund) auto-tuning experiment.
- Setpoint weighting and feedforward terms.
- Disturbance-step and load-rejection metrics.
- CSV export of simulation series.
- Frequency-domain helpers (gain/phase margin) for FOPDT + PID loops.

## License

MIT — see [LICENSE](LICENSE).
