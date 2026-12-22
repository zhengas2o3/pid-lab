"""Command-line interface: ``pid-lab demo|simulate|tune|compare``."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional, Sequence

from . import __version__
from .controller import PIDController
from .metrics import StepMetrics
from .plants import FOPDT, FirstOrderLag, Integrator, SecondOrder
from .plot import ascii_plot
from .simulate import compare_tunings, simulate_closed_loop
from .tuning import CANONICAL_METHODS, tune


def _fmt(value: Optional[float], digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _print_metrics(metrics: StepMetrics) -> None:
    print(f"  rise time (10-90%) : {_fmt(metrics.rise_time)} s")
    print(f"  overshoot          : {metrics.overshoot_percent:.2f} %")
    print(f"  peak               : {metrics.peak_value:.4f} at {metrics.peak_time:.2f} s")
    print(f"  settling time (2%) : {_fmt(metrics.settling_time)} s")
    print(f"  steady-state error : {metrics.steady_state_error:.6f}")
    print(f"  IAE / ISE / ITAE   : {metrics.iae:.4f} / {metrics.ise:.4f} / {metrics.itae:.4f}")


def _parse_manual(text: Optional[str]):
    if text is None:
        return None
    parts = text.split(",")
    if len(parts) != 3:
        raise ValueError("--manual must be 'kp,ki,kd'")
    try:
        return tuple(float(p) for p in parts)
    except ValueError:
        raise ValueError("--manual must be numeric 'kp,ki,kd'") from None


def _cmd_demo(args) -> int:
    plant = FOPDT(gain=1.0, tau=5.0, dead_time=1.0)
    result = tune("imc", 1.0, 5.0, 1.0)
    controller = PIDController(
        kp=result.kp, ki=result.ki, kd=result.kd, sample_time=args.dt,
        derivative_on_measurement=True,
    )
    sim = simulate_closed_loop(plant, controller, setpoint=1.0,
                               duration=args.duration, dt=args.dt)
    print("pid-lab demo: IMC-tuned PID on FOPDT plant K=1, tau=5 s, L=1 s")
    print(f"  Kc={result.kc:.4f}  Ti={result.ti:.4f} s  Td={result.td:.4f} s")
    print(f"  kp={result.kp:.4f}  ki={result.ki:.4f}  kd={result.kd:.4f}")
    print(ascii_plot(sim.t, sim.y, setpoint=1.0, title="step response"))
    print("metrics:")
    _print_metrics(sim.metrics())
    print()
    print("tuning comparison (same plant):")
    _print_comparison(compare_tunings(duration=args.duration, dt=args.dt))
    return 0


def _print_comparison(rows) -> None:
    header = (f"{'method':<16} {'kp':>7} {'ki':>7} {'kd':>7} "
              f"{'overshoot%':>10} {'settle':>8} {'IAE':>8} {'ITAE':>8}")
    print(header)
    print("-" * len(header))
    for row in rows:
        m = row.metrics
        print(f"{row.name:<16} {row.kp:7.3f} {row.ki:7.3f} {row.kd:7.3f} "
              f"{m.overshoot_percent:10.2f} {_fmt(m.settling_time, 2):>8} "
              f"{m.iae:8.3f} {m.itae:8.3f}")


def _build_plant(args):
    if args.plant == "first-order":
        return FirstOrderLag(gain=args.gain, tau=args.tau)
    if args.plant == "second-order":
        return SecondOrder(gain=args.gain, wn=args.wn, zeta=args.zeta)
    if args.plant == "integrator":
        return Integrator(gain=args.gain)
    return FOPDT(gain=args.gain, tau=args.tau, dead_time=args.dead_time)


def _cmd_simulate(args) -> int:
    plant = _build_plant(args)
    controller = PIDController(
        kp=args.kp, ki=args.ki, kd=args.kd, sample_time=args.dt,
        output_limits=(args.output_min, args.output_max),
        derivative_on_measurement=not args.derivative_on_error,
    )
    sim = simulate_closed_loop(plant, controller, setpoint=args.setpoint,
                               duration=args.duration, dt=args.dt)
    if args.json:
        payload = {
            "plant": args.plant,
            "gains": {"kp": args.kp, "ki": args.ki, "kd": args.kd},
            **sim.to_dict(include_series=not args.no_series),
        }
        print(json.dumps(payload, indent=2))
        return 0
    print(f"simulate: {args.plant} plant, kp={args.kp} ki={args.ki} kd={args.kd}, "
          f"setpoint={args.setpoint}")
    if not args.no_plot:
        print(ascii_plot(sim.t, sim.y, setpoint=args.setpoint,
                         title="step response"))
    print("metrics:")
    _print_metrics(sim.metrics())
    return 0


def _cmd_tune(args) -> int:
    methods = list(CANONICAL_METHODS) if args.method == "all" else [args.method]
    results = [
        tune(m, args.gain, args.tau, args.dead_time, args.type,
             args.lambda_ if m == "imc" else None)
        for m in methods
    ]
    if args.json:
        print(json.dumps([r.to_dict() for r in results], indent=2))
        return 0
    print(f"FOPDT plant: K={args.gain} tau={args.tau} L={args.dead_time} "
          f"({args.type.upper()})")
    header = (f"{'method':<16} {'Kc':>8} {'Ti':>8} {'Td':>8} "
              f"{'kp':>8} {'ki':>8} {'kd':>8}")
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r.method:<16} {r.kc:8.4f} {_fmt(r.ti):>8} {r.td:8.4f} "
              f"{r.kp:8.4f} {r.ki:8.4f} {r.kd:8.4f}")
    return 0


def _cmd_compare(args) -> int:
    methods = (list(CANONICAL_METHODS) if args.methods == "all"
               else [m.strip() for m in args.methods.split(",") if m.strip()])
    rows = compare_tunings(
        k=args.gain, tau=args.tau, dead_time=args.dead_time,
        methods=methods, controller_type=args.type, lambda_=args.lambda_,
        manual=_parse_manual(args.manual), setpoint=args.setpoint,
        duration=args.duration, dt=args.dt,
    )
    if args.json:
        print(json.dumps([r.to_dict() for r in rows], indent=2))
        return 0
    print(f"compare tunings on FOPDT K={args.gain} tau={args.tau} "
          f"L={args.dead_time} ({args.type.upper()}), setpoint={args.setpoint}")
    _print_comparison(rows)
    best = min(rows, key=lambda r: r.metrics.iae)
    print(f"lowest IAE: {best.name} ({best.metrics.iae:.3f})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pid-lab",
        description="PID controller simulation and tuning toolkit.",
    )
    parser.add_argument("--version", action="version",
                        version=f"pid-lab {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("demo", help="IMC-tuned demo with plot and comparison")
    p.add_argument("--duration", type=float, default=40.0)
    p.add_argument("--dt", type=float, default=0.05)
    p.set_defaults(func=_cmd_demo)

    p = sub.add_parser("simulate", help="closed-loop step simulation")
    p.add_argument("--plant", choices=["first-order", "second-order",
                                       "integrator", "fopdt"],
                   default="fopdt")
    p.add_argument("--gain", type=float, default=1.0, help="plant gain K")
    p.add_argument("--tau", type=float, default=5.0, help="time constant (s)")
    p.add_argument("--dead-time", type=float, default=1.0)
    p.add_argument("--wn", type=float, default=1.0,
                   help="natural frequency (second-order)")
    p.add_argument("--zeta", type=float, default=0.7,
                   help="damping ratio (second-order)")
    p.add_argument("--kp", type=float, default=1.0)
    p.add_argument("--ki", type=float, default=0.2)
    p.add_argument("--kd", type=float, default=0.0)
    p.add_argument("--setpoint", type=float, default=1.0)
    p.add_argument("--duration", type=float, default=40.0)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--output-min", type=float, default=None)
    p.add_argument("--output-max", type=float, default=None)
    p.add_argument("--derivative-on-error", action="store_true",
                   help="differentiate error instead of measurement")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--no-series", action="store_true",
                   help="with --json, omit the t/y/u series")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_simulate)

    p = sub.add_parser("tune", help="tuning rules for an FOPDT plant")
    p.add_argument("--method", choices=[*CANONICAL_METHODS, "all"],
                   default="all")
    p.add_argument("--gain", type=float, default=1.0)
    p.add_argument("--tau", type=float, default=5.0)
    p.add_argument("--dead-time", type=float, default=1.0)
    p.add_argument("--lambda", dest="lambda_", type=float, default=None,
                   help="IMC closed-loop time constant")
    p.add_argument("--type", choices=["p", "pi", "pid"], default="pid")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_tune)

    p = sub.add_parser("compare", help="simulate several tunings side by side")
    p.add_argument("--gain", type=float, default=1.0)
    p.add_argument("--tau", type=float, default=5.0)
    p.add_argument("--dead-time", type=float, default=1.0)
    p.add_argument("--methods", default="all",
                   help="'all' or comma list, e.g. imc,ziegler-nichols")
    p.add_argument("--lambda", dest="lambda_", type=float, default=None)
    p.add_argument("--type", choices=["p", "pi", "pid"], default="pid")
    p.add_argument("--manual", default=None, help="extra gains 'kp,ki,kd'")
    p.add_argument("--setpoint", type=float, default=1.0)
    p.add_argument("--duration", type=float, default=40.0)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_compare)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
