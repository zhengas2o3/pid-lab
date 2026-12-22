import contextlib
import io
import json
import unittest

from pid_lab import (
    FOPDT,
    FirstOrderLag,
    PIDController,
    ascii_plot,
    compare_tunings,
    simulate_closed_loop,
    simulate_open_loop,
    tune,
)
from pid_lab.cli import main


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class TestSimulation(unittest.TestCase):
    def test_series_lengths_and_start(self):
        sim = simulate_closed_loop(
            FirstOrderLag(1.0, 1.0), PIDController(kp=1.0, ki=1.0),
            duration=2.0, dt=0.1)
        self.assertEqual(len(sim.t), 21)
        self.assertEqual(len(sim.y), 21)
        self.assertEqual(len(sim.u), 21)
        self.assertEqual(sim.t[0], 0.0)
        self.assertEqual(sim.y[0], 0.0)
        self.assertAlmostEqual(sim.t[-1], 2.0)

    def test_p_only_steady_state_error_formula(self):
        # Plant K=2, Kp=3: y_ss = Kp*K/(1+Kp*K) = 6/7, ess = 1/7
        sim = simulate_closed_loop(
            FirstOrderLag(gain=2.0, tau=1.0), PIDController(kp=3.0),
            setpoint=1.0, duration=30.0, dt=0.05)
        self.assertAlmostEqual(sim.y[-1], 6.0 / 7.0, places=6)
        self.assertAlmostEqual(sim.metrics().steady_state_error,
                               1.0 / 7.0, places=6)

    def test_pi_eliminates_steady_state_error(self):
        sim = simulate_closed_loop(
            FOPDT(1.0, 5.0, 1.0),
            PIDController(kp=1.0, ki=0.3, derivative_on_measurement=True),
            duration=60.0, dt=0.05)
        self.assertAlmostEqual(sim.y[-1], 1.0, delta=1e-3)

    def test_imc_loop_settles_with_small_overshoot(self):
        gains = tune("imc", 1.0, 5.0, 1.0)
        sim = simulate_closed_loop(
            FOPDT(1.0, 5.0, 1.0),
            PIDController(kp=gains.kp, ki=gains.ki, kd=gains.kd,
                          derivative_on_measurement=True),
            duration=40.0, dt=0.05)
        m = sim.metrics()
        self.assertLess(m.overshoot_percent, 10.0)
        self.assertIsNotNone(m.settling_time)
        self.assertLess(abs(m.steady_state_error), 1e-3)

    def test_output_limits_respected_in_loop(self):
        sim = simulate_closed_loop(
            FirstOrderLag(1.0, 1.0),
            PIDController(kp=10.0, ki=5.0, output_limits=(0.0, 0.5)),
            duration=10.0, dt=0.05)
        self.assertTrue(all(0.0 <= u <= 0.5 for u in sim.u))

    def test_open_loop(self):
        sim = simulate_open_loop(FirstOrderLag(2.0, 1.0), input_value=1.0,
                                 duration=10.0, dt=0.1)
        self.assertAlmostEqual(sim.y[-1], 2.0, delta=1e-3)
        self.assertTrue(all(u == 1.0 for u in sim.u))

    def test_reset_between_runs(self):
        plant = FirstOrderLag(1.0, 1.0)
        controller = PIDController(kp=1.0, ki=1.0)
        first = simulate_closed_loop(plant, controller, duration=5.0, dt=0.1)
        second = simulate_closed_loop(plant, controller, duration=5.0, dt=0.1)
        self.assertEqual(first.y, second.y)

    def test_validation(self):
        with self.assertRaises(ValueError):
            simulate_closed_loop(FirstOrderLag(), PIDController(),
                                 duration=0.0)
        with self.assertRaises(ValueError):
            simulate_closed_loop(FirstOrderLag(), PIDController(), dt=0.0)


class TestCompare(unittest.TestCase):
    def test_all_methods_plus_manual(self):
        rows = compare_tunings(manual=(1.0, 0.2, 0.0), duration=40.0)
        self.assertEqual([r.name for r in rows],
                         ["ziegler-nichols", "cohen-coon", "imc", "manual"])
        for row in rows:
            self.assertGreater(row.metrics.iae, 0.0)

    def test_imc_less_overshoot_than_zn(self):
        rows = {r.name: r for r in compare_tunings(duration=60.0)}
        self.assertLess(rows["imc"].metrics.overshoot_percent,
                        rows["ziegler-nichols"].metrics.overshoot_percent)

    def test_subset_of_methods(self):
        rows = compare_tunings(methods=["imc"], duration=20.0)
        self.assertEqual(len(rows), 1)

    def test_validation(self):
        with self.assertRaises(ValueError):
            compare_tunings(methods=[])
        with self.assertRaises(ValueError):
            compare_tunings(manual=(1.0, 2.0))


class TestAsciiPlot(unittest.TestCase):
    def test_plot_contains_markers(self):
        text = ascii_plot([0, 1, 2, 3], [0.0, 0.5, 0.9, 1.0],
                          setpoint=1.0, title="resp")
        self.assertIn("resp", text)
        self.assertIn("*", text)
        self.assertIn("-", text)
        self.assertIn("setpoint: 1.000", text)

    def test_plot_validation(self):
        with self.assertRaises(ValueError):
            ascii_plot([0], [0.0])


class TestCLI(unittest.TestCase):
    def test_demo(self):
        code, out, _ = run_cli(["demo"])
        self.assertEqual(code, 0)
        self.assertIn("pid-lab demo", out)
        self.assertIn("overshoot", out)
        self.assertIn("ziegler-nichols", out)

    def test_simulate_text(self):
        code, out, _ = run_cli(["simulate", "--plant", "first-order",
                                "--kp", "2", "--ki", "0.5"])
        self.assertEqual(code, 0)
        self.assertIn("step response", out)
        self.assertIn("IAE", out)

    def test_simulate_json(self):
        code, out, _ = run_cli(["simulate", "--json", "--no-series"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["plant"], "fopdt")
        self.assertIn("overshoot_percent", payload["metrics"])
        self.assertNotIn("t", payload)

    def test_simulate_json_with_series(self):
        code, out, _ = run_cli(["simulate", "--json", "--duration", "1",
                                "--dt", "0.5"])
        payload = json.loads(out)
        self.assertEqual(len(payload["t"]), 3)
        self.assertEqual(len(payload["y"]), 3)

    def test_tune_all_text(self):
        code, out, _ = run_cli(["tune", "--gain", "2", "--tau", "10",
                                "--dead-time", "2"])
        self.assertEqual(code, 0)
        self.assertIn("ziegler-nichols", out)
        self.assertIn("3.0000", out)  # Z-N Kc hand value

    def test_tune_json(self):
        code, out, _ = run_cli(["tune", "--method", "imc", "--json"])
        self.assertEqual(code, 0)
        results = json.loads(out)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["method"], "imc")
        self.assertAlmostEqual(results[0]["kc"], 5.5 / 1.75)

    def test_compare_text_and_manual(self):
        code, out, _ = run_cli(["compare", "--manual", "1,0.2,0"])
        self.assertEqual(code, 0)
        self.assertIn("manual", out)
        self.assertIn("lowest IAE", out)

    def test_compare_json(self):
        code, out, _ = run_cli(["compare", "--methods", "imc,zn", "--json"])
        self.assertEqual(code, 0)
        rows = json.loads(out)
        self.assertEqual([r["name"] for r in rows],
                         ["imc", "ziegler-nichols"])

    def test_invalid_input_exit_code_2(self):
        code, _, err = run_cli(["tune", "--tau", "-1"])
        self.assertEqual(code, 2)
        self.assertIn("error:", err)

    def test_invalid_manual_exit_code_2(self):
        code, _, err = run_cli(["compare", "--manual", "1,2"])
        self.assertEqual(code, 2)
        self.assertIn("error:", err)

    def test_zn_without_dead_time_exit_code_2(self):
        code, _, err = run_cli(["tune", "--method", "ziegler-nichols",
                                "--dead-time", "0"])
        self.assertEqual(code, 2)
        self.assertIn("dead time", err)


if __name__ == "__main__":
    unittest.main()
