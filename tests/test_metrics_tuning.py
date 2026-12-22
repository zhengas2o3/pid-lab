import math
import unittest

from pid_lab.metrics import step_metrics
from pid_lab.tuning import cohen_coon, imc, tune, ziegler_nichols


class TestStepMetrics(unittest.TestCase):
    def test_synthetic_series_hand_values(self):
        # y = 0, .5, 1.1, 1, 1 at t = 0..4, setpoint 1 (hand-checked).
        m = step_metrics([0, 1, 2, 3, 4], [0.0, 0.5, 1.1, 1.0, 1.0],
                         setpoint=1.0)
        self.assertAlmostEqual(m.overshoot_percent, 10.0)
        self.assertAlmostEqual(m.peak_value, 1.1)
        self.assertAlmostEqual(m.peak_time, 2.0)
        # t10 = 0.2, t90 = 1 + 0.4/0.6
        self.assertAlmostEqual(m.rise_time, (1 + 0.4 / 0.6) - 0.2)
        # last outside 2% band at t=2 (y=1.1); crossing 1.02 at t=2.8
        self.assertAlmostEqual(m.settling_time, 2.8)
        self.assertAlmostEqual(m.steady_state_error, 0.0)
        self.assertAlmostEqual(m.iae, 1.1)
        self.assertAlmostEqual(m.ise, 0.76)
        self.assertAlmostEqual(m.itae, 0.7)

    def test_no_overshoot(self):
        m = step_metrics([0, 1, 2, 3], [0.0, 0.5, 0.9, 0.99], setpoint=1.0)
        self.assertEqual(m.overshoot_percent, 0.0)
        self.assertAlmostEqual(m.steady_state_error, 0.01)

    def test_never_settles(self):
        m = step_metrics([0, 1, 2], [0.0, 0.5, 0.8], setpoint=1.0)
        self.assertIsNone(m.settling_time)
        self.assertIsNone(m.rise_time)  # never reaches 90%

    def test_negative_step(self):
        m = step_metrics([0, 1, 2, 3], [2.0, 1.0, -0.2, 0.0], setpoint=0.0)
        # step size 2, undershoot 0.2 below setpoint -> 10%
        self.assertAlmostEqual(m.overshoot_percent, 10.0)
        self.assertAlmostEqual(m.peak_value, -0.2)

    def test_first_order_analytic_iae(self):
        # y = 1-exp(-t), e = exp(-t); IAE over [0, T] = 1-exp(-T)
        dt, duration = 0.001, 5.0
        t = [i * dt for i in range(int(duration / dt) + 1)]
        y = [1.0 - math.exp(-ti) for ti in t]
        m = step_metrics(t, y, setpoint=1.0)
        self.assertAlmostEqual(m.iae, 1.0 - math.exp(-duration), delta=1e-5)
        # rise time 10-90% = tau * ln(9)
        self.assertAlmostEqual(m.rise_time, math.log(9.0), delta=0.01)
        # settling (2%) = tau * ln(50)
        self.assertAlmostEqual(m.settling_time, math.log(50.0), delta=0.01)

    def test_time_offset_ignored(self):
        m1 = step_metrics([0, 1, 2], [0.0, 1.1, 1.0], setpoint=1.0)
        m2 = step_metrics([10, 11, 12], [0.0, 1.1, 1.0], setpoint=1.0)
        self.assertAlmostEqual(m1.itae, m2.itae)
        self.assertAlmostEqual(m1.settling_time, m2.settling_time)
        self.assertAlmostEqual(m1.peak_time, m2.peak_time)

    def test_validation(self):
        with self.assertRaises(ValueError):
            step_metrics([0, 1], [0.0], setpoint=1.0)
        with self.assertRaises(ValueError):
            step_metrics([0], [0.0], setpoint=1.0)
        with self.assertRaises(ValueError):
            step_metrics([0, 0], [0.0, 1.0], setpoint=1.0)
        with self.assertRaises(ValueError):
            step_metrics([0, 1], [1.0, 1.0], setpoint=1.0)  # zero step
        with self.assertRaises(ValueError):
            step_metrics([0, 1], [0.0, math.nan], setpoint=1.0)


class TestZieglerNichols(unittest.TestCase):
    def test_pid_hand_values(self):
        # K=2, tau=10, L=2: Kc=1.2*10/(2*2)=3, Ti=4, Td=1
        r = ziegler_nichols(2.0, 10.0, 2.0)
        self.assertAlmostEqual(r.kc, 3.0)
        self.assertAlmostEqual(r.ti, 4.0)
        self.assertAlmostEqual(r.td, 1.0)
        self.assertAlmostEqual(r.kp, 3.0)
        self.assertAlmostEqual(r.ki, 0.75)
        self.assertAlmostEqual(r.kd, 3.0)

    def test_pi_and_p(self):
        pi = ziegler_nichols(1.0, 5.0, 1.0, "pi")
        self.assertAlmostEqual(pi.kc, 4.5)
        self.assertAlmostEqual(pi.ti, 1.0 / 0.3)
        self.assertEqual(pi.kd, 0.0)
        p = ziegler_nichols(1.0, 5.0, 1.0, "p")
        self.assertAlmostEqual(p.kc, 5.0)
        self.assertIsNone(p.ti)
        self.assertEqual(p.ki, 0.0)

    def test_requires_dead_time(self):
        with self.assertRaises(ValueError):
            ziegler_nichols(1.0, 5.0, 0.0)


class TestCohenCoon(unittest.TestCase):
    def test_pid_hand_values(self):
        # K=1, tau=5, L=1, r=0.2
        r = cohen_coon(1.0, 5.0, 1.0)
        self.assertAlmostEqual(r.kc, 5.0 * (4.0 / 3.0 + 0.05))
        self.assertAlmostEqual(r.ti, 33.2 / 14.6)
        self.assertAlmostEqual(r.td, 4.0 / 11.4)
        self.assertAlmostEqual(r.ki, r.kc / r.ti)
        self.assertAlmostEqual(r.kd, r.kc * r.td)

    def test_pi_hand_values(self):
        r = cohen_coon(1.0, 5.0, 1.0, "pi")
        self.assertAlmostEqual(r.kc, 5.0 * (0.9 + 0.2 / 12.0))
        self.assertAlmostEqual(r.ti, 30.6 / 13.0)
        self.assertEqual(r.td, 0.0)

    def test_more_aggressive_than_zn_for_small_dead_time(self):
        cc = cohen_coon(1.0, 10.0, 0.5)
        zn = ziegler_nichols(1.0, 10.0, 0.5)
        self.assertGreater(cc.kc, zn.kc)


class TestIMC(unittest.TestCase):
    def test_pid_hand_values_default_lambda(self):
        # K=1, tau=5, L=1, lambda=max(1, 1.25)=1.25
        r = imc(1.0, 5.0, 1.0)
        self.assertAlmostEqual(r.kc, 5.5 / 1.75)
        self.assertAlmostEqual(r.ti, 5.5)
        self.assertAlmostEqual(r.td, 5.0 / 11.0)
        self.assertAlmostEqual(r.ki, r.kc / 5.5)

    def test_explicit_lambda(self):
        r = imc(2.0, 4.0, 1.0, lambda_=2.0)
        self.assertAlmostEqual(r.kc, 4.5 / (2.0 * 2.5))
        self.assertAlmostEqual(r.ti, 4.5)
        self.assertAlmostEqual(r.td, 4.0 / 9.0)

    def test_larger_lambda_is_gentler(self):
        gentle = imc(1.0, 5.0, 1.0, lambda_=5.0)
        aggressive = imc(1.0, 5.0, 1.0, lambda_=0.5)
        self.assertLess(gentle.kc, aggressive.kc)

    def test_zero_dead_time_allowed(self):
        r = imc(1.0, 5.0, 0.0)
        self.assertEqual(r.td, 0.0)
        self.assertAlmostEqual(r.ti, 5.0)

    def test_pi(self):
        r = imc(1.0, 5.0, 1.0, "pi", lambda_=1.0)
        self.assertAlmostEqual(r.kc, 5.0 / 2.0)
        self.assertAlmostEqual(r.ti, 5.0)
        self.assertEqual(r.kd, 0.0)

    def test_bad_lambda(self):
        with self.assertRaises(ValueError):
            imc(1.0, 5.0, 1.0, lambda_=0.0)


class TestTuneDispatch(unittest.TestCase):
    def test_aliases(self):
        self.assertEqual(tune("zn", 1, 5, 1).method, "ziegler-nichols")
        self.assertEqual(tune("cc", 1, 5, 1).method, "cohen-coon")
        self.assertEqual(tune("IMC", 1, 5, 1).method, "imc")

    def test_unknown_method(self):
        with self.assertRaises(ValueError):
            tune("magic", 1, 5, 1)

    def test_lambda_rejected_for_non_imc(self):
        with self.assertRaises(ValueError):
            tune("zn", 1, 5, 1, lambda_=1.0)

    def test_validation(self):
        with self.assertRaises(ValueError):
            tune("imc", 0.0, 5, 1)       # K must be positive
        with self.assertRaises(ValueError):
            tune("imc", 1, -5, 1)        # tau must be positive
        with self.assertRaises(ValueError):
            tune("imc", 1, 5, -1)        # dead time negative
        with self.assertRaises(ValueError):
            tune("imc", 1, 5, 1, controller_type="pd")


if __name__ == "__main__":
    unittest.main()
