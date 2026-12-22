import math
import unittest

from pid_lab.controller import PIDController


class TestPIDBasics(unittest.TestCase):
    def test_proportional_only(self):
        c = PIDController(kp=2.0)
        self.assertAlmostEqual(c.update(3.0, 1.0, dt=0.1), 4.0)

    def test_integral_accumulates(self):
        c = PIDController(kp=0.0, ki=0.5)
        self.assertAlmostEqual(c.update(1.0, 0.0, dt=1.0), 0.5)
        self.assertAlmostEqual(c.update(1.0, 0.0, dt=1.0), 1.0)
        self.assertAlmostEqual(c.integral, 2.0)

    def test_derivative_on_error(self):
        c = PIDController(kp=0.0, ki=0.0, kd=1.0)
        self.assertAlmostEqual(c.update(0.0, 0.0, dt=0.1), 0.0)  # no history
        # error jumps 0 -> 1 in 0.1 s: derivative = 10
        self.assertAlmostEqual(c.update(1.0, 0.0, dt=0.1), 10.0)

    def test_derivative_on_measurement_avoids_kick(self):
        c = PIDController(kp=0.0, ki=0.0, kd=1.0,
                          derivative_on_measurement=True)
        c.update(0.0, 0.0, dt=0.1)
        # setpoint step, measurement unchanged: no derivative kick
        self.assertAlmostEqual(c.update(1.0, 0.0, dt=0.1), 0.0)
        # measurement rises 0.2 in 0.1 s: derivative term = -2
        self.assertAlmostEqual(c.update(1.0, 0.2, dt=0.1), -2.0)

    def test_default_sample_time(self):
        c = PIDController(kp=0.0, ki=1.0, sample_time=0.25)
        self.assertAlmostEqual(c.update(2.0, 0.0), 0.5)

    def test_explicit_dt_overrides_sample_time(self):
        c = PIDController(kp=0.0, ki=1.0, sample_time=0.25)
        self.assertAlmostEqual(c.update(2.0, 0.0, dt=1.0), 2.0)

    def test_combined_terms(self):
        c = PIDController(kp=2.0, ki=1.0, kd=0.5)
        # e=1, integral=0.1, derivative=0 (first sample)
        self.assertAlmostEqual(c.update(1.0, 0.0, dt=0.1), 2.0 + 0.1)
        # e=0.8, integral=0.18, de/dt=(0.8-1)/0.1=-2
        self.assertAlmostEqual(c.update(1.0, 0.2, dt=0.1),
                               1.6 + 0.18 - 1.0)

    def test_reset(self):
        c = PIDController(kp=0.0, ki=1.0)
        c.update(1.0, 0.0, dt=1.0)
        c.reset()
        self.assertEqual(c.integral, 0.0)
        self.assertIsNone(c.last_output)
        self.assertAlmostEqual(c.update(1.0, 0.0, dt=1.0), 1.0)

    def test_from_series_form(self):
        c = PIDController.from_series_form(kc=3.0, ti=4.0, td=1.0)
        self.assertAlmostEqual(c.kp, 3.0)
        self.assertAlmostEqual(c.ki, 0.75)
        self.assertAlmostEqual(c.kd, 3.0)

    def test_from_series_form_no_integral(self):
        c = PIDController.from_series_form(kc=2.0)
        self.assertEqual(c.ki, 0.0)
        self.assertEqual(c.kd, 0.0)

    def test_derivative_filter_attenuates(self):
        raw = PIDController(kp=0.0, kd=1.0)
        filtered = PIDController(kp=0.0, kd=1.0, derivative_filter_tau=0.1)
        for c in (raw, filtered):
            c.update(0.0, 0.0, dt=0.1)
        raw_out = raw.update(1.0, 0.0, dt=0.1)
        filtered_out = filtered.update(1.0, 0.0, dt=0.1)
        # alpha = 0.1/(0.1+0.1) = 0.5, so filtered derivative = 5
        self.assertAlmostEqual(raw_out, 10.0)
        self.assertAlmostEqual(filtered_out, 5.0)

    def test_callable(self):
        c = PIDController(kp=1.0)
        self.assertAlmostEqual(c(2.0, 0.5, dt=0.1), 1.5)


class TestLimitsAntiWindup(unittest.TestCase):
    def test_output_clamped_high(self):
        c = PIDController(kp=10.0, output_limits=(None, 3.0))
        self.assertAlmostEqual(c.update(1.0, 0.0, dt=0.1), 3.0)

    def test_output_clamped_low(self):
        c = PIDController(kp=10.0, output_limits=(-2.0, None))
        self.assertAlmostEqual(c.update(-1.0, 0.0, dt=0.1), -2.0)

    def test_anti_windup_freezes_integral(self):
        c = PIDController(kp=0.0, ki=1.0, output_limits=(None, 1.0))
        for _ in range(5):
            out = c.update(10.0, 0.0, dt=1.0)
            self.assertAlmostEqual(out, 1.0)  # stays at the limit
        self.assertEqual(c.integral, 0.0)      # never wound up

    def test_integration_resumes_after_saturation(self):
        c = PIDController(kp=0.0, ki=1.0, output_limits=(None, 1.0))
        c.update(10.0, 0.0, dt=1.0)
        # small error: output below limit, integral accumulates again
        self.assertAlmostEqual(c.update(0.5, 0.0, dt=1.0), 0.5)
        self.assertAlmostEqual(c.integral, 0.5)

    def test_anti_windup_low_side(self):
        c = PIDController(kp=0.0, ki=1.0, output_limits=(-1.0, None))
        for _ in range(3):
            self.assertAlmostEqual(c.update(-10.0, 0.0, dt=1.0), -1.0)
        self.assertEqual(c.integral, 0.0)

    def test_integral_unwinds_when_error_reverses(self):
        # Saturated high but error now negative: integration allowed.
        c = PIDController(kp=0.0, ki=1.0, output_limits=(None, 1.0))
        c._integral = 5.0
        out = c.update(0.0, 1.0, dt=1.0)  # e=-1, integral 5->4
        self.assertAlmostEqual(c.integral, 4.0)
        self.assertAlmostEqual(out, 1.0)  # still clamped


class TestControllerValidation(unittest.TestCase):
    def test_bad_sample_time(self):
        with self.assertRaises(ValueError):
            PIDController(sample_time=0.0)

    def test_bad_dt(self):
        c = PIDController()
        with self.assertRaises(ValueError):
            c.update(1.0, 0.0, dt=-0.1)

    def test_inverted_limits(self):
        with self.assertRaises(ValueError):
            PIDController(output_limits=(2.0, -2.0))

    def test_non_finite_gain(self):
        with self.assertRaises(ValueError):
            PIDController(kp=math.inf)

    def test_non_finite_measurement(self):
        c = PIDController()
        with self.assertRaises(ValueError):
            c.update(1.0, math.nan, dt=0.1)

    def test_negative_filter_tau(self):
        with self.assertRaises(ValueError):
            PIDController(derivative_filter_tau=-1.0)

    def test_bad_series_form(self):
        with self.assertRaises(ValueError):
            PIDController.from_series_form(kc=1.0, ti=0.0)
        with self.assertRaises(ValueError):
            PIDController.from_series_form(kc=1.0, td=-1.0)


if __name__ == "__main__":
    unittest.main()
