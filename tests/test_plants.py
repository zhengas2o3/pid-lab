import math
import unittest

from pid_lab.plants import FOPDT, FirstOrderLag, Integrator, SecondOrder


class TestFirstOrderLag(unittest.TestCase):
    def test_step_at_tau(self):
        # y(tau) = K*u*(1 - exp(-1))
        plant = FirstOrderLag(gain=3.0, tau=2.0)
        y = plant.step(1.0, dt=2.0)
        self.assertAlmostEqual(y, 3.0 * (1.0 - math.exp(-1.0)), places=12)

    def test_exact_regardless_of_step_split(self):
        one = FirstOrderLag(gain=1.0, tau=1.5)
        many = FirstOrderLag(gain=1.0, tau=1.5)
        y_one = one.step(2.0, dt=3.0)
        y_many = None
        for _ in range(30):
            y_many = many.step(2.0, dt=0.1)
        self.assertAlmostEqual(y_one, y_many, places=10)
        self.assertAlmostEqual(y_one, 2.0 * (1.0 - math.exp(-2.0)), places=10)

    def test_steady_state(self):
        plant = FirstOrderLag(gain=2.5, tau=1.0)
        for _ in range(200):
            y = plant.step(4.0, dt=0.1)
        self.assertAlmostEqual(y, 10.0, places=6)

    def test_reset(self):
        plant = FirstOrderLag(gain=1.0, tau=1.0, y0=0.5)
        plant.step(1.0, dt=1.0)
        plant.reset()
        self.assertEqual(plant.output, 0.0)
        plant.reset(2.0)
        self.assertEqual(plant.output, 2.0)

    def test_validation(self):
        with self.assertRaises(ValueError):
            FirstOrderLag(tau=0.0)
        plant = FirstOrderLag()
        with self.assertRaises(ValueError):
            plant.step(1.0, dt=0.0)


class TestIntegrator(unittest.TestCase):
    def test_ramp(self):
        plant = Integrator(gain=2.0)
        self.assertAlmostEqual(plant.step(3.0, dt=0.5), 3.0)
        self.assertAlmostEqual(plant.step(3.0, dt=0.5), 6.0)
        self.assertAlmostEqual(plant.step(-1.0, dt=1.0), 4.0)

    def test_reset(self):
        plant = Integrator(gain=1.0, y0=1.0)
        plant.step(1.0, dt=1.0)
        plant.reset()
        self.assertEqual(plant.output, 0.0)


class TestSecondOrder(unittest.TestCase):
    def _step_response(self, zeta, wn=1.0, duration=20.0, dt=0.01):
        plant = SecondOrder(gain=1.0, wn=wn, zeta=zeta)
        ys = [0.0]
        for _ in range(int(duration / dt)):
            ys.append(plant.step(1.0, dt))
        return ys

    def test_steady_state(self):
        ys = self._step_response(zeta=0.7)
        self.assertAlmostEqual(ys[-1], 1.0, places=5)

    def test_underdamped_overshoot_formula(self):
        # Peak overshoot fraction = exp(-pi*zeta/sqrt(1-zeta^2))
        zeta = 0.5
        ys = self._step_response(zeta=zeta)
        expected_peak = 1.0 + math.exp(-math.pi * zeta / math.sqrt(1 - zeta ** 2))
        self.assertAlmostEqual(max(ys), expected_peak, delta=0.005)

    def test_critically_damped_no_overshoot(self):
        ys = self._step_response(zeta=1.0)
        self.assertLessEqual(max(ys), 1.0 + 1e-9)
        self.assertAlmostEqual(ys[-1], 1.0, places=5)

    def test_critically_damped_exact_value(self):
        # y(t) = 1 - (1 + wn t) exp(-wn t) for unit step, zeta=1
        plant = SecondOrder(gain=1.0, wn=2.0, zeta=1.0)
        y = plant.step(1.0, dt=0.5)  # wn t = 1
        self.assertAlmostEqual(y, 1.0 - 2.0 * math.exp(-1.0), places=10)

    def test_overdamped_monotone(self):
        ys = self._step_response(zeta=2.0, duration=40.0)
        self.assertTrue(all(b >= a - 1e-12 for a, b in zip(ys, ys[1:])))
        self.assertAlmostEqual(ys[-1], 1.0, places=4)

    def test_undamped_oscillates(self):
        # zeta=0, wn=1: y = 1 - cos(t); at t=pi, y=2
        plant = SecondOrder(gain=1.0, wn=1.0, zeta=0.0)
        y = plant.step(1.0, dt=math.pi)
        self.assertAlmostEqual(y, 2.0, places=9)

    def test_large_step_exact(self):
        # One big exact step equals many small steps.
        one = SecondOrder(gain=2.0, wn=1.3, zeta=0.4)
        many = SecondOrder(gain=2.0, wn=1.3, zeta=0.4)
        y_one = one.step(1.0, dt=2.0)
        for _ in range(200):
            y_many = many.step(1.0, dt=0.01)
        self.assertAlmostEqual(y_one, y_many, places=8)

    def test_gain_scales_output(self):
        plant = SecondOrder(gain=3.0, wn=1.0, zeta=1.0)
        for _ in range(2000):
            y = plant.step(2.0, dt=0.01)
        self.assertAlmostEqual(y, 6.0, places=5)

    def test_validation(self):
        with self.assertRaises(ValueError):
            SecondOrder(wn=0.0)
        with self.assertRaises(ValueError):
            SecondOrder(zeta=-0.1)


class TestFOPDT(unittest.TestCase):
    def test_no_response_during_dead_time(self):
        plant = FOPDT(gain=1.0, tau=2.0, dead_time=1.0)
        for _ in range(10):  # t reaches 1.0
            y = plant.step(1.0, dt=0.1)
        self.assertAlmostEqual(y, 0.0, places=12)

    def test_response_after_dead_time(self):
        # y(L + tau) = K (1 - exp(-1))
        plant = FOPDT(gain=1.0, tau=2.0, dead_time=1.0)
        for _ in range(30):  # t = 3.0 = L + tau
            y = plant.step(1.0, dt=0.1)
        self.assertAlmostEqual(y, 1.0 - math.exp(-1.0), places=9)

    def test_fractional_dead_time_exact(self):
        # L=0.15, dt=0.1: y(0.3) = 1 - exp(-(0.3-0.15)/tau), tau=1
        plant = FOPDT(gain=1.0, tau=1.0, dead_time=0.15)
        for _ in range(3):
            y = plant.step(1.0, dt=0.1)
        self.assertAlmostEqual(y, 1.0 - math.exp(-0.15), places=10)

    def test_zero_dead_time_matches_first_order(self):
        fopdt = FOPDT(gain=2.0, tau=1.5, dead_time=0.0)
        lag = FirstOrderLag(gain=2.0, tau=1.5)
        for u in (1.0, 0.5, 2.0, -1.0):
            self.assertAlmostEqual(fopdt.step(u, dt=0.3),
                                   lag.step(u, dt=0.3), places=12)

    def test_input_change_seen_after_delay(self):
        plant = FOPDT(gain=1.0, tau=1.0, dead_time=0.5)
        for _ in range(20):
            plant.step(1.0, dt=0.1)  # settle near 1
        y_before = plant.output
        # Drop input to 0; output keeps rising for 0.5 s then decays.
        ys = [plant.step(0.0, dt=0.1) for _ in range(5)]
        self.assertGreater(ys[-1], y_before)
        y_later = plant.step(0.0, dt=0.1)
        self.assertLess(y_later, ys[-1])

    def test_reset_clears_delay_line(self):
        plant = FOPDT(gain=1.0, tau=1.0, dead_time=1.0)
        for _ in range(5):
            plant.step(10.0, dt=0.1)
        plant.reset()
        self.assertEqual(plant.output, 0.0)
        self.assertEqual(plant.time, 0.0)
        y = plant.step(0.0, dt=0.5)
        self.assertAlmostEqual(y, 0.0, places=12)

    def test_validation(self):
        with self.assertRaises(ValueError):
            FOPDT(tau=-1.0)
        with self.assertRaises(ValueError):
            FOPDT(dead_time=-0.5)


if __name__ == "__main__":
    unittest.main()
