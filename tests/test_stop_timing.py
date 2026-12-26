"""Stop-timing calibration and per-stop cost on made-up choices (no data, fast).

    python -m unittest tests.test_stop_timing -v
"""
import unittest

import numpy as np

from pitgenius import simulator
from pitgenius.models import stop_timing
from pitgenius.config import SLICKS


def made_up_rows(theta, tau, n_rows=400, n_laps=50, seed=0):
    """1-stop M-H races: base cost favours a late stop; choices drawn from the logit with theta."""
    rng = np.random.default_rng(seed)
    G = stop_timing.age_feature(n_laps + 5)
    p = np.arange(6, n_laps - 5)
    base = 0.02 * (p - 40.0) ** 2                       # by lap time alone: stop at lap 40
    F = np.zeros((len(p), 3))
    F[:, SLICKS.index("MEDIUM")] = G[p]
    F[:, SLICKS.index("HARD")] = G[n_laps - p]
    C = base + F @ np.array([theta.get(c, 0.0) for c in SLICKS])
    prob = np.exp(-(C - C.min()) / tau)
    prob /= prob.sum()
    return [{"base": base - base.min(), "F": F, "chosen": int(rng.choice(len(p), p=prob))} for _ in range(n_rows)]


def best_stop(row, theta):
    """Cheapest stop lap of a made-up row under theta."""
    C = row["base"] + row["F"] @ np.array([theta.get(c, 0.0) for c in SLICKS])
    return 6 + int(np.argmin(C))


class StopTiming(unittest.TestCase):
    """With one race length, theta and tau trade off (equal likelihood), so the tests check what the
    recommendation uses: the stop lap the fitted costs imply."""

    def test_learns_earlier_stop(self):
        true = {"SOFT": 0.0, "MEDIUM": 0.3, "HARD": 0.1}
        rows = made_up_rows(true, tau=3.0, n_rows=1000)
        fit = stop_timing.fit(rows)
        self.assertLess(best_stop(rows[0], true), 30)                     # teams stop well before lap 40
        self.assertLessEqual(abs(best_stop(rows[0], fit["theta"]) - best_stop(rows[0], true)), 2)
        self.assertEqual(fit["theta"]["SOFT"], 0.0)                      # never used: pinned to 0

    def test_no_shift_when_choices_follow_lap_times(self):
        rows = made_up_rows({}, tau=3.0, n_rows=1000)
        fit = stop_timing.fit(rows)
        self.assertLessEqual(abs(best_stop(rows[0], fit["theta"]) - 40), 2)

    def test_extra_cost_shape(self):
        x = stop_timing.extra_cost({"MEDIUM": 0.2}, "MEDIUM", 30)
        self.assertEqual(len(x), 31)
        self.assertAlmostEqual(x[20], 0.2 * 4)
        self.assertTrue((stop_timing.extra_cost(None, "HARD", 10) == 0).all())


class CountPenalty(unittest.TestCase):
    def test_learns_cost_per_stop(self):
        """Teams take 2+ stops with P = sigmoid((diff - 6) / 3): the fit finds about 6 s per extra stop."""
        diffs = np.linspace(-6, 18, 49)
        rows = [{"diff": float(x), "share2": float(1 / (1 + np.exp(-(x - 6.0) / 3.0)))} for x in diffs]
        cp = simulator.fit_count_penalty(rows)
        self.assertAlmostEqual(cp["per_stop"], 6.0, delta=0.5)
        self.assertAlmostEqual(cp["tau"], 3.0, delta=0.5)

    def test_bounded_when_share_is_flat(self):
        cp = simulator.fit_count_penalty([{"diff": float(x), "share2": 0.2} for x in np.linspace(-2, 2, 21)])
        self.assertLessEqual(cp["tau"], simulator.COUNT_TAU_MAX + 1e-6)

    def test_none_without_rows(self):
        self.assertIsNone(simulator.fit_count_penalty([]))
        self.assertIsNone(simulator.fit_count_penalty([{"diff": 1.0, "share2": None}]))


if __name__ == "__main__":
    unittest.main()
