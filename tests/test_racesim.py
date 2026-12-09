"""Multi-car simulator rules on a made-up race (no data, fast).

    python -m unittest tests.test_racesim -v
"""
import unittest

import numpy as np

from pitgenius import racesim


class Always:
    """Stub overtaking model: every attempted pass succeeds (p) or fails (1 - p)."""
    def __init__(self, p):
        self.p = p

    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


def race(base, n_laps=20):
    N = len(base)
    return racesim.Setup(drivers=np.arange(1, N + 1), base=np.array(base, float), pace=np.zeros(N), n_laps=n_laps,
                         pole=80.0, cost=np.zeros((3, n_laps + 12)), later_age={0: 0.0, 1: 0.0, 2: 0.0},
                         pit_loss={"GREEN": 20.0, "SC": 10.0, "VSC": 14.0}, lap1=np.arange(30) * 0.5,
                         track_overtake=1.0, era26=0)


def run(s, ovt, stops=None, status=None, B=4):
    N = len(s.drivers)
    comps = np.full((B, N, racesim.MAX_STOPS + 1), -1)
    comps[:, :, :2] = 1
    P = np.full((B, N, racesim.MAX_STOPS), -1)
    if stops is not None:
        P[:, :, 0] = stops
    status = np.zeros((B, s.n_laps + 1), np.int8) if status is None else np.tile(status, (B, 1))
    old_sd, racesim.NOISE_SD = racesim.NOISE_SD, 0.0
    try:
        return racesim.simulate(s, comps, P, np.zeros((B, N)), status, ovt, np.random.default_rng(0))
    finally:
        racesim.NOISE_SD = old_sd


class Rules(unittest.TestCase):
    def test_faster_car_passes_when_model_allows(self):
        _, pos = run(race([80.5, 80.0]), Always(1.0))
        self.assertTrue((pos[:, 1] == 1).all())

    def test_faster_car_held_up_when_no_pass(self):
        T, pos = run(race([80.5, 80.0]), Always(0.0))
        self.assertTrue((pos[:, 0] == 1).all())
        self.assertTrue(np.allclose(T[:, 1] - T[:, 0], racesim.HOLD_GAP))

    def test_undercut_clears_traffic(self):
        """Car 2 is faster but cannot pass; pitting first gets it into clean air and ahead."""
        s = race([80.5, 80.0], n_laps=30)
        _, same = run(s, Always(0.0), stops=np.array([15, 15]))
        _, early = run(s, Always(0.0), stops=np.array([15, 10]))
        self.assertTrue((same[:, 1] == 2).all())
        self.assertTrue((early[:, 1] == 1).all())

    def test_safety_car_keeps_gaps_then_closes_up(self):
        s = race([80.0, 80.0, 80.0], n_laps=10)
        s.lap1 = np.arange(30) * 5.0                              # 5 s apart
        short = np.zeros(11, np.int8)
        short[3:3 + racesim.SC_HOLD] = 1                          # field has not closed up yet
        T, _ = run(s, Always(0.0), status=short)
        self.assertTrue(np.allclose(np.diff(T[0]), 5.0))
        long = np.zeros(11, np.int8)
        long[3:9] = 1
        T, _ = run(s, Always(0.0), status=long)
        gaps = np.diff(T[0])
        self.assertTrue(np.all(gaps < 5.0) and np.all(gaps >= racesim.SC_GAP))

    def test_small_gaps_not_widened_under_safety_car(self):
        s = race([80.0, 80.0], n_laps=10)
        status = np.zeros(11, np.int8)
        status[3:9] = 1
        T, _ = run(s, Always(0.0), status=status)
        self.assertTrue(np.allclose(np.diff(T[0]), 0.5))

if __name__ == "__main__":
    unittest.main()
