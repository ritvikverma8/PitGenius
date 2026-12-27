"""RL pit-stop policy pieces on a made-up race (no data, fast).

    python -m unittest tests.test_rl -v
"""
import unittest

import numpy as np

from pitgenius import racesim
from pitgenius.live import rl
from tests.test_racesim import Always, race


class FollowPlan:
    """A policy that boxes on fixed laps: through the hook it must reproduce the fixed plan exactly."""

    def __init__(self, car, laps, comp):
        self.car, self.laps, self.comp = car, laps, comp

    def act(self, lap, v):
        B = v["T"].shape[0]
        return np.full(B, lap in self.laps), np.full(B, self.comp)


def arrays(s, B, stops_car1):
    N = len(s.drivers)
    C = np.full((B, N, racesim.MAX_STOPS + 1), -1)
    C[:, :, 0] = 1
    C[:, :, 1] = 2
    P = np.full((B, N, racesim.MAX_STOPS), -1)
    P[:, :, 0] = 10
    P[:, 1, 0] = stops_car1
    return C, P


class Hook(unittest.TestCase):
    def test_policy_reproduces_fixed_plan(self):
        s = race([80.0, 80.2, 80.4], n_laps=25)
        B = 6
        status = np.zeros((B, s.n_laps + 1), np.int8)
        status[:, 12:14] = 1
        C, P = arrays(s, B, 15)
        T0, pos0 = racesim.simulate(s, C, P, np.zeros((B, 3)), status, Always(0.5), np.random.default_rng(3))
        C2, P2 = C.copy(), P.copy()
        P2[:, 1] = -1
        C2[:, 1, 1:] = -1
        T1, pos1 = racesim.simulate(s, C2, P2, np.zeros((B, 3)), status, Always(0.5), np.random.default_rng(3),
                                    policy=FollowPlan(1, {15}, 2))
        np.testing.assert_allclose(T0, T1)
        np.testing.assert_array_equal(pos0, pos1)


class Rules(unittest.TestCase):
    def setUp(self):
        s = race([80.0, 80.2], n_laps=30)
        s.cost = np.tile(np.arange(s.cost.shape[1]) * 0.05, (3, 1))     # 0.05 s per lap of age
        self.tr = rl.Track(s)

    def feats(self, lap, age, used, made=0):
        u = np.zeros((1, 3), bool)
        u[0, list(used)] = True
        return rl.base_features(self.tr, lap, 0, np.array([[0.0, 1.0]]), np.ones((1, 2), bool), np.array([[1, 1]]),
                                np.array([[age, age]], float), np.array([made]), u, np.array([0]), np.array([0]))

    def test_run_cost(self):
        # ages 10..12 at 0.05 s per lap of age: 0.5 + 0.55 + 0.6
        self.assertAlmostEqual(float(self.tr.run_cost(1, 10.0, 3)), 1.65)

    def test_must_meet_compound_rule_on_last_chance(self):
        ok = rl.legal(self.feats(29, 20, {1}), 29, self.tr)[0]
        self.assertFalse(ok[0])                    # stay out not allowed
        self.assertFalse(ok[1 + 1])                # boxing for the same compound not allowed
        self.assertTrue(ok[1 + 0] and ok[1 + 2])

    def test_no_stop_on_young_set_or_lap_one(self):
        self.assertFalse(rl.legal(self.feats(10, 1, {1}), 10, self.tr)[0, 1:].any())
        self.assertFalse(rl.legal(self.feats(1, 5, {1}), 1, self.tr)[0, 1:].any())
        self.assertTrue(rl.legal(self.feats(10, 5, {1, 2}, made=1), 10, self.tr)[0].all())

    def test_features_gap_and_position(self):
        f = self.feats(5, 4, {1})
        self.assertEqual(int(f["pos"][0]), 1)
        self.assertEqual(float(f["gap_ahead"][0]), rl.GAP_CAP)
        self.assertAlmostEqual(float(f["gap_behind"][0]), 1.0)


if __name__ == "__main__":
    unittest.main()
