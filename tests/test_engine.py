"""Live strategy engine: mid-race simulation, plan search, safety-car conditioning, calls on a real race.

    python -m unittest tests.test_engine -v
"""
import unittest

import numpy as np

from pitgenius import dataset, racesim
from pitgenius.config import SLICKS
from pitgenius.live import engine as E
from pitgenius.live.feed import ReplayFeed, find_race
from pitgenius.live.state import RaceState
from tests.test_racesim import Always, race


def made_up_ctx(n_laps=50):
    s = race([80.0, 80.2, 80.4], n_laps=n_laps)
    s.cost = np.tile(np.arange(n_laps + 12) * 0.05, (3, 1))          # 0.05 s/lap wear on every compound
    cum = {c: np.concatenate([[0.0], np.cumsum(s.cost[i])]) for i, c in enumerate(SLICKS)}
    status = np.zeros((20, n_laps + 2), np.int8)
    status[:10, 30:33] = 1                                             # half the scenarios: SC on laps 30-32
    return E.Context(r=0, s=s, ovt=Always(0.0), cap={c: 40 for c in SLICKS}, cum=cum, status_pool=status,
                     lengths={"SC": np.array([3, 4, 5]), "VSC": np.array([2])},
                     later_age={c: 0.0 for c in SLICKS}, drivers={1: 0, 2: 1, 3: 2})


class MidRace(unittest.TestCase):
    def test_start_keeps_order_without_interaction(self):
        s = race([80.0, 80.0, 80.0], n_laps=30)
        B, N = 3, 3
        comps = np.full((B, N, racesim.MAX_STOPS + 1), -1)
        comps[:, :, 0] = 1
        start = racesim.Start(lap=10, T=np.tile([0.0, 10.0, 20.0], (B, 1)), alive=np.ones((B, N), bool),
                              sc_run=np.zeros(B, int))
        old_sd, racesim.NOISE_SD = racesim.NOISE_SD, 0.0
        try:
            T, pos = racesim.simulate(s, comps, np.full((B, N, racesim.MAX_STOPS), -1), np.zeros((B, N)),
                                      np.zeros((B, 31), np.int8), Always(0.0), np.random.default_rng(0), start=start)
        finally:
            racesim.NOISE_SD = old_sd
        self.assertTrue((pos == [1, 2, 3]).all())
        self.assertTrue(np.allclose(T[:, 1] - T[:, 0], 10.0))
        self.assertTrue(np.allclose(T[:, 0], 20 * 80.0))      # 20 laps from lap 10, no wear (cost table zero)

    def test_common_random_numbers(self):
        """Blocks with the same plans get identical results."""
        s = race([80.0, 80.3, 80.6], n_laps=20)
        K, S, N = 3, 4, 3
        comps = np.full((K * S, N, racesim.MAX_STOPS + 1), -1)
        comps[:, :, :2] = 1
        stops = np.full((K * S, N, racesim.MAX_STOPS), -1)
        stops[:, :, 0] = 10
        T, _ = racesim.simulate(s, comps, stops, np.zeros((K * S, N)), np.zeros((K * S, 21), np.int8),
                                Always(0.5), np.random.default_rng(1), crn=K)
        self.assertTrue(np.allclose(T[:S], T[S:2 * S]) and np.allclose(T[:S], T[2 * S:]))


class Plans(unittest.TestCase):
    def setUp(self):
        self.ctx = made_up_ctx()
        self.eloss = np.full(52, 20.0)

    def test_two_compound_rule(self):
        opts = E.plan_options(self.ctx, "MEDIUM", 10, ["MEDIUM"], 10, self.eloss)
        self.assertTrue(opts)
        for cost, stops, comps in opts:
            self.assertTrue(stops, "no-stop plan without a second compound")
            self.assertTrue(set(comps) - {"MEDIUM"})
            self.assertTrue(all(p > 10 for p in stops))
            if len(stops) == 2:
                self.assertGreaterEqual(stops[1] - stops[0], E.MIN_GAP)
        self.assertEqual(opts, sorted(opts, key=lambda o: o[0]))

    def test_no_stop_allowed_once_rule_met(self):
        opts = E.plan_options(self.ctx, "HARD", 5, ["MEDIUM", "HARD"], 30, self.eloss)
        self.assertEqual(opts[0][1], ())          # wear is cheap here: staying out is cheapest

    def test_tyre_age_cap(self):
        opts = E.plan_options(self.ctx, "MEDIUM", 35, ["MEDIUM"], 10, self.eloss)
        self.assertTrue(all(o[1][0] <= 15 for o in opts))     # the set reaches age 40 at lap 15


class Status(unittest.TestCase):
    def test_safety_car_now_continues(self):
        ctx = made_up_ctx()
        st = E.future_status(ctx, 20, "SC", 1, np.random.default_rng(0))
        self.assertTrue((st[:, 21] == 1).all())               # every period lasts at least 2 more laps here
        self.assertTrue((st[:, 22] == 1).all())

    def test_green_now_drops_running_period(self):
        ctx = made_up_ctx()
        st = E.future_status(ctx, 30, "GREEN", 0, np.random.default_rng(0))
        self.assertTrue((st[:, 31:34] == 0).all())            # the sampled SC on laps 30-32 is not happening
        st = E.future_status(ctx, 25, "GREEN", 0, np.random.default_rng(0))
        self.assertEqual(int((st[:, 30] == 1).sum()), 10)     # future periods are kept


class RealRace(unittest.TestCase):
    """Abu Dhabi 2026, Norris: the team stopped at the end of lap 31 (soft -> medium)."""
    @classmethod
    def setUpClass(cls):
        d = dataset.load()
        r = find_race(d, "2026_yas-marina-circuit")
        dr = d.dr[d.dr.race_order == r]
        cls.drv = int(dr[dr.name_acronym == "NOR"].driver_number.iloc[0])
        eng, st = E.Engine(E.context(d, r)), RaceState()
        cls.calls = {}
        for m in ReplayFeed(d, r):
            st.update(m)
            if m.kind == "lap" and m.data["driver_number"] == cls.drv and m.data["lap_number"] in (10, 20, 28, 29, 30, 31, 33, 45):
                cls.calls[m.data["lap_number"]] = eng.decide(st, cls.drv)

    def test_calls(self):
        self.assertEqual(self.calls[10]["call"], "STAY OUT")
        self.assertEqual(self.calls[20]["call"], "STAY OUT")
        self.assertTrue(any((self.calls[l] or {}).get("call", "").startswith("BOX") for l in (28, 29, 30, 31)))
        self.assertEqual(self.calls[45]["call"], "STAY OUT")

    def test_options_valid(self):
        for lap, c in self.calls.items():
            if c is None:
                continue
            self.assertGreaterEqual(len(c["options"]), 2)
            for o in c["options"]:
                self.assertTrue(1 <= o["expected_position"] <= 22)
                self.assertTrue(all(p > lap for p in o["stops"]))


if __name__ == "__main__":
    unittest.main()
