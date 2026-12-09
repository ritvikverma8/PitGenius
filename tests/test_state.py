"""Race state from the replay feed: order, stops, gaps, official and estimated race status.

    python -m unittest tests.test_state -v
"""
import unittest

from scipy.stats import spearmanr

from pitgenius import dataset
from pitgenius.live.feed import ReplayFeed, find_race
from pitgenius.live.state import RaceState, hmm_params

RACES = ["2025_montreal", "2026_yas-marina-circuit"]


def run(d, r, every_lap=None):
    st = RaceState(hmm_params(d, r))
    snaps = []
    for m in ReplayFeed(d, r):
        st.update(m)
        if every_lap is not None and m.kind == "lap":
            snaps.append(st.snapshot())
    return st, snaps


class RaceStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = dataset.load()
        cls.races = {name: find_race(cls.d, name) for name in RACES}
        cls.states = {name: run(cls.d, r) for name, r in cls.races.items()}

    def test_final_order_matches_classification(self):
        for name, (st, _) in self.states.items():
            with self.subTest(race=name):
                pos = {c["driver_number"]: c["position"] for c in st.result if not c["dnf"]}
                order = [c.number for c in st.order() if c.number in pos and not c.retired]
                rho = spearmanr(range(len(order)), [pos[n] for n in order]).statistic
                self.assertGreater(rho, 0.95)
                self.assertEqual(order[0], min(pos, key=pos.get))   # the winner leads

    def test_stops_equal_tyre_stops(self):
        for name, (st, _) in self.states.items():
            with self.subTest(race=name):
                p = self.d.pits[self.d.pits.race_order == self.races[name]]
                want = p[p.tyre_stop].groupby("driver_number").size()
                for c in st.cars.values():
                    self.assertEqual(c.stops, int(want.get(c.number, 0)), c.driver)

    def test_montreal_safety_car(self):
        """The late safety car (laps 67-70) shows officially and is picked up from lap times."""
        st, _ = self.states["2025_montreal"]
        laps = {h["lap"]: h for h in st.history}
        self.assertEqual(laps[68]["official"], "SC")
        self.assertTrue(any(laps[k]["estimate"] == "SC" for k in (68, 69, 70) if k in laps))
        early = [h for h in st.history if 10 <= h["lap"] <= 60]
        self.assertGreater(sum(h["estimate"] == "GREEN" for h in early), 0.9 * len(early))

    def test_confirmed_status_one_lap_later(self):
        st, _ = self.states["2025_montreal"]
        self.assertTrue(all("confirmed" in h for h in st.history[:-1]))
        self.assertNotIn("confirmed", st.history[-1])

    def test_gaps_on_lead_lap_non_decreasing(self):
        r = self.races["2025_montreal"]
        _, snaps = run(self.d, r, every_lap=True)
        checked = 0
        for s in snaps[::25]:
            gaps = [c["gap"] for c in s["cars"][1:] if isinstance(c["gap"], float)]
            self.assertEqual(gaps, sorted(gaps))
            self.assertTrue(all(c["interval"] is None or c["interval"] >= 0 for c in s["cars"]))
            checked += len(gaps) > 3
        self.assertGreater(checked, 10)


if __name__ == "__main__":
    unittest.main()
