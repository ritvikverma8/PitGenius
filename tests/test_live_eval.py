"""Scoring of the live engine evaluation on made-up calls (no data, fast).

    python -m unittest tests.test_live_eval -v
"""
import unittest

import numpy as np
import pandas as pd

from pitgenius.live.evaluate import _episodes, summarise


def calls_for(r, drv, laps, box_laps, status=None, team_boxes=()):
    """One call per lap; BOX on the listed call laps."""
    status = status or {}
    return pd.DataFrame({"race_order": r, "driver_number": drv, "lap": laps,
                         "status": [status.get(l, "GREEN") for l in laps],
                         "position": 3, "box": [l in box_laps for l in laps],
                         "call_pos": 3.0, "box_pos": 4.0, "stay_pos": 3.0,
                         "team_pos": [3.5 if l < 20 else 3.0 for l in laps],
                         "team_boxes_next": [l + 1 in team_boxes for l in laps]})


class Scoring(unittest.TestCase):
    def setUp(self):
        laps = list(range(2, 50))
        # car 1: team stops at 20 and 40; engine says box on calls 17-18 (box laps 18-19) and 39 (box lap 40)
        sc = {29: "SC", 30: "SC", 31: "SC"}
        a = calls_for(1, 1, laps, {17, 18, 39}, status=sc, team_boxes={20, 40})
        # car 2: team stops at 29 under a safety car (laps 29-31), called while the car was on lap 29:
        # the engine says box in the mid-lap call made after lap 28 (box lap 29)
        b = calls_for(1, 2, laps, set(), status=sc, team_boxes={29})
        mid = calls_for(1, 2, [28], {28}, status={28: "SC"}, team_boxes={29})
        b = pd.concat([b[b.lap <= 28], mid, b[b.lap > 28]], ignore_index=True)
        self.calls = pd.concat([a, b], ignore_index=True)
        self.metas = [{"race_order": 1, "race_laps": 50, "plan_stops": [25], "plan": "M-H",
                       "team_stops": {1: [20, 40], 2: [29]},
                       "periods": [{"kind": "SC", "start": 29, "end": 31}]}]

    def test_episodes(self):
        g = self.calls[self.calls.driver_number == 1]
        self.assertEqual(_episodes(g), [18, 40])

    def test_recall_precision(self):
        out = summarise(self.calls, self.metas)
        self.assertEqual(out["team_stops"], 3)
        # stop 20: box laps 18, 19 within 2 before (not 0); stop 40: exact; stop 29: exact (mid-lap call)
        self.assertAlmostEqual(out["stop_recall"]["engine"]["k=0"], 2 / 3)
        self.assertAlmostEqual(out["stop_recall"]["engine"]["k=2"], 1.0)
        # episodes 18 (stop 20 within 2), 40 (exact), 29 (exact)
        self.assertAlmostEqual(out["box_precision"]["engine"]["k=0"], 2 / 3)
        self.assertAlmostEqual(out["box_precision"]["engine"]["k=2"], 1.0)
        # plan stop 25: 5 laps from 20, 4 from 29
        self.assertAlmostEqual(out["stop_recall"]["plan"]["k=2"], 0.0)
        self.assertAlmostEqual(out["stop_recall"]["plan"]["k=5"], 2 / 3)

    def test_first_stop_and_safety_car(self):
        out = summarise(self.calls, self.metas)
        cat = out["first_stop"]["categories"]
        self.assertAlmostEqual(cat["engine"]["within 2 laps"], 1.0)
        self.assertAlmostEqual(cat["plan"]["later"], 0.5)
        self.assertAlmostEqual(cat["plan"]["earlier"], 0.5)
        sc = out["safety_car"]
        self.assertEqual(sc["periods_x_cars"], 2)
        self.assertAlmostEqual(sc["agreement"], 1.0)            # car 1: neither; car 2: both

    def test_simulator_judged(self):
        out = summarise(self.calls, self.metas)["simulator_judged"]
        expected = float(np.mean(self.calls.team_pos - self.calls.call_pos))
        self.assertAlmostEqual(out["mean_team_minus_engine_positions"], expected)


if __name__ == "__main__":
    unittest.main()
