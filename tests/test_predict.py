"""Next-race mode must give the same driver predictions as the backtest.

A past race (2026 United States GP, race_order 66) is replayed "as if upcoming": history up to race 65
plus that weekend's qualifying, grid and practice only. Every driver prediction must equal the
reference backtest output. Only the strategy may differ, because next-race mode estimates the track
temperature instead of using the race-day value.

    python -m unittest tests.test_predict -v
"""
import json
import unittest
from pathlib import Path

from pitgenius.config import DATA_RAW
from pitgenius.predict import predict

REFERENCE = Path(__file__).resolve().parent / "reference" / "predictions" / "2026_austin.json"


class NextRaceMatchesBacktest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = next(DATA_RAW.glob("2026_*_austin"))
        cls.doc = predict(folder, last_race=65, write=False, log=lambda msg: None)
        cls.ref = json.loads(REFERENCE.read_text())

    def test_same_drivers(self):
        self.assertEqual(sorted(x["driver"] for x in self.doc["drivers"]),
                         sorted(x["driver"] for x in self.ref["drivers"]))

    def test_driver_predictions_identical(self):
        ref = {x["driver"]: x for x in self.ref["drivers"]}
        for x in self.doc["drivers"]:
            for key in ("grid", "pred_finish", "pred_rank", "range", "p_dnf", "pace_pct", "sim_gap_s"):
                with self.subTest(driver=x["driver"], key=key):
                    self.assertEqual(x[key], ref[x["driver"]][key])

    def test_results_left_empty(self):
        self.assertEqual(self.doc["race"]["status"], "upcoming")
        self.assertTrue(all(x["actual_finish"] is None and x["dnf"] is None for x in self.doc["drivers"]))

    def test_strategy_same_plan(self):
        self.assertEqual(self.doc["strategy"]["recommended"], self.ref["strategy"]["recommended"])
        self.assertEqual(self.doc["strategy"]["stops"], self.ref["strategy"]["stops"])


if __name__ == "__main__":
    unittest.main()
