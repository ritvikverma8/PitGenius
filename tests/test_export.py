"""Replay export for the website's live view.

    python -m unittest tests.test_export -v
"""
import json
import tempfile
import unittest

from pitgenius import dataset
from pitgenius.live.export import export
from pitgenius.live.feed import find_race


class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = dataset.load()
        cls.tmp = tempfile.TemporaryDirectory()
        r = find_race(cls.d, "2025_montreal")
        path = export(cls.d, r, drivers=[], out_dir=cls.tmp.name, log=lambda *_: None)
        cls.doc = json.loads(path.read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_one_screen_per_lap(self):
        laps = [s["lap"] for s in self.doc["screens"]]
        self.assertEqual(laps, list(range(1, self.doc["race_laps"] + 1)))

    def test_screens_complete(self):
        """Every screen lists every car once, positions 1..N, running cars before retired ones."""
        for s in self.doc["screens"]:
            cars = s["cars"]
            self.assertEqual([c["p"] for c in cars], list(range(1, len(cars) + 1)))
            self.assertEqual(len({c["n"] for c in cars}), len(cars))
            out = [c["out"] for c in cars]
            self.assertEqual(out, sorted(out))

    def test_lead_lap_complete_when_shown(self):
        """When lap L is shown, every running car on the lead lap has completed it (gap is a number)."""
        for s in self.doc["screens"][1:-1]:
            running = [c for c in s["cars"] if not c["out"]]
            lead_lap = [c for c in running[1:] if not isinstance(c["gap"], str)]
            self.assertTrue(all(c["gap"] is not None for c in lead_lap), s["lap"])

    def test_final_screen_matches_result(self):
        last = self.doc["screens"][-1]["cars"]
        winner = min((c for c in self.doc["result"] if not c["dnf"]), key=lambda c: c["position"])
        self.assertEqual(last[0]["n"], winner["driver_number"])

    def test_late_safety_car_shown(self):
        self.assertEqual(self.doc["screens"][67]["official"], "SC")      # lap 68
        self.assertTrue(self.doc["status_history"])
