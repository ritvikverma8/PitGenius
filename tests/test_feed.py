"""Replay feed: time order, completeness, no early information.

    python -m unittest tests.test_feed -v
"""
import unittest

import pandas as pd

from pitgenius import dataset
from pitgenius.live.feed import ReplayFeed, find_race

RACES = ["2025_montreal", "2026_yas-marina-circuit"]


class ReplayFeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = dataset.load()
        cls.feeds = {name: ReplayFeed(cls.d, find_race(cls.d, name)) for name in RACES}

    def each(self):
        return [(name, feed, list(feed)) for name, feed in self.feeds.items()]

    def test_time_ordered_start_first_result_last(self):
        for _, _, msgs in self.each():
            times = [m.t for m in msgs]
            self.assertEqual(times, sorted(times))
            self.assertEqual(msgs[0].kind, "race_start")
            self.assertEqual(msgs[-1].kind, "result")
            self.assertEqual(sum(m.kind == "result" for m in msgs), 1)

    def test_every_timed_lap_once(self):
        """Each stored lap at most once; only laps with no start time and no duration may be missing."""
        for _, feed, msgs in self.each():
            laps = self.d.laps[self.d.laps.race_session_key == feed.info["race_session_key"]]
            got = [(m.data["driver_number"], m.data["lap_number"]) for m in msgs if m.kind == "lap"]
            self.assertEqual(len(got), len(set(got)))
            missing = laps[~laps.set_index(["driver_number", "lap_number"]).index.isin(got)]
            self.assertLessEqual(len(missing), 0.005 * len(laps))
            self.assertTrue(missing.lap_duration.isna().all())

    def test_lap_released_after_it_started(self):
        for _, feed, msgs in self.each():
            laps = self.d.laps[self.d.laps.race_session_key == feed.info["race_session_key"]]
            t0 = pd.to_datetime(laps.date_start, utc=True, format="ISO8601")
            start = dict(zip(zip(laps.driver_number, laps.lap_number), t0))
            for m in msgs:
                if m.kind == "lap":
                    self.assertGreater(m.t, start[(m.data["driver_number"], m.data["lap_number"])])

    def test_in_lap_shows_the_tyre_on_the_car(self):
        """An in-lap shows the same compound as the lap before, unless the car changed tyres at the end
        of that lap: the next compound is never revealed before the stop."""
        for _, _, msgs in self.each():
            changed = {(m.data["driver_number"], m.data["lap_number"]) for m in msgs if m.kind == "pit" and m.data["tyre_change"]}
            last = {}
            for m in msgs:
                if m.kind != "lap":
                    continue
                drv, x = m.data["driver_number"], m.data
                if x["is_pit_in_lap"] and drv in last and (drv, x["lap_number"] - 1) not in changed:
                    self.assertEqual(x["compound"], last[drv]["compound"], (drv, x["lap_number"]))
                last[drv] = x

    def test_pit_after_its_in_lap(self):
        for _, _, msgs in self.each():
            seen = set()
            for m in msgs:
                if m.kind == "lap":
                    seen.add((m.data["driver_number"], m.data["lap_number"]))
                elif m.kind == "pit":
                    self.assertIn((m.data["driver_number"], m.data["lap_number"]), seen)

    def test_montreal_drive_throughs_marked(self):
        msgs = list(self.feeds["2025_montreal"])
        late = [m for m in msgs if m.kind == "pit" and m.data["lap_number"] >= 66]
        self.assertGreater(sum(not m.data["tyre_change"] for m in late), 30)    # SC led through the pit lane
        real = [m for m in late if m.data["tyre_change"]]                       # a few cars fitted softs
        self.assertTrue(all(m.data["stop_duration"] is not None and m.data["compound_after"] == "SOFT" for m in real))
        self.assertTrue(any(m.kind == "race_control" and m.data["event"] == "SC_DEPLOYED" for m in msgs))

    def test_retirements_match_results(self):
        for _, feed, msgs in self.each():
            dr = self.d.dr[self.d.dr.race_session_key == feed.info["race_session_key"]]
            got = sorted(m.data["driver_number"] for m in msgs if m.kind == "retirement")
            self.assertEqual(got, sorted(dr.loc[dr.dnf, "driver_number"].astype(int)))


if __name__ == "__main__":
    unittest.main()
