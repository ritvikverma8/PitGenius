"""Race-weekend planner (automation.plan) on a made-up weekend. Fast, no network.

    python -m unittest tests.test_automation -v
"""
import unittest

import pandas as pd

from pitgenius.automation import plan

T = lambda s: pd.Timestamp(s, tz="UTC")


def calendar():
    """Previous race (key 100, done), this weekend (quali key 201, race key 200, meeting 2), next weekend."""
    rows = [(100, 1, "Race", "2027-03-07 04:00", "2027-03-07 06:00"),
            (201, 2, "Qualifying", "2027-03-14 07:00", "2027-03-14 08:00"),
            (200, 2, "Race", "2027-03-15 07:00", "2027-03-15 09:00"),
            (301, 3, "Qualifying", "2027-03-28 06:00", "2027-03-28 07:00"),
            (300, 3, "Race", "2027-03-29 06:00", "2027-03-29 08:00")]
    return pd.DataFrame([{"session_key": k, "meeting_key": m, "session_name": n, "date_start": a + "+00:00",
                          "date_end": b + "+00:00", "year": 2027, "circuit_short_name": f"C{m}",
                          "is_cancelled": False} for k, m, n, a, b in rows])


class Planner(unittest.TestCase):
    def test_idle_before_qualifying(self):
        job = plan(calendar(), {100}, {}, T("2027-03-13 12:00"))
        self.assertEqual(job.kind, "idle")
        self.assertEqual(job.next_check, T("2027-03-14 09:00"))       # quali end + 1 h

    def test_predict_after_qualifying(self):
        job = plan(calendar(), {100}, {}, T("2027-03-14 09:30"))
        self.assertEqual((job.kind, job.meeting_key, job.final), ("predict", 2, False))

    def test_idle_after_first_prediction(self):
        state = {"predictions": {"2": {"final": False}}}
        job = plan(calendar(), {100}, state, T("2027-03-14 20:00"))
        self.assertEqual(job.kind, "idle")
        self.assertEqual(job.next_check, T("2027-03-15 04:00"))       # start - 3 h

    def test_final_grid_rerun(self):
        state = {"predictions": {"2": {"final": False}}}
        job = plan(calendar(), {100}, state, T("2027-03-15 05:00"))
        self.assertEqual((job.kind, job.final), ("predict", True))
        state["predictions"]["2"]["final"] = True
        self.assertEqual(plan(calendar(), {100}, state, T("2027-03-15 05:30")).kind, "idle")

    def test_waits_for_results_then_after_race(self):
        state = {"predictions": {"2": {"final": True}}}
        early = plan(calendar(), {100}, state, T("2027-03-15 12:00"))   # race ended 3 h ago
        self.assertEqual(early.kind, "idle")
        self.assertEqual(early.next_check, T("2027-03-15 15:00"))       # end + 6 h
        job = plan(calendar(), {100}, state, T("2027-03-15 16:00"))
        self.assertEqual((job.kind, job.races), ("after_race", [200]))

    def test_race_on_disk_moves_to_next_weekend(self):
        job = plan(calendar(), {100, 200}, {"predictions": {"2": {"final": True}}}, T("2027-03-16 10:00"))
        self.assertEqual(job.kind, "idle")
        self.assertEqual(job.next_check, T("2027-03-28 08:00"))

    def test_after_race_has_priority_over_predict(self):
        job = plan(calendar(), set(), {}, T("2027-03-14 09:30"))          # race 100 missing
        self.assertEqual((job.kind, job.races), ("after_race", [100]))

    def test_gives_up_after_max_attempts(self):
        job = plan(calendar(), set(), {"after_race_attempts": {"100": 5}}, T("2027-03-14 09:30"))
        self.assertEqual(job.kind, "predict")

    def test_cancelled_race_ignored(self):
        cal = calendar()
        cal.loc[cal.session_key == 100, "is_cancelled"] = True
        self.assertEqual(plan(cal, set(), {}, T("2027-03-14 09:30")).kind, "predict")

    def test_season_over(self):
        job = plan(calendar(), {100, 200, 300}, {}, T("2027-12-01 00:00"))
        self.assertEqual((job.kind, job.reason), ("idle", "no upcoming race in the calendar"))


if __name__ == "__main__":
    unittest.main()
