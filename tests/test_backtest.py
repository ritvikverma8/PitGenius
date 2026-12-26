"""Regression test: the walk-forward backtest must reproduce the reference results.

Run from the project folder (about 1 minute):
    python -m unittest discover -s tests -v

The reference outputs in tests/reference/ were produced by the coursework notebook. If a deliberate
model change moves these numbers, update the expected values here and in PROJECT_CONTEXT.md, and
explain the change in the change log.

Deliberate changes so far:
  - Step 11 (2026-12-08): start-compound term in the strategy simulator. Updated the strategy_backtest
    table and the strategy block of the prediction files; every driver prediction is unchanged.
  - Step 12 (2026-12-08): learned stint starting tyre ages in the simulator. Same parts updated.
  - Step 13 (2026-12-08): drive-throughs (safety car through the pit lane, penalties) no longer count
    as pit stops; multi-car replay rows added. Updated the strategy_backtest and replay tables and
    the strategy blocks; every driver prediction is unchanged.
  - Stop-timing calibration (2026-12-09): learned tyre-age cost and per-stop cost in the strategy
    simulator (models/stop_timing.py, simulator.fit_count_penalty). Updated the strategy_backtest table
    and the strategy blocks; every driver prediction and every other table is unchanged.
"""
import json
import tempfile
import unittest
from pathlib import Path

from pitgenius.pipeline import run_backtest

REFERENCE = Path(__file__).resolve().parent / "reference"
REFERENCE_LAST_RACE = 68     # the reference covers races up to the 2026 Brazilian GP (race_order 68)

# Headline results checked against the reference (table, row, column). Values come from
# tests/reference/results_summary.json, written by the coursework notebook.
CHECKS = [
    ("model0_finish", "Ridge | base", "MAE"),
    ("model0_finish", "Grid (baseline)", "MAE"),
    ("model0_pace", "Ridge", "MAE (% of lap)"),
    ("model0_pace", "Quali gap (baseline)", "MAE (% of lap)"),
    ("model0_dnf", "Logistic, recency-weighted (production)", "Brier skill"),
    ("model1_laptime", "Model 1 XGBoost", "MAE (s)"),
    ("model1_laptime", "Constant lap per driver", "MAE (s)"),
    ("t3_degradation", "Polynomial d=2", "MAE (s)"),
    ("t3_degradation", "Per-compound slope (baseline)", "MAE (s)"),
    ("strategy_backtest", "stop count matches top-10 mode", "simulator"),
    ("strategy_backtest", "first-stop lap error (laps)", "simulator"),
    ("replay", "Model 2 structural", "Spearman vs finish"),
    ("replay", "Multi-car simulator", "Spearman vs finish"),
    ("replay", "Grid order (all classified finishers)", "Spearman vs finish"),
    ("overtaking", "Gradient boosting", "PR-AUC"),
    ("overtaking", "Gradient boosting", "ROC AUC"),
    ("safety_car_hmm", "HMM, Viterbi", "macro F1"),
]


def reference_value(summary, table, row, col):
    """Look up one value in the reference summary (each record's first key is its row label)."""
    for rec in summary[table]:
        if next(iter(rec.values())) == row:
            return rec[col]
    raise KeyError((table, row))


class BacktestReproduces(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out_dir = Path(tempfile.mkdtemp(prefix="pitgenius_test_"))
        cls.result = run_backtest(write=True, out_dir=cls.out_dir, log=lambda msg: None,
                                  last_race=REFERENCE_LAST_RACE)

    def test_headline_numbers(self):
        reference = json.loads((REFERENCE / "results_summary.json").read_text())
        tables = self.result["tables"]
        for table, row, col in CHECKS:
            with self.subTest(table=table, row=row, col=col):
                expected = reference_value(reference, table, row, col)
                self.assertAlmostEqual(float(tables[table].loc[row, col]), expected, places=9)

    def test_models_beat_baselines(self):
        t = self.result["tables"]
        self.assertLess(t["model0_finish"].loc["Ridge | base", "MAE"], t["model0_finish"].loc["Grid (baseline)", "MAE"])
        self.assertLess(t["model0_pace"].loc["Ridge", "MAE (% of lap)"],
                        t["model0_pace"].loc["Quali gap (baseline)", "MAE (% of lap)"])
        self.assertGreater(t["model0_dnf"].loc["Logistic, recency-weighted (production)", "Brier skill"], 0)
        self.assertLess(t["model1_laptime"].loc["Model 1 XGBoost", "MAE (s)"],
                        t["model1_laptime"].loc["Constant lap per driver", "MAE (s)"])
        self.assertGreater(t["overtaking"].loc["Gradient boosting", "PR-AUC"],
                           t["overtaking"].loc["Gap-bin rate (baseline)", "PR-AUC"])
        self.assertGreater(t["safety_car_hmm"].loc["HMM, Viterbi", "macro F1"],
                           t["safety_car_hmm"].loc["Threshold rule (baseline)", "macro F1"])

    def test_range_coverage_near_80(self):
        reference = json.loads((REFERENCE / "results_summary.json").read_text())
        self.assertAlmostEqual(self.result["extra"]["model0_range_coverage_80"],
                               reference["model0_range_coverage_80"], places=9)

    def test_prediction_files_match_reference(self):
        ref_files = sorted((REFERENCE / "predictions").glob("*.json"))
        new_files = sorted((self.out_dir / "predictions").glob("*.json"))
        self.assertEqual([f.name for f in ref_files], [f.name for f in new_files])
        for ref, new in zip(ref_files, new_files):
            with self.subTest(file=ref.name):
                a, b = json.loads(ref.read_text()), json.loads(new.read_text())
                if a.get("strategy"):
                    a["strategy"].pop("_plot", None)
                self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
