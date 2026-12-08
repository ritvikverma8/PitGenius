"""Retrain, versioned models and the quality gate.

RetrainAndPredict: `retrain` as of race 65 (into a temporary models folder and history file) saves a
version for race 66; predicting the 2026 United States GP from that saved version must give exactly
the reference predictions (the same as a fresh fit). About 1 minute.
Gate: fast unit tests of history.check.

    python -m unittest tests.test_registry -v
"""
import json
import tempfile
import unittest
from pathlib import Path

from pitgenius import history, registry
from pitgenius.config import DATA_RAW
from pitgenius.predict import predict
from pitgenius.retrain import retrain

REFERENCE = Path(__file__).resolve().parent / "reference" / "predictions" / "2026_austin.json"
quiet = lambda msg: None


class RetrainAndPredict(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.models_dir, cls.history_path = root / "models", root / "history.jsonl"
        cls.out = retrain(write=False, last_race=65, models_dir=cls.models_dir,
                          history_path=cls.history_path, log=quiet)
        folder = next(DATA_RAW.glob("2026_*_austin"))
        cls.doc = predict(folder, last_race=65, write=False, log=quiet, models_dir=cls.models_dir)
        cls.ref = json.loads(REFERENCE.read_text())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_version_saved_and_logged(self):
        self.assertTrue(self.out["gate_passed"], self.out["gate_failures"])
        models, manifest = registry.load("latest", self.models_dir)
        self.assertEqual(manifest["version"], self.out["version"])
        self.assertEqual(models["r_next"], 66)
        self.assertEqual(manifest["data"]["last_race_order"], 65)
        rows = [json.loads(x) for x in self.history_path.read_text().splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["version"], self.out["version"])

    def test_predict_used_saved_version(self):
        self.assertEqual(self.doc["race"]["model_version"], self.out["version"])

    def test_saved_models_give_reference_predictions(self):
        ref = {x["driver"]: x for x in self.ref["drivers"]}
        self.assertEqual(sorted(ref), sorted(x["driver"] for x in self.doc["drivers"]))
        for x in self.doc["drivers"]:
            for key in ("grid", "pred_finish", "pred_rank", "range", "p_dnf", "pace_pct", "sim_gap_s"):
                with self.subTest(driver=x["driver"], key=key):
                    self.assertEqual(x[key], ref[x["driver"]][key])

    def test_strategy_same_plan(self):
        self.assertEqual(self.doc["strategy"]["recommended"], self.ref["strategy"]["recommended"])
        self.assertEqual(self.doc["strategy"]["stops"], self.ref["strategy"]["stops"])


GOOD = {"finish_mae": 2.2, "finish_mae_grid": 2.9, "pace_mae": 0.53, "pace_mae_baseline": 0.64,
        "laptime_mae": 1.7, "laptime_mae_baseline": 1.8, "shape_mae": 0.54, "shape_mae_baseline": 0.84,
        "overtaking_pr_auc": 0.52, "overtaking_pr_auc_baseline": 0.24, "hmm_macro_f1": 0.81,
        "hmm_macro_f1_baseline": 0.57, "dnf_brier_skill": 0.04, "finish_range_coverage": 0.84}


class Gate(unittest.TestCase):
    def test_good_run_passes(self):
        self.assertEqual(history.check(GOOD, {"metrics": GOOD}), (True, []))

    def test_model_worse_than_baseline_fails(self):
        ok, fails = history.check(GOOD | {"finish_mae": 3.0})
        self.assertFalse(ok)
        self.assertIn("finish_mae", fails[0])

    def test_coverage_out_of_range_fails(self):
        self.assertFalse(history.check(GOOD | {"finish_range_coverage": 0.6})[0])

    def test_regression_vs_last_accepted_fails(self):
        ok, fails = history.check(GOOD | {"finish_mae": 2.4}, {"metrics": GOOD})   # +9%, limit 5%
        self.assertFalse(ok)
        self.assertIn("worsened", fails[0])

    def test_small_change_allowed(self):
        self.assertTrue(history.check(GOOD | {"finish_mae": 2.25}, {"metrics": GOOD})[0])   # +2.3%


if __name__ == "__main__":
    unittest.main()
