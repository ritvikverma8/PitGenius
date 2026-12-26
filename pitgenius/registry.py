"""Versioned model store.

`train_final(d, m0)` fits every production model on all completed races, ready to predict the next race
(recency weights are relative to that race). `save()` writes them to models/<version>/ with a
manifest (data, code commit, library versions, metrics); models/registry.json lists the versions.
The models folder is not in git (binary files); the metric history is (metrics/history.jsonl).

Version names: r<last race order>-<UTC date and time>, e.g. r071-20261208T153000.
"""
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np

from . import simulator
from .common import decay, fit_model, ridge
from .config import PACE_START, ROOT
from .models import degradation, dnf, finishing, laptime, overtaking, pace, pitloss, safety_car, stop_timing

MODELS_DIR = ROOT / "models"


def git_commit():
    """Short commit hash, with '-dirty' when there are uncommitted changes."""
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "pitgenius"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return (h + "-dirty") if dirty else h or None
    except OSError:
        return None


def finish_range(m0, d, r_next):
    """80% range offsets (10th, 90th residual percentiles) for race r_next, exactly as
    finishing.walk_forward computes them: residuals of earlier test races, or the training fit's own
    residuals while fewer than 150 exist."""
    pool = m0.loc[(m0.race_order < r_next) & m0.target_eligible, "resid"]
    if len(pool) < 150:
        tr = d.dr[(d.dr.race_order < r_next) & d.dr.target_eligible]
        mdl = fit_model(finishing.make_model(), tr[finishing.FEATURES], tr.positions_gained)
        pool = tr.finish_position - (tr.grid_position - mdl.predict(tr[finishing.FEATURES]))
    q10, q90 = np.percentile(pool, [10, 90])
    return float(q10), float(q90)


def train_final(d, m0, start_choices):
    """Fit every production model on all completed races in d, for the next race.

    d, m0 and start_choices come from pipeline.run_backtest (features, pace predictions, DNF attach and
    laptime.prepare already applied). Each fit is the one the walk-forward would make for race
    r_next, so predictions from saved models equal a fresh next-race prediction."""
    dr, cl = d.dr, d.cl
    r_next = int(d.races.race_order.max()) + 1
    done = dr[dr.race_order < r_next]

    fin = done[done.target_eligible]
    m0a = fit_model(finishing.make_model(), fin[finishing.FEATURES], fin.positions_gained)
    pc = done[done.pace_actual.notna()]
    m0b = fit_model(ridge(10.0), pc[pace.FEATURES], pc.pace_actual, decay(pc.race_order, r_next, pace.HALF_LIFE))
    el = done[done.dnf_eligible]
    m0c = fit_model(dnf.make_model(), el[dnf.FEATURES], el.dnf.astype(int), decay(el.race_order, r_next, dnf.HALF_LIFE))
    m2 = degradation.fit(cl[cl.race_order < r_next])
    tr = cl[(cl.race_order < r_next) & (cl.race_order >= PACE_START)]
    m1 = laptime.xgb.XGBRegressor(**laptime.XGB_PARAMS).fit(tr[laptime.FEATURES], tr["shape"])
    pace_key = dr.set_index(["race_session_key", "driver_number"])
    pairs = overtaking.build_pairs(d, pitloss.lap_durations(d), pace_key)
    ov = overtaking.make_model().fit(pairs[overtaking.FEATURES], pairs.passed)
    pi, A, means, variances = safety_car.fit(list(safety_car.build_laps(d).values()))
    stops = pitloss.build_stops(d)
    return {"r_next": r_next,
            "finishing": m0a, "finishing_range": finish_range(m0, d, r_next), "pace": m0b, "dnf": m0c,
            "degradation": m2, "start_penalty": simulator.fit_start_penalty(start_choices),
            "stop_cost": stop_timing.fit_for(d, r_next, m2), "count_penalty": simulator.fit_count_penalty(start_choices),
            "pit_stops": stops[["race_order", "circuit_key", "cat", "pit_loss"]].reset_index(drop=True),
            "laptime": m1, "overtaking": ov,
            "safety_car_hmm": {"pi": pi, "A": A, "means": means, "variances": variances},
            "features": {"finishing": finishing.FEATURES, "pace": pace.FEATURES, "dnf": dnf.FEATURES,
                         "laptime": laptime.FEATURES, "overtaking": overtaking.FEATURES}}


def _library_versions():
    import pandas, sklearn, xgboost
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pandas.__version__,
            "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__}


def save(models, d, metrics, gate, models_dir=MODELS_DIR):
    """Write models/<version>/ and update models/registry.json. Returns the version name."""
    last = d.races.sort_values("race_order").iloc[-1]
    version = f"r{int(last.race_order):03d}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"
    folder = Path(models_dir) / version
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, folder / "models.joblib")
    manifest = {"version": version, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "git_commit": git_commit(), "predicts_race_order": models["r_next"],
                "data": {"races": int(len(d.races)), "last_race_order": int(last.race_order),
                         "last_race": f"{int(last.year)} {last.circuit}", "test_races": len(d.test_orders)},
                "libraries": _library_versions(), "gate": gate, "metrics": metrics,
                "contents": [k for k in models if k not in ("r_next", "features")]}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1))
    index_path = Path(models_dir) / "registry.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {"versions": []}
    index["versions"].append({k: manifest[k] for k in ("version", "created", "git_commit", "predicts_race_order")}
                             | {"last_race": manifest["data"]["last_race"], "gate_passed": gate["passed"]})
    index["latest"] = version
    index_path.write_text(json.dumps(index, indent=1))
    return version


def load(version="latest", models_dir=MODELS_DIR):
    """(models, manifest) for a saved version."""
    models_dir = Path(models_dir)
    if version == "latest":
        version = json.loads((models_dir / "registry.json").read_text())["latest"]
    folder = models_dir / version
    return joblib.load(folder / "models.joblib"), json.loads((folder / "manifest.json").read_text())
