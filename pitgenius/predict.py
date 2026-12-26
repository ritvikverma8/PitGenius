"""Next-race mode: predictions for a race that has not been run yet.

The upcoming race is appended to the completed races with empty results, and the same walk-forward
functions used by the backtest predict it from all earlier races. Output: the same per-race JSON as
the backtest (actual_finish null), written to outputs/upcoming/.

Models: the latest saved version from `retrain` (models/) is used when it was trained for exactly this
race (all earlier races); otherwise, e.g. when replaying a past race, the models are fitted fresh.
Both give the same predictions; the document records which was used (race.model_version).

    python -m pitgenius pull-upcoming                  # after qualifying: fetch the next race weekend
    python -m pitgenius predict data/openf1/upcoming/<folder>
"""
import json
import warnings
from pathlib import Path

import numpy as np

from . import dataset, outputs, registry, simulator
from .config import OUTPUTS
from .ingest import upcoming
from .models import degradation, dnf, finishing, pace, pitloss, position, stop_timing


def _saved_models(r, version, models_dir, log):
    """(models, version) of a saved version trained for race r, else (None, None)."""
    if version is None:
        return None, None
    try:
        models, manifest = registry.load(version, models_dir)
    except FileNotFoundError:
        log("no saved models (run `python -m pitgenius retrain`); fitting fresh")
        return None, None
    if models["r_next"] != r:
        log(f"saved models {manifest['version']} are for race_order {models['r_next']}, not {r}; fitting fresh")
        return None, None
    return models, manifest["version"]


def _predict_saved(d, models, r):
    """Model 0a (+ range), 0b and 0c for race r from saved models.
    Returns (m0, m2, stops, strategy terms {start_penalty, stop_cost, count_penalty})."""
    dr = d.dr
    idx = dr.index[dr.race_order == r]
    dr["pace_pred"] = np.nan
    dr.loc[idx, "pace_pred"] = models["pace"].predict(dr.loc[idx, pace.FEATURES])
    el = idx[dr.loc[idx, "dnf_eligible"].to_numpy(bool)]
    dr["p_dnf"] = np.nan
    dr.loc[el, "p_dnf"] = models["dnf"].predict_proba(dr.loc[el, dnf.FEATURES])[:, 1]

    m0 = dr.loc[idx].drop(columns=["pace_pred", "p_dnf"])
    m0["pred_finish"] = m0.grid_position - models["finishing"].predict(m0[finishing.FEATURES])
    q10, q90 = models["finishing_range"]
    n = len(m0)
    m0["range_lo"] = np.clip(np.round(m0.pred_finish + q10), 1, n)
    m0["range_hi"] = np.clip(np.round(m0.pred_finish + q90), 1, n)
    m0["pred_rank"] = m0.pred_finish.rank(method="first")
    terms = {k: models.get(k) for k in ("start_penalty", "stop_cost", "count_penalty")}
    return m0, models["degradation"], models["pit_stops"], terms


def predict(folder, last_race=None, race_laps=None, out_dir=OUTPUTS / "upcoming", write=True, log=print,
            model_version="latest", models_dir=registry.MODELS_DIR):
    """Predict the race in `folder`. last_race limits the history (used to replay a past race as if
    it were upcoming); race_laps overrides the lap-count estimate; model_version=None forces a fresh fit."""
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    history = dataset.load(last_race=last_race)
    r = int(history.races.race_order.max()) + 1
    race_row, rows, info = upcoming.build_rows(folder, history.races, r, race_laps)
    log(f"{race_row['year']} {race_row['circuit']}: {info['n_drivers']} drivers, {info['race_laps']} laps "
        f"({info['race_laps_source']}), track {info['track_temp_c']} C ({info['track_temp_source']})")

    d = dataset.load(last_race=last_race, upcoming=(race_row, rows))
    dataset.add_features(d)
    models, version = _saved_models(r, model_version, models_dir, log)
    if models is not None:
        m0, m2, st, terms = _predict_saved(d, models, r)
    else:
        m0, _ = finishing.walk_forward(d)
        pace.add_predictions(d)
        dn = dnf.walk_forward(d)
        dnf.attach(d, dn)
        st = pitloss.build_stops(d)
        m2 = degradation.fit(d.cl[d.cl.race_order < r])
        rows = simulator.start_rows(d, st, before=r)
        terms = {"start_penalty": simulator.fit_start_penalty(rows), "count_penalty": simulator.fit_count_penalty(rows),
                 "stop_cost": stop_timing.fit_for(d, r, m2)}
    log(f"models: {version or 'fresh fit'}")
    rec = simulator.recommend(d, st, m2, r, terms["start_penalty"], ages=simulator.tyre_ages(d, r),
                              stop_cost=terms["stop_cost"], count_penalty=terms["count_penalty"])
    position.add_sim_features(d)

    doc = outputs.race_doc(d, outputs._driver_table(d, m0), rec, r)
    doc["race"]["status"] = "upcoming"
    doc["race"]["model_version"] = version or "fresh fit"
    doc["race"]["assumptions"] = {k: info[k] for k in ("race_laps_source", "track_temp_c", "track_temp_source")}
    for x in doc["drivers"]:
        x["dnf"] = None                       # unknown before the race
    if write:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / outputs.race_file_name(race_row["year"], race_row["circuit"])
        path.write_text(json.dumps(doc, indent=1))
        log(f"wrote {path}")
    top = ", ".join(f"{x['pred_rank']}. {x['driver']}" for x in doc["drivers"][:5])
    log(f"predicted top 5: {top}; strategy: {rec['recommended']} {rec['stops']} "
        f"(window laps {rec['pit_window'][0]}-{rec['pit_window'][1]})")
    return doc
