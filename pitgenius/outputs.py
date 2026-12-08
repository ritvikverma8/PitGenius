"""Writes the JSON files the website reads (fixed schema)."""
import json

import pandas as pd

from .config import OUTPUTS


def race_file_name(year, circuit):
    return f"{int(year)}_{circuit.lower().replace(' ', '-')}.json"


def _driver_table(d, m0):
    return m0.drop(columns=["pace_pred"], errors="ignore").merge(
        d.dr[["race_session_key", "driver_number", "p_dnf", "sim_gap_s", "pace_pred"]],
        on=["race_session_key", "driver_number"])


def race_doc(d, drivers, rec, r):
    """The per-race document: race info, strategy (null when not simulated), per-driver predictions."""
    rw = d.races[d.races.race_order == r].iloc[0]
    return {"race": {"year": int(rw.year), "circuit": rw.circuit, "circuit_key": int(rw.circuit_key),
                     "race_order": int(r), "race_laps": int(rw.race_laps)},
            "strategy": rec,
            "drivers": [{"driver": x.name_acronym, "team": x.team, "grid": int(x.grid_position),
                         "pred_finish": round(float(x.pred_finish), 2), "pred_rank": int(x.pred_rank),
                         "range": [int(x.range_lo), int(x.range_hi)],
                         "p_dnf": None if pd.isna(x.p_dnf) else round(float(x.p_dnf), 3),
                         "pace_pct": round(float(x.pace_pred), 3), "sim_gap_s": round(float(x.sim_gap_s), 1),
                         "actual_finish": None if pd.isna(x.finish_position) else int(x.finish_position),
                         "dnf": bool(x.dnf)}
                        for x in drivers[drivers.race_order == r].sort_values("pred_rank").itertuples()]}


def write_predictions(d, m0, recs, out_dir=OUTPUTS):
    """One JSON per test race."""
    folder = out_dir / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    drivers = _driver_table(d, m0)
    for r in d.test_orders:
        rw = d.races[d.races.race_order == r].iloc[0]
        doc = race_doc(d, drivers, recs.get(r), r)
        (folder / race_file_name(rw.year, rw.circuit)).write_text(json.dumps(doc, indent=1))


def write_summary(tables, extra, out_dir=OUTPUTS):
    """All results tables plus a few scalars, in outputs/results_summary.json."""
    summary = {name: t.reset_index().to_dict("records") for name, t in tables.items()}
    summary.update(extra)
    (out_dir / "results_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return summary
