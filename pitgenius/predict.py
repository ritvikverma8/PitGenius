"""Next-race mode: predictions for a race that has not been run yet.

The upcoming race is appended to the completed races with empty results, and the same walk-forward
functions used by the backtest predict it from all earlier races. Output: the same per-race JSON as
the backtest (actual_finish null), written to outputs/upcoming/.

    python -m pitgenius pull-upcoming                  # after qualifying: fetch the next race weekend
    python -m pitgenius predict data/openf1/upcoming/<folder>
"""
import json
import warnings
from pathlib import Path

from . import dataset, outputs, simulator
from .config import OUTPUTS
from .ingest import upcoming
from .models import degradation, dnf, finishing, pace, pitloss, position


def predict(folder, last_race=None, race_laps=None, out_dir=OUTPUTS / "upcoming", write=True, log=print):
    """Predict the race in `folder`. last_race limits the history (used to replay a past race as if
    it were upcoming); race_laps overrides the lap-count estimate."""
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    history = dataset.load(last_race=last_race)
    r = int(history.races.race_order.max()) + 1
    race_row, rows, info = upcoming.build_rows(folder, history.races, r, race_laps)
    log(f"{race_row['year']} {race_row['circuit']}: {info['n_drivers']} drivers, {info['race_laps']} laps "
        f"({info['race_laps_source']}), track {info['track_temp_c']} C ({info['track_temp_source']})")

    d = dataset.load(last_race=last_race, upcoming=(race_row, rows))
    dataset.add_features(d)
    m0, _ = finishing.walk_forward(d)
    pace.add_predictions(d)
    dn = dnf.walk_forward(d)
    dnf.attach(d, dn)
    st = pitloss.build_stops(d)
    m2 = degradation.fit(d.cl[d.cl.race_order < r])
    rec = simulator.recommend(d, st, m2, r)
    position.add_sim_features(d)

    doc = outputs.race_doc(d, outputs._driver_table(d, m0), rec, r)
    doc["race"]["status"] = "upcoming"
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
