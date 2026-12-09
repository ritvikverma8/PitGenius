"""The full walk-forward backtest: every production model, evaluated on the 44 test races.

Order matters (later models use earlier outputs), and it mirrors the coursework notebook so the
numbers reproduce exactly.
"""
import time
import warnings

import pandas as pd

from . import dataset, outputs, racesim, simulator
from .config import OUTPUTS
from .models import degradation, dnf, finishing, laptime, overtaking, pace, pitloss, position, safety_car


def run_backtest(write=True, out_dir=OUTPUTS, log=print, last_race=None):
    """last_race: run as of that race_order (None = all races on disk)."""
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    t0 = time.time()
    step = lambda msg: log(f"[{time.time() - t0:6.1f}s] {msg}")

    d = dataset.load(last_race=last_race)
    dataset.add_features(d)
    step(f"data: {len(d.races)} races, {len(d.dr)} driver-races, {len(d.laps):,} laps; {len(d.test_orders)} test races")

    m0, coverage = finishing.walk_forward(d)
    m0_table = finishing.evaluate(m0)
    step(f"Model 0a finishing position: MAE {m0_table.loc[finishing.MODEL_COL, 'MAE']:.3f} "
         f"(grid {m0_table.loc['Grid (baseline)', 'MAE']:.3f}), range coverage {coverage:.3f}")

    pace.add_predictions(d)
    pace_table = pace.evaluate(d)
    step(f"Model 0b race pace: MAE {pace_table.loc['Ridge', 'MAE (% of lap)']:.3f}%")

    dn = dnf.walk_forward(d)
    dnf_table = dnf.evaluate(dn)
    dnf.attach(d, dn)
    step(f"Model 0c DNF: Brier skill {dnf_table.loc[dnf.MODEL_COL, 'Brier skill']:+.3f}")

    st = pitloss.build_stops(d)
    m2_models = degradation.walk_forward_fits(d)
    pace_key = d.dr.set_index(["race_session_key", "driver_number"])
    laptime.prepare(d)
    lap_preds, _ = laptime.walk_forward(d, m2_models)
    m1_table = laptime.evaluate(d, lap_preds)
    t3_table = degradation.evaluate(d, m2_models, lap_preds)
    step(f"Model 1 lap time: MAE {m1_table.loc['Model 1 XGBoost', 'MAE (s)']:.3f} s; "
         f"Model 2 lap shape: {t3_table.loc['Polynomial d=2', 'MAE (s)']:.3f} s")

    replay_table = simulator.replay(d, st, lap_preds)
    bt, bt_summary, recs, start_choices = simulator.backtest(d, st, m2_models)
    step(f"strategy: stop count {bt_summary.loc['stop count matches top-10 mode', 'simulator']:.3f}, "
         f"first-stop error {bt_summary.loc['first-stop lap error (laps)', 'simulator']:.2f} laps; "
         f"replay Spearman {replay_table.loc['Model 2 structural', 'Spearman vs finish']:.3f}")

    position.add_sim_features(d)
    m3_table, keep_m3 = position.evaluate(d, m0)

    pairs = overtaking.build_pairs(d, pitloss.lap_durations(d), pace_key)
    ov_table = overtaking.evaluate(overtaking.walk_forward(d, pairs))
    step(f"overtaking: PR-AUC {ov_table.loc[overtaking.MODEL_COL, 'PR-AUC']:.3f}, "
         f"ROC AUC {ov_table.loc[overtaking.MODEL_COL, 'ROC AUC']:.3f}")

    mc_rows = racesim.replay_rows(racesim.replay(d, st, m2_models, pairs))
    replay_table = pd.concat([replay_table, mc_rows])
    step(f"multi-car replay: Spearman {mc_rows.loc[racesim.MC_ENGINE, 'Spearman vs finish']:.3f} "
         f"(grid {mc_rows.loc[racesim.MC_GRID, 'Spearman vs finish']:.3f})")

    hmm_table = safety_car.evaluate(safety_car.walk_forward(safety_car.build_laps(d)))
    step(f"safety-car HMM: macro F1 {hmm_table.loc['HMM, Viterbi', 'macro F1']:.3f}")

    tables = {"model0_finish": m0_table, "model0_pace": pace_table, "model0_dnf": dnf_table,
              "model1_laptime": m1_table, "t3_degradation": t3_table, "replay": replay_table,
              "strategy_backtest": bt_summary, "model3": m3_table, "overtaking": ov_table, "safety_car_hmm": hmm_table}
    extra = {"test_races": len(d.test_orders), "model0_best": finishing.MODEL_COL,
             "model0_range_coverage_80": coverage, "simulator_degradation_model": "Polynomial d=2",
             "model3_kept": keep_m3}
    if write:
        out_dir.mkdir(parents=True, exist_ok=True)
        outputs.write_predictions(d, m0, recs, out_dir)
        outputs.write_summary(tables, extra, out_dir)
        step(f"wrote {out_dir / 'predictions'} and {out_dir / 'results_summary.json'}")
    return {"tables": tables, "extra": extra, "recs": recs, "m0": m0, "data": d, "start_choices": start_choices}
