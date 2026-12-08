"""Model 0a: finishing position.

Ridge regression on positions gained (grid - finish), converted back to a position as
grid - predicted gain. Trained on finishers only. Each driver also gets an 80% range from the
10th-90th percentiles of earlier residuals.
"""
import numpy as np

from ..common import fit_model, ridge, score_positions
from ..config import TEST_START

FEATURES = ["grid_position", "quali_pos_f", "quali_gap_c", "quali_pace_rel", "grid_minus_quali", "quali_stage",
            "fp1_pace_rel", "fp2_pace_rel", "has_fp2", "drv_gain_form", "drv_finish_form", "team_finish_form",
            "drv_pace_form", "team_pace_form", "team_quali_form", "drv_n_prior", "track_overtake",
            "track_sc_rate", "street"]
MODEL_COL = "Ridge | base"


def make_model():
    return ridge(10.0)


def walk_forward(d):
    """Predict every test race from earlier races. Returns (predictions table, 80% range coverage)."""
    dr = d.dr
    m0 = dr[dr.race_order >= TEST_START].copy()
    m0["Grid (baseline)"] = m0.grid_position.astype(float)
    m0["Quali (baseline)"] = m0.quali_pos_f.astype(float)
    for r in d.test_orders:
        tr = dr[(dr.race_order < r) & dr.target_eligible]
        idx = m0.index[m0.race_order == r]
        mdl = fit_model(make_model(), tr[FEATURES], tr.positions_gained)
        m0.loc[idx, MODEL_COL] = m0.loc[idx, "grid_position"] - mdl.predict(m0.loc[idx, FEATURES])

    # 80% range: residuals of earlier test races; before 150 exist, the training fit's own residuals
    m0["pred_finish"] = m0[MODEL_COL]
    m0["resid"] = m0.finish_position - m0.pred_finish
    q10, q90 = {}, {}
    for r in d.test_orders:
        pool = m0.loc[(m0.race_order < r) & m0.target_eligible, "resid"]
        if len(pool) < 150:
            tr = dr[(dr.race_order < r) & dr.target_eligible]
            mdl = fit_model(make_model(), tr[FEATURES], tr.positions_gained)
            pool = tr.finish_position - (tr.grid_position - mdl.predict(tr[FEATURES]))
        q10[r], q90[r] = np.percentile(pool, [10, 90])
    field_size = m0.groupby("race_order").driver_number.transform("size")
    m0["range_lo"] = np.clip(np.round(m0.pred_finish + m0.race_order.map(q10)), 1, field_size)
    m0["range_hi"] = np.clip(np.round(m0.pred_finish + m0.race_order.map(q90)), 1, field_size)
    m0["pred_rank"] = m0.groupby("race_order").pred_finish.rank(method="first")
    e = m0[m0.target_eligible]
    coverage = float(((e.finish_position >= e.range_lo) & (e.finish_position <= e.range_hi)).mean())
    return m0, coverage


def evaluate(m0):
    """Metrics table: grid and quali baselines vs the model."""
    table, _ = score_positions(m0, ["Grid (baseline)", "Quali (baseline)", MODEL_COL])
    return table
