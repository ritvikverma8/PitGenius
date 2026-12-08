"""Model 0b: each driver's race pace relative to the field (%), the per-driver offset Model 1 needs.

Ridge with recency-weighted samples (half-life 24 races), walk-forwarded from race 6 so that later
models train on genuinely pre-race estimates. Before race 6 the qualifying gap is used.
"""
import pandas as pd

from ..common import decay, fit_model, paired_bootstrap, race_spearman, ridge
from ..config import PACE_START, TEST_START

FEATURES = ["quali_pace_rel", "fp1_pace_rel", "fp2_pace_rel", "has_fp2", "drv_pace_form",
            "team_pace_form", "team_quali_form", "quali_stage"]
HALF_LIFE = 24.0


def add_predictions(d):
    """Adds dr.pace_pred (walk-forward). Modifies d.dr in place."""
    dr = d.dr
    dr["pace_pred"] = dr.quali_pace_rel.fillna(0.0)
    for r in d.races.race_order[d.races.race_order >= PACE_START]:
        tr = dr[(dr.race_order < r) & dr.pace_actual.notna()]
        idx = dr.index[dr.race_order == r]
        mdl = fit_model(ridge(10.0), tr[FEATURES], tr.pace_actual, decay(tr.race_order, r, HALF_LIFE))
        dr.loc[idx, "pace_pred"] = mdl.predict(dr.loc[idx, FEATURES])


def evaluate(d):
    """MAE (% of lap) and Spearman vs the 'race pace = quali pace' baseline, test window."""
    dr = d.dr
    pe = dr[(dr.race_order >= TEST_START) & dr.pace_actual.notna()].assign(
        quali_baseline=lambda x: x.quali_pace_rel.fillna(0))
    cols = {"Quali gap (baseline)": "quali_baseline", "Ridge": "pace_pred"}
    per_race = pd.DataFrame({n: (pe[c] - pe.pace_actual).abs().groupby(pe.race_order).mean() for n, c in cols.items()})
    table = pd.DataFrame({"MAE (% of lap)": per_race.mean(),
                          "Spearman": [race_spearman(pe, c, "pace_actual") for c in cols.values()]})
    diff, lo, hi = paired_bootstrap(per_race["Ridge"] - per_race["Quali gap (baseline)"])
    table.loc["Ridge", "dMAE vs baseline 95% CI"] = f"{diff:+.3f} [{lo:+.3f}, {hi:+.3f}]"
    return table
