"""Model 0c: probability a driver does not finish (DNF).

Logistic regression with recency-weighted samples (half-life 12 races, because the 2026 reset made
reliability non-stationary). Rows: dnf_eligible (DNS and DSQ excluded).
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..common import decay, fit_model, paired_bootstrap
from ..config import TEST_START

FEATURES = ["drv_dnf_rate", "team_dnf_rate", "season_dnf_rate", "grid_position", "track_dnf_rate",
            "track_sc_rate", "street"]
HALF_LIFE = 12.0
MODEL_COL = "Logistic, recency-weighted (production)"


def make_model():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))


def walk_forward(d):
    """P(DNF) for every eligible driver in the test window, plus the two baseline rates."""
    dr = d.dr
    dn = dr[(dr.race_order >= TEST_START) & dr.dnf_eligible].copy()
    dn["Constant rate (baseline)"] = dn.prior_dnf_rate
    dn["Season-to-date (baseline)"] = dn.season_dnf_rate
    for r in d.test_orders:
        tr = dr[(dr.race_order < r) & dr.dnf_eligible]
        idx = dn.index[dn.race_order == r]
        clf = fit_model(make_model(), tr[FEATURES], tr.dnf.astype(int), decay(tr.race_order, r, HALF_LIFE))
        dn.loc[idx, MODEL_COL] = clf.predict_proba(dn.loc[idx, FEATURES])[:, 1]
    return dn


def attach(d, dn):
    """Adds dr.p_dnf from the walk-forward predictions."""
    d.dr = d.dr.merge(dn[["race_session_key", "driver_number", MODEL_COL]].rename(columns={MODEL_COL: "p_dnf"}),
                      on=["race_session_key", "driver_number"], how="left")


def evaluate(dn):
    """Brier, Brier skill vs the season-to-date rate (with race-level CI), log loss, AUC."""
    y = dn.dnf.astype(int)
    cols = ["Constant rate (baseline)", "Season-to-date (baseline)", MODEL_COL]
    brier_per_race = {c: ((dn[c] - y) ** 2).groupby(dn.race_order).mean() for c in cols}
    base_brier = brier_score_loss(y, dn["Season-to-date (baseline)"])
    rows = []
    for c in cols:
        _, lo, hi = paired_bootstrap(brier_per_race[c] - brier_per_race["Season-to-date (baseline)"])
        brier = brier_score_loss(y, dn[c])
        rows.append({"model": c, "Brier": brier, "Brier skill": 1 - brier / base_brier,
                     "skill lo": -hi / base_brier, "skill hi": -lo / base_brier,
                     "log loss": log_loss(y, dn[c].clip(1e-4, 1 - 1e-4)),
                     "AUC": roc_auc_score(y, dn[c]) if dn[c].nunique() > 1 else np.nan, "mean p": dn[c].mean()})
    return pd.DataFrame(rows).set_index("model")
