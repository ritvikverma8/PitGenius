"""Overtaking model: probability a car passes the car ahead on the next lap.

Running order comes from each lap's line-crossing time (date_start). Each row is an attacker /
car-ahead pair at the start of lap n (gap <= 3 s, green flag, slicks, neither car pitting); the label
is 1 if the attacker crosses the line first at the start of lap n+1. Gradient boosting.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from ..common import paired_bootstrap
from ..config import COMP_CODE, SEED, SLICKS, TEST_START

FEATURES = ["log_gap", "within_1s", "tyre_adv", "comp_adv", "last_lap_adv", "pace_adv", "prog", "restart",
            "pos", "track_overtake", "era26"]
MODEL_COL = "Gradient boosting"
BASELINE_COL = "Gap-bin rate (baseline)"


def make_model():
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=300, min_samples_leaf=50,
                                          l2_regularization=1.0, random_state=SEED)


def build_pairs(d, dur, pace_key):
    laps = d.laps
    ov = laps[["race_session_key", "race_order", "year", "driver_number", "lap_number", "date_start", "status",
               "is_restart_lap", "is_pit_in_lap", "is_pit_out_lap", "compound", "tyre_age"]].copy()
    ov["t"] = pd.to_datetime(ov.date_start, utc=True, format="ISO8601")
    ov = ov.dropna(subset=["t"]).sort_values(["race_session_key", "lap_number", "t"])
    by_lap = ov.groupby(["race_session_key", "lap_number"])
    ov["pos"] = by_lap.cumcount() + 1
    ov["ahead"] = by_lap.driver_number.shift(1)
    ov["gap"] = (ov.t - by_lap.t.shift(1)).dt.total_seconds()

    ahead_cols = ["status", "is_pit_in_lap", "is_pit_out_lap", "compound", "tyre_age"]
    pairs = ov.dropna(subset=["ahead"]).merge(
        ov[["race_session_key", "lap_number", "driver_number"] + ahead_cols].rename(
            columns={"driver_number": "ahead", **{c: f"a_{c}" for c in ahead_cols}}),
        on=["race_session_key", "lap_number", "ahead"])
    pairs["ahead"] = pairs.ahead.astype(int)
    t_cross = ov.set_index(["race_session_key", "driver_number", "lap_number"]).t
    pairs["t_next"] = t_cross.reindex(list(zip(pairs.race_session_key, pairs.driver_number, pairs.lap_number + 1))).to_numpy()
    pairs["a_t_next"] = t_cross.reindex(list(zip(pairs.race_session_key, pairs.ahead, pairs.lap_number + 1))).to_numpy()
    pairs["last_lap_adv"] = (dur.reindex(list(zip(pairs.race_session_key, pairs.ahead, pairs.lap_number - 1))).to_numpy()
                             - dur.reindex(list(zip(pairs.race_session_key, pairs.driver_number, pairs.lap_number - 1))).to_numpy())
    keep = ((pairs.lap_number >= 2) & (pairs.gap <= 3.0) & (pairs.status == "GREEN") & (pairs.a_status == "GREEN")
            & ~pairs.is_pit_in_lap & ~pairs.is_pit_out_lap & ~pairs.a_is_pit_in_lap & ~pairs.a_is_pit_out_lap
            & pairs.compound.isin(SLICKS) & pairs.a_compound.isin(SLICKS) & pairs.t_next.notna() & pairs.a_t_next.notna())
    pairs = pairs[keep].copy()
    pairs["passed"] = (pairs.t_next < pairs.a_t_next).astype(int)

    pairs["pace_adv"] = (pace_key.pace_pred.reindex(list(zip(pairs.race_session_key, pairs.ahead))).to_numpy()
                         - pace_key.pace_pred.reindex(list(zip(pairs.race_session_key, pairs.driver_number))).to_numpy())
    pairs["log_gap"] = np.log(pairs.gap.clip(0.05, 3.0))
    pairs["within_1s"] = (pairs.gap < 1.0).astype(int)
    pairs["tyre_adv"] = pairs.a_tyre_age - pairs.tyre_age
    pairs["comp_adv"] = pairs.a_compound.map(COMP_CODE) - pairs.compound.map(COMP_CODE)
    pairs["last_lap_adv"] = pairs.last_lap_adv.clip(-3, 3)
    pairs["prog"] = pairs.lap_number / pairs.race_order.map(d.race_laps_of)
    pairs["restart"] = pairs.is_restart_lap.astype(int)
    pairs["track_overtake"] = pairs.race_order.map(d.dr.groupby("race_order").track_overtake.first())
    pairs["era26"] = (pairs.year == 2026).astype(int)
    pairs["gap_bin"] = pd.cut(pairs.gap, [0, 0.5, 1.0, 1.5, 2.0, 3.0], labels=False, include_lowest=True)
    return pairs


def walk_forward(d, pairs):
    ovt = pairs[pairs.race_order >= TEST_START].copy()
    for r in d.test_orders:
        tr = pairs[pairs.race_order < r]
        idx = ovt.index[ovt.race_order == r]
        if len(idx) == 0:
            continue
        rate = tr.groupby(["era26", "gap_bin"]).passed.mean()
        keys = pd.MultiIndex.from_arrays([ovt.loc[idx, "era26"], ovt.loc[idx, "gap_bin"]])
        ovt.loc[idx, BASELINE_COL] = rate.reindex(keys).fillna(tr.passed.mean()).to_numpy()
        ovt.loc[idx, MODEL_COL] = make_model().fit(tr[FEATURES], tr.passed).predict_proba(ovt.loc[idx, FEATURES])[:, 1]
    return ovt


def evaluate(ovt):
    y = ovt.passed
    cols = [BASELINE_COL, MODEL_COL]
    per_race_ll = {c: (-(y * np.log(ovt[c].clip(1e-4)) + (1 - y) * np.log((1 - ovt[c]).clip(1e-4)))).groupby(ovt.race_order).mean()
                   for c in cols}
    rows = []
    for c in cols:
        _, lo, hi = paired_bootstrap(per_race_ll[c] - per_race_ll[BASELINE_COL])
        counts = ovt.groupby("race_order").agg(p=(c, "sum"), a=("passed", "sum"))
        rows.append({"model": c, "log loss": log_loss(y, ovt[c].clip(1e-4, 1 - 1e-4)), "dLogLoss 95% CI": f"[{lo:+.4f}, {hi:+.4f}]",
                     "Brier": brier_score_loss(y, ovt[c]), "ROC AUC": roc_auc_score(y, ovt[c]),
                     "PR-AUC": average_precision_score(y, ovt[c]), "pass-count MAE per race": (counts.p - counts.a).abs().mean(),
                     "pass-count corr": counts[["p", "a"]].corr().iloc[0, 1]})
    return pd.DataFrame(rows).set_index("model")
