"""Model 1: lap time = pole x track prior x (1 + pace / 100) x (1 + shape).

The level comes from the track lap-ratio prior and Model 0b's pace; XGBoost learns only the shape
(lap ratio / driver's race-mean lap ratio - 1), which stops it using temperature as a track identifier.
"""
import pandas as pd
import xgboost as xgb

from ..config import PACE_START, SEED, SLICKS, TEST_START
from . import degradation

FEATURES = ["tyre_age", "compound_code", "lap_number", "prog", "air_temp", "track_temp", "pace_pred"]
XGB_PARAMS = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=20, tree_method="hist", n_jobs=-1, random_state=SEED)


def prepare(d):
    """Attach pace predictions and the track prior to every lap, and the shape target to clean laps."""
    laps = d.laps
    pace_key = d.dr.set_index(["race_session_key", "driver_number"])
    laps["pace_pred"] = pace_key.pace_pred.reindex(list(zip(laps.race_session_key, laps.driver_number))).values
    laps["pace_actual"] = pace_key.pace_actual.reindex(list(zip(laps.race_session_key, laps.driver_number))).values
    laps["track_prior"] = laps.race_order.map(d.races.set_index("race_order").track_prior)
    d.cl = d.cl.drop(columns=["pace_pred", "track_prior"], errors="ignore").join(laps[["pace_pred", "track_prior"]])
    d.cl["shape"] = d.cl.lap_ratio / d.cl.groupby("g").lap_ratio.transform("mean") - 1


def walk_forward(d, m2_models):
    """Predicted lap times (s) for every slick lap of each test race, from four engines."""
    laps, cl = d.laps, d.cl
    race_temp = laps.groupby("race_session_key")[["air_temp", "track_temp"]].mean()
    out = []
    model = None
    for r in d.test_orders:
        tr = cl[(cl.race_order < r) & (cl.race_order >= PACE_START)]
        model = xgb.XGBRegressor(**XGB_PARAMS).fit(tr[FEATURES], tr["shape"])
        te = laps[(laps.race_order == r) & laps.compound.isin(SLICKS)].copy()
        rk = te.race_session_key.iloc[0]
        te["air_temp"], te["track_temp"] = race_temp.loc[rk, "air_temp"], race_temp.loc[rk, "track_temp"]
        te["tyre_age"] = te.tyre_age.fillna(0)
        te["p_const"] = te.pole * te.track_prior * (1 + te.pace_pred / 100)
        te["p_xgb"] = te.p_const * (1 + model.predict(te[FEATURES]))
        te["p_struct"] = degradation.predict(m2_models[r], te, te.pace_pred) * te.pole
        te["p_oracle"] = degradation.predict(m2_models[r], te, te.pace_actual.fillna(te.pace_pred)) * te.pole
        out.append(te[["race_session_key", "driver_number", "lap_number", "p_const", "p_struct", "p_xgb", "p_oracle"]])
    return pd.concat(out), model


ENGINES = {"Constant lap per driver": "p_const", "Model 2 structural": "p_struct", "Model 1 XGBoost": "p_xgb",
           "Model 2, true pace (oracle)": "p_oracle"}


def evaluate(d, lap_preds):
    """Lap-time MAE (s) on clean laps of dry test races."""
    cl = d.cl
    ev = cl[(cl.race_order >= TEST_START) & ~cl.race_session_key.isin(d.wet_races)].merge(
        lap_preds, on=["race_session_key", "driver_number", "lap_number"])
    return pd.DataFrame({
        "MAE (s)": [(ev[c] - ev.lap_duration).abs().mean() for c in ENGINES.values()],
        "median AE (s)": [(ev[c] - ev.lap_duration).abs().median() for c in ENGINES.values()],
        "bias (s)": [(ev[c] - ev.lap_duration).mean() for c in ENGINES.values()]}, index=list(ENGINES))
