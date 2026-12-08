"""Model 2: tyre degradation with the fuel effect removed.

Three-stage fixed-effects fit on lap_ratio (lap time / pole time):
  1. within each driver's race: fuel (race progress) and an early-laps traffic term
  2. within each stint, fuel removed: degree-2 wear polynomial per compound + tyre age x track temp
  3. within each driver's race, fuel and wear fixed: compound offsets
Per-track wear-slope terms are fitted (ridge-shrunk) so track differences do not distort the shared
curves, but predictions use the shared curves only.
"""
import numpy as np
import pandas as pd

from ..common import paired_bootstrap
from ..config import SLICKS

DEGREE = 2
TRACK_PENALTY = {"t": 200.0, "tc": 500.0}   # ridge penalties on per-track and per-track x compound slopes


def wear_design(df, degree=DEGREE, track_temp=None, circuits=()):
    age = df.tyre_age.to_numpy(float)
    comp = df.compound.to_numpy()
    lap = df.lap_number.to_numpy(float)
    temp = df.track_temp.to_numpy(float) if track_temp is None else np.full(len(df), float(track_temp))
    X = {"prog": lap / df.race_laps.to_numpy(float), "early": np.clip(5.0 - lap, 0, None),
         "is_soft": (comp == "SOFT").astype(float), "is_hard": (comp == "HARD").astype(float)}
    for c in SLICKS:
        for k in range(1, degree + 1):
            X[f"a{k}_{c}"] = (age / 10) ** k * (comp == c)
    X["a_temp"] = age / 10 * (np.nan_to_num(temp, nan=35.0) - 35.0) / 10
    circuit = df.circuit_key.to_numpy()
    for t in circuits:
        X[f"t_{t}"] = age / 10 * (circuit == t)
        for c in SLICKS:
            X[f"tc_{t}_{c}"] = age / 10 * (circuit == t) * (comp == c)
    return pd.DataFrame(X, index=df.index)


def _within_fit(X, y, groups):
    """Least squares on deviations from group means; t_* / tc_* columns get a ridge penalty."""
    Xd = (X - X.groupby(groups).transform("mean")).to_numpy()
    yd = (y - y.groupby(groups).transform("mean")).to_numpy()
    pen = np.array([TRACK_PENALTY.get(c.split("_")[0], 0.0) for c in X.columns])
    A = np.vstack([Xd, np.diag(np.sqrt(pen))])
    b = np.concatenate([yd, np.zeros(len(pen))])
    return pd.Series(np.linalg.lstsq(A, b, rcond=None)[0], index=X.columns)


def fit(train, degree=DEGREE):
    circuits = sorted(train.circuit_key.unique())
    X = wear_design(train, degree, circuits=circuits)
    y = train.lap_ratio
    g = train.g.to_numpy()
    stint = (train.g * 10 + train.stint_number).to_numpy()
    shared = [c for c in X.columns if c.startswith("a")]
    track = [c for c in X.columns if c.startswith("t")]
    b_all = _within_fit(X, y, g)                                           # stage 1: fuel
    fuel = X[["prog", "early"]] @ b_all[["prog", "early"]]
    b_wear = _within_fit(X[shared + track], y - fuel, stint)               # stage 2: wear
    wear = X[shared + track] @ b_wear
    b_comp = _within_fit(X[["is_soft", "is_hard"]], y - fuel - wear, g)    # stage 3: compounds
    beta = pd.concat([b_all[["prog", "early"]], b_comp, b_wear[shared]])
    fe = (y - X[["prog", "early", "is_soft", "is_hard"] + shared + track] @ pd.concat([beta, b_wear[track]])).groupby(g).mean()
    race_fe = fe.groupby(train.groupby("g").race_session_key.first().reindex(fe.index).values).median()
    circuit_of_race = train.groupby("race_session_key").circuit_key.first()
    track_slope = {(t, c): float(b_wear[f"t_{t}"] + b_wear[f"tc_{t}_{c}"]) for t in circuits for c in SLICKS}
    return {"degree": degree, "beta": beta, "track_slope": track_slope, "global_base": float(race_fe.median()),
            "track_base": race_fe.groupby(circuit_of_race.reindex(race_fe.index).values).mean()}


def predict(m, df, pace_pct=0.0, track_temp=None):
    """Absolute lap ratio for laps of ONE race: circuit base x (1 + pace) + fuel, compound and wear."""
    X = wear_design(df, m["degree"], track_temp)
    circ = df.circuit_key.iloc[0]
    out = (X[m["beta"].index] @ m["beta"]).to_numpy()
    base = m["track_base"].get(circ, m["global_base"])
    return base * (1 + np.asarray(pace_pct, float) / 100) + out


def wear_curve(m, c, track_temp, max_age):
    """Wear-only loss (lap-ratio units) for tyre ages 0..max_age, forced to be non-decreasing."""
    a = np.arange(max_age + 1) / 10
    b = m["beta"]
    w = sum(b[f"a{k}_{c}"] * a ** k for k in range(1, m["degree"] + 1)) + b["a_temp"] * a * (track_temp - 35) / 10
    return np.maximum.accumulate(np.maximum(w - w[0], 0))


def walk_forward_fits(d):
    """One fit per test race, from earlier races only."""
    return {r: fit(d.cl[d.cl.race_order < r]) for r in d.test_orders}


def evaluate(d, models, lap_preds):
    """Lap-shape MAE (s): error in each lap's deviation from the driver's race mean, dry test races."""
    cl = d.cl
    races_ = [r for r in d.test_orders if (cl.race_order == r).sum() >= 200
              and d.races.loc[d.races.race_order == r, "race_session_key"].iloc[0] not in d.wet_races]
    t3 = cl[cl.race_order.isin(races_)].copy()
    t3 = t3.join(t3[["race_session_key", "driver_number", "lap_number"]].merge(
        lap_preds, how="left", on=["race_session_key", "driver_number", "lap_number"]).set_index(t3.index)[["p_xgb"]])
    for r in races_:
        tr = cl[cl.race_order < r]
        idx = t3.index[t3.race_order == r]
        slopes = {}
        for c in SLICKS:            # baseline: pooled within-stint slope, fuel not separated
            sub = tr[tr.compound == c]
            stint = sub.g * 10 + sub.stint_number
            x = sub.tyre_age - sub.tyre_age.groupby(stint).transform("mean")
            yy = sub.lap_ratio - sub.lap_ratio.groupby(stint).transform("mean")
            slopes[c] = float((x * yy).sum() / (x * x).sum())
        t3.loc[idx, "Per-compound slope (baseline)"] = t3.loc[idx, "compound"].map(slopes) * t3.loc[idx, "tyre_age"]
        t3.loc[idx, "Polynomial d=2"] = predict(models[r], t3.loc[idx])
    t3["Gradient boosting (XGBoost)"] = t3.p_xgb / t3.pole
    t3["No change"] = 0.0

    def shape_mae(col):
        pred = t3[col] - t3.groupby("g")[col].transform("mean")
        actual = t3.lap_ratio - t3.groupby("g").lap_ratio.transform("mean")
        return ((pred - actual).abs() * t3.pole).groupby(t3.race_order).mean()

    per_race = pd.DataFrame({c: shape_mae(c) for c in ["No change", "Per-compound slope (baseline)",
                                                       "Polynomial d=2", "Gradient boosting (XGBoost)"]})
    is_2026 = per_race.index.map(d.year_of) == 2026
    rows = []
    for c in per_race.columns:
        mae, lo, hi = paired_bootstrap(per_race[c])
        rows.append({"model": c, "MAE (s)": mae, "MAE lo": lo, "MAE hi": hi,
                     "MAE 2025": per_race.loc[~is_2026, c].mean(), "MAE 2026": per_race.loc[is_2026, c].mean()})
    return pd.DataFrame(rows).set_index("model")
