"""Small helpers used across models and evaluation."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import SEED


def decay(orders, r, hl):
    """Recency weight that halves every `hl` races before race r."""
    return 0.5 ** ((r - np.asarray(orders, float)) / hl)


def fit_model(model, X, y, w=None):
    """Fit a model or pipeline, passing sample weights to the last step."""
    if w is None:
        return model.fit(X, y)
    if isinstance(model, Pipeline):
        return model.fit(X, y, **{f"{model.steps[-1][0]}__sample_weight": w})
    return model.fit(X, y, sample_weight=w)


def ridge(alpha=10.0):
    """The standard Ridge pipeline: median imputation with missing indicators, scaling, Ridge."""
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge(alpha=alpha))


def race_spearman(df, pred, actual="finish_position"):
    """Mean per-race Spearman rank correlation."""
    vals = [spearmanr(g[pred], g[actual]).statistic for _, g in df.groupby("race_order")
            if len(g) > 2 and g[pred].nunique() > 1]
    return float(np.nanmean(vals))


def paired_bootstrap(per_race, n=4000):
    """Mean and 95% CI of a per-race metric (or per-race difference), resampling races."""
    d = np.asarray(per_race, float)
    boots = np.random.default_rng(SEED).choice(d, size=(n, len(d)), replace=True).mean(1)
    return d.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def score_positions(df, cols):
    """Finishing-position metrics on finishers, with race-level CIs. Returns (table, per-race MAE)."""
    e = df[df.target_eligible]
    per_race = pd.DataFrame({c: (e[c] - e.finish_position).abs().groupby(e.race_order).mean() for c in cols})
    rows = []
    for c in cols:
        err = e[c] - e.finish_position
        mae, lo, hi = paired_bootstrap(per_race[c])
        d, dlo, dhi = paired_bootstrap(per_race[c] - per_race["Grid (baseline)"])
        rows.append({"model": c, "MAE": mae, "MAE lo": lo, "MAE hi": hi, "RMSE": np.sqrt((err ** 2).mean()),
                     "Spearman": race_spearman(e, c), "within 2 places": (err.abs() <= 2).mean(),
                     "dMAE vs grid": d, "dMAE 95% CI": f"[{dlo:+.2f}, {dhi:+.2f}]",
                     "races better than grid": (per_race[c] < per_race["Grid (baseline)"] - 1e-9).mean()})
    return pd.DataFrame(rows).set_index("model"), per_race
