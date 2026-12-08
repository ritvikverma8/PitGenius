"""Safety-car detection with a hidden Markov model (groundwork for Project A).

Per lap, two observations from all cars: pace = log(field median lap / race median lap) and
spread = log(IQR of lap times as % of the median + 0.05). Hidden states GREEN / VSC / SC with
diagonal Gaussian emissions; supervised maximum likelihood; decoded with Viterbi.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from ..common import paired_bootstrap
from ..config import TEST_START

STATES = ["GREEN", "VSC", "SC"]
OBS = ["x_pace", "x_spread"]


def build_laps(d):
    laps = d.laps
    hl = laps[(laps.lap_number >= 2) & laps.lap_duration.notna() & ~laps.race_session_key.isin(d.red_races)]
    per_lap = hl.groupby(["race_session_key", "race_order", "lap_number"]).agg(
        med=("lap_duration", "median"), q1=("lap_duration", lambda v: v.quantile(0.25)),
        q3=("lap_duration", lambda v: v.quantile(0.75)), n=("lap_duration", "size"),
        sc=("status", lambda v: (v == "SC").mean()), vsc=("status", lambda v: (v == "VSC").mean())).reset_index()
    per_lap = per_lap[per_lap.n >= 5].sort_values(["race_order", "lap_number"]).reset_index(drop=True)
    per_lap["state"] = np.select([per_lap.sc >= 0.5, per_lap.vsc >= 0.5], [2, 1], 0)
    per_lap["x_pace"] = np.log(per_lap.med / per_lap.groupby("race_session_key").med.transform("median"))
    per_lap["x_spread"] = np.log((per_lap.q3 - per_lap.q1) / per_lap.med * 100 + 0.05)
    return {r: g for r, g in per_lap.groupby("race_order")}


def log_gauss(X, means, variances):
    """log N(x | mean_k, diag(var_k)) for every lap and state: shape (T, K)."""
    return -0.5 * (((X[:, None, :] - means[None]) ** 2 / variances[None]) + np.log(2 * np.pi * variances[None])).sum(-1)


def forward_backward(logB, pi, A):
    """Scaled forward-backward (Bishop 13.2.4): posteriors gamma, summed pairwise posteriors xi, log-likelihood."""
    T, K = logB.shape
    shift = logB.max(1, keepdims=True)
    B = np.exp(logB - shift)
    alpha, c = np.zeros((T, K)), np.zeros(T)
    a = pi * B[0]
    c[0] = a.sum()
    alpha[0] = a / c[0]
    for t in range(1, T):
        a = (alpha[t - 1] @ A) * B[t]
        c[t] = a.sum()
        alpha[t] = a / c[t]
    beta = np.ones((T, K))
    xi = np.zeros((K, K))
    for t in range(T - 2, -1, -1):
        beta[t] = A @ (B[t + 1] * beta[t + 1]) / c[t + 1]
        xi += alpha[t][:, None] * A * (B[t + 1] * beta[t + 1])[None, :] / c[t + 1]
    return alpha * beta, xi, np.log(c).sum() + shift.sum()


def viterbi(logB, pi, A):
    """Most probable state sequence."""
    T, K = logB.shape
    logA = np.log(A)
    delta = np.log(pi) + logB[0]
    back = np.zeros((T, K), int)
    for t in range(1, T):
        cand = delta[:, None] + logA
        back[t] = cand.argmax(0)
        delta = cand.max(0) + logB[t]
    path = np.zeros(T, int)
    path[-1] = delta.argmax()
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def fit(seqs):
    """Maximum likelihood with known states: transition counts (plus one), per-state Gaussian moments."""
    X = np.vstack([g[OBS].to_numpy() for g in seqs])
    z = np.concatenate([g.state.to_numpy() for g in seqs])
    pi = np.bincount([g.state.iloc[0] for g in seqs], minlength=3) + 1.0
    A = np.ones((3, 3))
    for g in seqs:
        np.add.at(A, (g.state.to_numpy()[:-1], g.state.to_numpy()[1:]), 1)
    means = np.array([X[z == k].mean(0) for k in range(3)])
    variances = np.array([X[z == k].var(0) + 1e-4 for k in range(3)])
    return pi / pi.sum(), A / A.sum(1, keepdims=True), means, variances


def _fit_rule(seqs):
    """Baseline: slow lap -> neutralised; among those, low spread -> SC. Thresholds tuned on training races."""
    d = pd.concat(seqs)
    neutral = d.state > 0
    t_pace = max(np.quantile(d.x_pace, np.linspace(0.5, 0.99, 50)), key=lambda t: f1_score(neutral, d.x_pace > t))
    slow = d[d.state > 0]
    t_spread = max(np.quantile(slow.x_spread, np.linspace(0.05, 0.95, 37)),
                   key=lambda t: ((slow.x_spread < t) == (slow.state == 2)).mean())
    return t_pace, t_spread


def walk_forward(race_seqs):
    rows = []
    for r, g in race_seqs.items():
        if r < TEST_START:
            continue
        train = [s for rr, s in race_seqs.items() if rr < r]
        t_pace, t_spread = _fit_rule(train)
        pi, A, means, variances = fit(train)
        out = g[["race_order", "lap_number", "state"]].copy()
        out["Threshold rule (baseline)"] = np.where(g.x_pace > t_pace, np.where(g.x_spread < t_spread, 2, 1), 0)
        out["HMM, Viterbi"] = viterbi(log_gauss(g[OBS].to_numpy(), means, variances), pi, A)
        rows.append(out)
    return pd.concat(rows)


def _runs(mask):
    idx = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return list(zip(idx[::2], idx[1::2]))


def evaluate(pred):
    methods = ["Threshold rule (baseline)", "HMM, Viterbi"]
    y = pred.state.to_numpy()
    rows = []
    for m in methods:
        p = pred[m].to_numpy()
        detected = total = false_alarms = 0
        for _, g in pred.groupby("race_order"):
            true_n, pred_n = g.state.to_numpy() > 0, g[m].to_numpy() > 0
            for a, b in _runs(true_n):
                total += 1
                detected += pred_n[a:b].any()
            false_alarms += sum(not true_n[a:b].any() for a, b in _runs(pred_n))
        err_rate = pred.assign(e=pred[m] != pred.state).groupby("race_order").e.mean()
        rows.append({"method": m, "neutralised F1": f1_score(y > 0, p > 0), "SC F1": f1_score(y == 2, p == 2),
                     "VSC F1": f1_score(y == 1, p == 1), "macro F1": f1_score(y, p, average="macro"),
                     "accuracy": (y == p).mean(), "periods detected": detected / total,
                     "false alarms per race": false_alarms / pred.race_order.nunique(), "_err": err_rate})
    base_err = rows[0]["_err"]
    for row in rows:
        diff, lo, hi = paired_bootstrap(row["_err"] - base_err)
        row["lap error vs rule (95% CI)"] = f"{diff:+.4f} [{lo:+.4f}, {hi:+.4f}]"
    return pd.DataFrame(rows).drop(columns="_err").set_index("method")
