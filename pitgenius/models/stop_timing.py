"""Stop-timing calibration: the tyre-age cost teams act on but lap times do not show.

Model 2 fits lap times well within a stint (residuals by stint lap stay within about +-0.25 s up to
lap 20, and are negative for long stints: only sets that are still good get run that long). By lap
times alone the fastest plan stops about 8 laps later than teams do. Teams pay for the undercut, for
clean air and above all for not running into the tyre cliff, which never shows up in lap times because
they stop before it (the cars that would show it are not in the data).

So the cost teams act on is learned from their choices (revealed preference), like the start-compound
term (simulator.fit_start_penalty): an extra cost per lap of theta_c x (tyre age / 10)^2 seconds on
compound c. For each earlier race's top-10 finisher with an all-slick 1- or 2-stop race and every stop
under green flags, the choice set is every timing of the same compound sequence (stints of MIN_STINT
laps or more); the probability of a timing is proportional to
    exp(-(Model 2 tyre cost + theta . age features) / tau).
theta and tau are fitted by maximum likelihood (weak L2 pull of theta to 0). The term is used for
strategy decisions only (pre-race recommendation, live engine), never for lap-time predictions.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ..config import COMP_CODE, SLICKS

MIN_STINT = 6
L2 = 0.05            # pull of theta towards 0 (per s^2 of theta, per row)
CODE_COMP = {v: k for k, v in COMP_CODE.items()}


def age_feature(max_age):
    """G[a] = sum over tyre ages 0..a-1 of (age / 10)^2: cumulative extra-cost feature of a set's first a laps."""
    return np.concatenate([[0.0], np.cumsum((np.arange(max_age + 1) / 10.0) ** 2)])


def _interp(table, a):
    g = np.arange(len(table))
    return np.interp(a, g, table)


def choice_rows(d, races, m2, max_cars=10):
    """Training rows from `races` (race_orders), costed with the Model 2 fit m2 (seconds, pole-scaled).
    Each row: base [K] tyre cost of every timing, F [K, 3] age features per compound, chosen index."""
    from ..simulator import model2_cost
    from .. import racesim
    rows = []
    rinfo = d.races.set_index("race_order")
    pits = d.pits[d.pits.tyre_stop]
    for r in races:
        rw = rinfo.loc[r]
        n = int(rw.race_laps)
        temp = float(rw.mean_track_temp) if pd.notna(rw.mean_track_temp) else 35.0
        dr = d.dr[(d.dr.race_order == r) & d.dr.target_eligible & (d.dr.finish_position <= max_cars)]
        if dr.empty:
            continue
        drivers = dr.driver_number.to_numpy(int)
        comps, stops, start_age = racesim.actual_strategies(d, r, drivers)
        max_age = n + 30
        cum = {c: np.concatenate([[0.0], np.cumsum(model2_cost(m2, c, temp, max_age) * rw.pole)]) for c in SLICKS}
        G = age_feature(max_age)
        P = pits[pits.race_order == r]
        L = d.laps[d.laps.race_order == r].set_index(["driver_number", "lap_number"]).tyre_age
        for i, drv in enumerate(drivers):
            ps = [int(p) for p in stops[i] if p >= 0]
            if len(ps) not in (1, 2):
                continue
            mine = P[P.driver_number == drv]
            if (mine.lap_status.fillna("GREEN") != "GREEN").any():
                continue
            seq = [CODE_COMP[int(c)] for c in comps[i][:len(ps) + 1]]
            if len(set(seq)) < 2:
                continue
            ages = [float(start_age[i])] + [float(L.get((drv, p + 1), 0.0) or 0.0) for p in ps]
            ages = [0.0 if np.isnan(a) else a for a in ages]
            if len(ps) == 1:
                p = np.arange(MIN_STINT, n - MIN_STINT + 1)
                if not (MIN_STINT <= ps[0] <= n - MIN_STINT):
                    continue
                bounds = [np.zeros_like(p), p, np.full_like(p, n)]
                chosen = int(np.nonzero(p == ps[0])[0][0])
            else:
                p1, p2 = np.meshgrid(np.arange(MIN_STINT, n - 2 * MIN_STINT + 1), np.arange(2 * MIN_STINT, n - MIN_STINT + 1), indexing="ij")
                ok = p2 - p1 >= MIN_STINT
                p1, p2 = p1[ok], p2[ok]
                hit = np.nonzero((p1 == ps[0]) & (p2 == ps[1]))[0]
                if not len(hit):
                    continue
                bounds = [np.zeros_like(p1), p1, p2, np.full_like(p1, n)]
                chosen = int(hit[0])
            base = np.zeros(len(bounds[1]))
            F = np.zeros((len(base), len(SLICKS)))
            for j, c in enumerate(seq):
                a0, k = ages[j], bounds[j + 1] - bounds[j]
                base += _interp(cum[c], a0 + k) - _interp(cum[c], a0)
                F[:, SLICKS.index(c)] += _interp(G, a0 + k) - _interp(G, a0)
            rows.append({"race_order": int(r), "driver_number": int(drv), "base": base - base.min(), "F": F,
                         "chosen": chosen, "stops": ps, "seq": seq})
    return rows


def fit(rows):
    """theta {compound: s per (age/10)^2 per lap} and tau (s); None without data."""
    if not rows:
        return None
    K = max(len(r["base"]) for r in rows)
    R = len(rows)
    base = np.full((R, K), 0.0)
    F = np.zeros((R, K, len(SLICKS)))
    mask = np.zeros((R, K), bool)
    ch = np.zeros(R, int)
    for i, r in enumerate(rows):
        k = len(r["base"])
        base[i, :k], F[i, :k], mask[i, :k], ch[i] = r["base"], r["F"], True, r["chosen"]
    used = F.reshape(-1, len(SLICKS)).any(0)            # compounds that appear at all
    idx = np.arange(R)

    def nll(x):
        th, tau = x[:-1], np.exp(x[-1])
        C = base + F @ th
        u = np.where(mask, -C / tau, -np.inf)
        m = u.max(1, keepdims=True)
        e = np.exp(u - m)
        Z = e.sum(1, keepdims=True)
        p = e / Z
        lp_ch = u[idx, ch] - (m[:, 0] + np.log(Z[:, 0]))
        val = -lp_ch.mean() + L2 * (th ** 2).sum()
        EF = np.einsum("rk,rkc->rc", p, F)
        g_th = ((F[idx, ch] - EF) / tau).mean(0) + 2 * L2 * th
        Cu = np.where(mask, C, 0.0)
        EC = (p * Cu).sum(1)
        g_s = (-(C[idx, ch] - EC) / tau).mean()       # d/d log tau
        return val, np.r_[g_th, g_s]

    bounds = [(0.0, 50.0) if u else (0.0, 0.0) for u in used] + [(np.log(0.05), np.log(200.0))]
    res = minimize(nll, np.r_[np.zeros(len(SLICKS)), np.log(5.0)], jac=True, method="L-BFGS-B", bounds=bounds)
    th = res.x[:-1]
    return {"theta": {c: float(th[i]) for i, c in enumerate(SLICKS)}, "tau": float(np.exp(res.x[-1])),
            "rows": R, "nll": float(res.fun)}


def extra_cost(theta, c, max_age):
    """Extra cost (s) per lap on compound c at tyre ages 0..max_age."""
    return (theta or {}).get(c, 0.0) * (np.arange(max_age + 1) / 10.0) ** 2


def fit_for(d, r, m2, first=8):
    """Fitted on the simulated races in [first, r), costed with m2 (the Model 2 fit for race r)."""
    from ..simulator import sim_races
    races = [int(x) for x in sim_races(d, first).race_order if x < r]
    return fit(choice_rows(d, races, m2))
