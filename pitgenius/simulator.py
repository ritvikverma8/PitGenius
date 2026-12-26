"""Strategy simulator: recommends a pit strategy and pit window from pre-race information.

Candidates: every 1-stop and 2-stop plan with at least two dry compounds, stints of 6 laps or more and
no longer than the 95th-percentile stint length per compound in earlier races. Each plan is costed in
400 sampled safety-car / VSC scenarios: compound offsets + wear (Model 2) + each stop's pit loss
(Model 4) for that lap's condition. Base pace and fuel are equal for every plan, so they cancel.

Start-compound term (step 11): each car is simulated alone in clean air, so the simulator cannot see
what starting on a harder tyre costs at the start and in traffic, and the best Hard-start and
Medium-start plans usually differ by under a second. A per-compound start cost (seconds, Medium = 0)
is learned from earlier races' top-10 start choices with a logit choice model
P(start = c) proportional to exp(-(simulated cost of the best c-start plan + start cost of c) / tau),
and added to every plan by its first compound.

Tyre ages (step 12): each stint starts at the mean tyre age seen at that point in earlier dry races
(first stint vs later stints, per compound; tyre_ages), not a fixed 2 laps for the first stint.
"""
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .config import COMP_LETTER, SEED, SLICKS, TEST_START
from .models import degradation, pitloss, stop_timing

N_SCEN, MIN_STINT, START_AGE, WINDOW_TOL = 400, 6, 2, 3.0
START_FIRST = 8          # earliest race whose start choices train the start-compound term
COUNT_TAU = (0.5, 60.0)    # bounds (s) on the stop-count choice scale: a flat share would send it to infinity
COUNT_TAU_MAX = COUNT_TAU[1]
START_L2 = 0.01          # weak pull of the start costs towards 0 (per 10 s), for the first races
LETTER_COMP = {v: k for k, v in COMP_LETTER.items()}


def model2_cost(m2_model, c, temp, max_age):
    """Per-lap compound offset + wear (lap-ratio units) for tyre ages 0..max_age."""
    m = m2_model
    return (m["beta"]["is_soft"] * (c == "SOFT") + m["beta"]["is_hard"] * (c == "HARD")
            + degradation.wear_curve(m, c, temp, max_age))


def tyre_ages(d, r):
    """Mean tyre age (laps) at the start of a stint, by compound, for the first stint and later stints,
    from dry races before r. Most cars start on new tyres; later stints are sometimes on lightly used
    sets (practice / qualifying scrubs), more often for softs."""
    laps = d.laps[(d.laps.race_order < r) & d.laps.compound.isin(SLICKS) & d.laps.tyre_age.notna()
                  & ~d.laps.race_session_key.isin(d.wet_races)]
    g = laps.groupby(["race_session_key", "driver_number", "stint_number"]).agg(c=("compound", "first"), a=("tyre_age", "min"))
    first = g.index.get_level_values("stint_number") == 1
    return {"first": g[first].groupby("c").a.mean().to_dict(), "later": g[~first].groupby("c").a.mean().to_dict()}


def sample_status(d, r, circ, n_laps, n_scen, rng):
    """Safety-car / VSC scenarios for race r: [n_scen, n_laps + 2] lap status (0 green, 1 SC, 2 VSC).
    Counts are Poisson with the circuit's shrunk rate; start lap (as a race fraction) and length are
    drawn from earlier periods. Returns (status, {"SC": rate, "VSC": rate})."""
    races, events = d.races, d.events
    prior_races = races[races.race_order < r]
    status = np.zeros((n_scen, n_laps + 2), dtype=np.int8)
    rates = {}
    for code, kind, col in [(2, "VSC", "n_vsc"), (1, "SC", "n_sc")]:        # SC drawn last, overrides VSC
        at_track = prior_races[prior_races.circuit_key == circ]
        rates[kind] = (at_track[col].sum() + 3 * prior_races[col].mean()) / (len(at_track) + 3)
        ev_ = events[(events.race_order < r) & (events.kind == kind) & events.lap_start.notna() & events.lap_end.notna()]
        frac = (ev_.lap_start / ev_.race_session_key.map(races.set_index("race_session_key").race_laps)).clip(0, 1).to_numpy()
        length = (ev_.lap_end - ev_.lap_start + 1).clip(1, 8).to_numpy().astype(int)
        counts = rng.poisson(rates[kind], n_scen)
        for i in np.nonzero(counts)[0]:
            for j in rng.integers(len(frac), size=counts[i]):
                s = max(2, int(round(frac[j] * n_laps)))
                status[i, s:s + length[j]] = code
    return status, rates


def recommend(d, st, m2_model, r, start_penalty=None, ages=None, stop_cost=None, count_penalty=None):
    """Recommended plan for race r, using data from earlier races only.
    stop_cost: fitted stop-timing term (models/stop_timing.fit): extra tyre-age cost per compound.
    count_penalty: fitted cost (s) per stop beyond the first (fit_count_penalty).
    start_penalty: seconds added to every plan by its starting compound (see fit_start_penalty).
    ages: tyre age at the start of each stint (see tyre_ages); None = the fixed assumption
    (first stint START_AGE laps old, later stints new)."""
    races, laps, events = d.races, d.laps, d.events
    rw = races[races.race_order == r].iloc[0]
    circ, n_laps, pole_t = rw.circuit_key, int(rw.race_laps), rw.pole
    temp = float(rw.mean_track_temp) if pd.notna(rw.mean_track_temp) else 35.0
    pl = pitloss.table(st, r, circ)
    prior_laps = laps[(laps.race_order < r) & laps.compound.isin(SLICKS)]
    stints = prior_laps.groupby(["race_session_key", "driver_number", "stint_number"]).agg(
        n=("lap_number", "size"), c=("compound", "first"))
    max_len = stints[stints.n >= 3].groupby("c").n.quantile(0.95).round().astype(int).to_dict()

    # candidate plans: (compound sequence, stop laps)
    cands = []
    for seq in product(SLICKS, repeat=2):
        if len(set(seq)) == 2:
            cands += [(seq, (p,)) for p in range(MIN_STINT, n_laps - MIN_STINT + 1)
                      if p <= max_len[seq[0]] and n_laps - p <= max_len[seq[1]]]
    for seq in product(SLICKS, repeat=3):
        if len(set(seq)) >= 2:
            cands += [(seq, (p1, p2)) for p1 in range(MIN_STINT, n_laps - 2 * MIN_STINT + 1, 2) if p1 <= max_len[seq[0]]
                      for p2 in range(p1 + MIN_STINT, n_laps - MIN_STINT + 1, 2)
                      if p2 - p1 <= max_len[seq[1]] and n_laps - p2 <= max_len[seq[2]]]

    # tyre cost of every plan (seconds); the same in every scenario
    if ages is None:
        ages = {"first": {c: START_AGE for c in SLICKS}, "later": {c: 0.0 for c in SLICKS}}
    max_age = n_laps + int(np.ceil(max(max(v.values()) for v in ages.values()))) + 2
    theta = (stop_cost or {}).get("theta")
    cum = {c: np.concatenate([[0.0], np.cumsum(model2_cost(m2_model, c, temp, max_age) * pole_t
                                               + stop_timing.extra_cost(theta, c, max_age))]) for c in SLICKS}
    grid = np.arange(max_age + 2)
    cost_from = lambda c, a: np.interp(a, grid, cum[c])            # tyre cost of the first a laps of a set
    tyre = np.zeros(len(cands))
    stops = np.full((len(cands), 2), -1)
    for i, (seq, ps) in enumerate(cands):
        bounds = (0,) + ps + (n_laps,)
        for j, c in enumerate(seq):
            a0 = ages["first" if j == 0 else "later"].get(c, 0.0)
            tyre[i] += cost_from(c, a0 + bounds[j + 1] - bounds[j]) - cost_from(c, a0)
        stops[i, :len(ps)] = ps

    # SC/VSC scenarios: lap status 0 green, 1 SC, 2 VSC
    status, rates = sample_status(d, r, circ, n_laps, N_SCEN, np.random.default_rng(SEED + r))
    loss_by_lap = np.choose(status[:, :n_laps + 1], [pl["GREEN"], pl["SC"], pl["VSC"]]).astype(float)
    pit = np.zeros((N_SCEN, len(cands)))
    for j in range(2):
        has = stops[:, j] >= 0
        pit[:, has] += loss_by_lap[:, stops[has, j]]

    start = np.array([seq[0] for seq, _ in cands])
    cost_by_start = {c: float((tyre + pit.mean(0))[start == c].min()) for c in SLICKS if (start == c).any()}
    pen = np.array([(start_penalty or {}).get(c, 0.0) for c in start])
    n_stops = (stops >= 0).sum(1)
    raw = (tyre[None, :] + pit + pen[None, :]).mean(0)
    raw_1v2 = float(raw[n_stops == 1].min() - raw[n_stops == 2].min())
    kappa = (count_penalty or {}).get("per_stop", 0.0)
    total = tyre[None, :] + pit + pen[None, :] + kappa * (n_stops - 1)[None, :]
    expected = total.mean(0)
    best = int(np.argmin(expected))
    window_ok = (n_stops == n_stops[best]) & (expected <= expected[best] + WINDOW_TOL)
    first_per_scen = np.sort(stops[total.argmin(1), 0])
    k = int(np.ceil(0.7 * N_SCEN))
    i0 = int(np.argmin(first_per_scen[k - 1:] - first_per_scen[:N_SCEN - k + 1]))
    label = lambda seq: "-".join(COMP_LETTER[c] for c in seq)
    return {"race_order": int(r), "circuit_key": int(circ), "race_laps": n_laps,
            "recommended": label(cands[best][0]), "stops": [int(p) for p in cands[best][1]],
            "n_stops": int(n_stops[best]),
            "best_1stop_vs_2stop_s": float(expected[n_stops == 1].min() - expected[n_stops == 2].min()),
            "pit_window": [int(stops[window_ok, 0].min()), int(stops[window_ok, 0].max())],
            "scenario_first_stop_range": [int(first_per_scen[i0]), int(first_per_scen[i0 + k - 1])],
            "share_scen_1stop": float((n_stops[total.argmin(1)] == 1).mean()),
            "raw_1stop_minus_2stop_s": raw_1v2,
            "pit_loss": pl, "sc_rate": float(rates["SC"]), "vsc_rate": float(rates["VSC"]),
            "cost_by_start": cost_by_start,
            "tyre_ages": {k: {c: round(float(v), 2) for c, v in a.items()} for k, a in ages.items()},
            "start_penalty": None if not start_penalty else {c: round(float(start_penalty[c]), 2) for c in SLICKS},
            "stop_cost": None if not theta else {c: round(float(v), 3) for c, v in theta.items()},
            "count_penalty": None if not count_penalty else round(float(kappa), 2)}


def fit_start_penalty(rows):
    """Start-compound costs (s, Medium = 0) from earlier races' start choices; None without data.
    rows: [{"race_order", "cost": {compound: best simulated cost of a plan starting on it},
            "share": {compound: share of the top 10 starting on it}}]"""
    if not rows:
        return None
    big = 1e6                                                  # compound with no feasible plan
    cost = np.array([[r["cost"].get(c, big) for c in SLICKS] for r in rows], float)
    share = np.array([[r["share"].get(c, 0.0) for c in SLICKS] for r in rows], float)
    cost -= cost.min(1, keepdims=True)
    i_med = SLICKS.index("MEDIUM")
    others = [i for i in range(len(SLICKS)) if i != i_med]

    def nll(x):
        pen = np.zeros(len(SLICKS))
        pen[others] = x[:-1]
        u = -(cost + pen) / np.exp(x[-1])
        u -= u.max(1, keepdims=True)
        lp = u - np.log(np.exp(u).sum(1, keepdims=True))
        return -(share * lp).sum() / len(rows) + START_L2 * (x[:-1] ** 2).sum() / 100

    x = minimize(nll, np.r_[np.zeros(len(others)), np.log(3.0)], method="Nelder-Mead",
                 options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-9}).x
    pen = {c: 0.0 for c in SLICKS}
    for i, v in zip(others, x[:-1]):
        pen[SLICKS[i]] = float(v)
    return pen | {"tau": float(np.exp(x[-1])), "races": len(rows)}


def fit_count_penalty(rows):
    """Cost (s) per stop beyond the first, from earlier races' top-10 stop counts; None without data.
    P(2+ stops) = sigmoid((raw cost of the best 1-stop - best 2-stop - per_stop) / tau)."""
    rows = [r for r in rows if r.get("share2") is not None]
    if not rows:
        return None
    diff = np.array([r["diff"] for r in rows], float)
    s2 = np.array([r["share2"] for r in rows], float)

    def nll(x):
        z = (diff - x[0]) / np.exp(x[1])
        lp2, lp1 = -np.logaddexp(0, -z), -np.logaddexp(0, z)
        return -(s2 * lp2 + (1 - s2) * lp1).mean() + START_L2 * x[0] ** 2 / 100

    x = minimize(nll, np.r_[0.0, np.log(5.0)], method="L-BFGS-B",
                 bounds=[(-30.0, 60.0), tuple(np.log(COUNT_TAU))]).x
    return {"per_stop": float(x[0]), "tau": float(np.exp(x[1])), "races": len(rows)}


def start_row(rec, top10):
    """Training row for fit_start_penalty and fit_count_penalty from a recommendation (fitted without
    those terms' influence on the costs used) and that race's top-10 strategies."""
    a = top10[top10.race_order == rec["race_order"]]
    if a.empty:
        return None
    share = a.strategy.str[0].map(LETTER_COMP).value_counts(normalize=True)
    stopped = a[a.n_stops >= 1]
    return {"race_order": rec["race_order"], "cost": rec["cost_by_start"], "share": share.to_dict(),
            "diff": rec["raw_1stop_minus_2stop_s"],
            "share2": float((stopped.n_stops >= 2).mean()) if len(stopped) else None}


def start_rows(d, st, before, m2_models=None, first=START_FIRST, learned_ages=True, stop_cal=True, stop_cost=None):
    """Training rows for every simulated race in [first, before), from penalty-free recommendations
    (with that race's stop-timing term if stop_cal, or the given stop_cost for every race)."""
    top10 = _top10_strategies(d)
    m2_models = m2_models or {}
    rows = []
    for r in sim_races(d, first).race_order:
        if r >= before:
            break
        m2 = m2_models.get(r) or degradation.fit(d.cl[d.cl.race_order < r])
        sc = stop_cost if stop_cost is not None else (stop_timing.fit_for(d, r, m2) if stop_cal else None)
        row = start_row(recommend(d, st, m2, r, ages=tyre_ages(d, r) if learned_ages else None, stop_cost=sc), top10)
        if row:
            rows.append(row)
    return rows


def sim_races(d, first=TEST_START):
    """Races the simulator runs on (from `first`): dry, no red flag, complete lap data."""
    r = d.races
    incomplete = d.laps.loc[d.laps.race_laps_incomplete, "race_session_key"]
    return r[(r.race_order >= first) & ~r.race_session_key.isin(d.wet_races | d.red_races)
             & ~r.race_session_key.isin(incomplete)]


def _top10_strategies(d):
    laps, pits, dr = d.laps, d.pits, d.dr
    stint_seq = (laps[laps.compound.notna()].sort_values("lap_number")
                 .groupby(["race_session_key", "driver_number", "stint_number"]).compound.first()
                 .groupby(level=[0, 1]).apply(lambda s: "-".join(COMP_LETTER.get(x, "?") for x in s)).rename("strategy"))
    real_stops = pits[pits.tyre_stop].groupby(["race_session_key", "driver_number"]).lap_number.agg(
        first_stop="min", n_stops="size")
    top10 = (dr[dr.target_eligible & (dr.finish_position <= 10)][["race_session_key", "race_order", "circuit_key", "driver_number"]]
             .join(stint_seq, on=["race_session_key", "driver_number"])
             .join(real_stops, on=["race_session_key", "driver_number"]))
    top10["n_stops"] = top10.n_stops.fillna(0).astype(int)
    top10["first_frac"] = top10.first_stop / top10.race_order.map(d.race_laps_of)
    return top10[~top10.race_session_key.isin(d.wet_races | d.red_races) & ~top10.strategy.str.contains(r"\?", na=True)]


def backtest(d, st, m2_models, learned_ages=True, stop_cal=True):
    """Recommend for every simulated test race and compare with the top-10 finishers and history.
    stop_cal: add the stop-timing term fitted on earlier races (models/stop_timing)."""
    top10 = _top10_strategies(d)
    circ_name = d.circ_name
    rows, recs = [], {}
    choices = start_rows(d, st, before=TEST_START, learned_ages=learned_ages, stop_cal=stop_cal)   # start-compound training rows
    for r in sim_races(d).race_order:
        sc = stop_timing.fit_for(d, r, m2_models[r]) if stop_cal else None
        rec = recs[r] = recommend(d, st, m2_models[r], r, fit_start_penalty(choices),
                                  ages=tyre_ages(d, r) if learned_ages else None, stop_cost=sc,
                                  count_penalty=fit_count_penalty(choices) if stop_cal else None)
        row = start_row(rec, top10)
        if row:
            choices.append(row)                                 # usable from the next race on
        actual = top10[top10.race_order == r]
        if actual.empty:
            continue
        hist = top10[(top10.race_order < r) & (top10.circuit_key == rec["circuit_key"])]
        if hist.empty:
            hist = top10[top10.race_order < r]
        actual_mode, hist_mode = actual.strategy.mode().iloc[0], hist.strategy.mode().iloc[0]
        actual_first, actual_stops = actual.first_stop.median(), int(actual.n_stops.mode().iloc[0])
        rows.append({
            "race_order": r, "circuit": circ_name[rec["circuit_key"]], "actual (top-10 mode)": actual_mode,
            "model": f"{rec['recommended']} {rec['stops']}", "historical": hist_mode,
            "top-10 first stops in window": actual.first_stop.between(*rec["pit_window"]).mean(),
            "stops ok (model)": rec["n_stops"] == actual_stops, "stops ok (hist)": hist_mode.count("-") == actual_stops,
            "compounds ok (model)": set(rec["recommended"].split("-")) == set(actual_mode.split("-")),
            "compounds ok (hist)": set(hist_mode.split("-")) == set(actual_mode.split("-")),
            "order ok (model)": rec["recommended"] == actual_mode, "order ok (hist)": hist_mode == actual_mode,
            "first-stop error (model)": abs(rec["stops"][0] - actual_first),
            "first-stop error (hist)": abs(hist.first_frac.median() * rec["race_laps"] - actual_first)})
    bt = pd.DataFrame(rows)
    summary = pd.DataFrame({who: [bt[f"stops ok ({k})"].mean(), bt[f"compounds ok ({k})"].mean(),
                                  bt[f"order ok ({k})"].mean(), bt[f"first-stop error ({k})"].mean()]
                            for who, k in [("simulator", "model"), ("historical baseline", "hist")]},
                           index=["stop count matches top-10 mode", "compounds used match", "compound order matches",
                                  "first-stop lap error (laps)"])
    return bt, summary, recs, choices


def replay(d, st, lap_preds):
    """Rebuild each lead-lap finisher's race with their real strategy; compare time and order."""
    from .common import race_spearman
    from .models.laptime import ENGINES
    laps, pits, dr = d.laps, d.pits, d.dr
    rows = []
    for rk, r, circ, n_laps in sim_races(d)[["race_session_key", "race_order", "circuit_key", "race_laps"]].itertuples(index=False):
        pl = pitloss.table(st, r, circ)
        L = laps[laps.race_session_key == rk].merge(lap_preds, on=["race_session_key", "driver_number", "lap_number"], how="left")
        finishers = dr[(dr.race_session_key == rk) & dr.target_eligible & (dr.laps_completed == n_laps)]
        for drv in finishers.itertuples():
            x = L[L.driver_number == drv.driver_number].sort_values("lap_number")
            if len(x) != n_laps or x.lap_duration.isna().any():
                continue
            exogenous = (x.lap_number == 1) | (x.status != "GREEN") | x.is_restart_lap
            stops = pits[(pits.race_session_key == rk) & (pits.driver_number == drv.driver_number) & pits.tyre_stop]
            loss = sum(pl["GREEN"] if gf else pl.get(s, pl["GREEN"]) for gf, s in zip(stops.green_flag_stop, stops.lap_status))
            row = {"race_order": r, "actual": x.lap_duration.sum(), "finish_position": drv.finish_position,
                   "grid_position": drv.grid_position}
            for c in ENGINES.values():
                row[c] = np.where(exogenous, x.lap_duration, x[c].fillna(x.lap_duration)).sum() + loss
            rows.append(row)
    rep = pd.DataFrame(rows)
    out = []
    for name, c in list(ENGINES.items()) + [("Grid order (no simulation)", "grid_position")]:
        row = {"engine": name, "Spearman vs finish": race_spearman(rep, c)}
        if c != "grid_position":
            err = rep[c] - rep.actual
            row.update({"total-time MAE (s)": err.abs().mean(), "MAE % of race": (err.abs() / rep.actual).mean() * 100,
                        "within-race MAE (s)": (err - err.groupby(rep.race_order).transform("mean")).abs().mean()})
        out.append(row)
    return pd.DataFrame(out).set_index("engine")
