"""Multi-car race simulator (step 13): every car, lap by lap, with traffic and overtaking.

Each green lap, every car's free-air lap time is
    pole x track prior x (1 + race pace / 100)            (Model 0b, as in Model 1)
  + tyre cost of its compound at its tyre age              (Model 2, as in the strategy simulator)
  + pit loss on a stop lap                                 (Model 4)
  + noise (NOISE_SD).
Cars are then processed from the front: a car that would catch the car ahead (start-of-lap gap
under PASS_WINDOW) gets past with the overtaking model's probability; otherwise it is held HOLD_GAP
behind. Safety-car laps: no passing; gaps are kept for the first SC_HOLD laps (the field takes time to
close up, which is what makes a stop under a safety car cheap), then halve towards SC_GAP each lap
(measured on 19 safety-car periods). VSC laps slow everyone equally.
Lap 1 starts from the grid with the median lap-1 gaps of earlier races.

Many scenarios run at once (arrays of shape [scenarios, cars]). Not modelled: blue flags / lapped
traffic, lap-1 incidents, team orders, opportunistic pit stops under a safety car.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import COMP_CODE, SLICKS, TEST_START
from .models import overtaking, pitloss

NOISE_SD = 0.3          # s, random lap-to-lap variation (robust sd 0.15, clipped sd 0.49 in the data)
PASS_WINDOW = 3.0       # s, start-of-lap gap within which cars interact (as in the overtaking model)
HOLD_GAP = 0.2          # s, a car that fails to pass crosses the line this far behind
SC_GAP = 1.0            # s, gap the field closes up to behind a safety car
SC_HOLD, SC_SHRINK = 2, 0.5   # SC laps before the field closes up; gap shrink factor per later SC lap
SC_FACTOR, VSC_FACTOR = 1.45, 1.24     # lap time under SC / VSC relative to green (data medians)
MAX_STOPS = 5
CODE_COMP = {v: k for k, v in COMP_CODE.items()}


def lap1_gaps(d, r, n=30):
    """Median gap to the leader at the end of lap 1, by position, from dry races before r."""
    L = d.laps[(d.laps.race_order < r) & (d.laps.lap_number == 2) & ~d.laps.race_session_key.isin(d.wet_races | d.red_races)]
    t = pd.to_datetime(L.date_start, utc=True, format="ISO8601")
    L = L.assign(t=t).dropna(subset=["t"]).sort_values(["race_session_key", "t"])
    L["pos"] = L.groupby("race_session_key").cumcount() + 1
    L["gap"] = (L.t - L.groupby("race_session_key").t.transform("min")).dt.total_seconds()
    med = L[L.gap < 60].groupby("pos").gap.median()
    out = np.interp(np.arange(1, n + 1), med.index, med.values)
    tail = np.diff(med.values[-5:]).mean() if len(med) > 5 else 0.6
    for i in range(len(med), n):                        # extend beyond the observed field size
        out[i] = out[i - 1] + tail
    return out


@dataclass
class Setup:
    """Everything about one race that does not depend on the strategies."""
    drivers: np.ndarray       # driver numbers, in grid order
    base: np.ndarray          # free-air base lap (s) per car
    pace: np.ndarray          # race pace (% of lap) per car
    n_laps: int
    pole: float
    cost: np.ndarray          # [compound code, age] tyre cost per lap (s)
    later_age: dict           # compound code -> tyre age at the start of a later stint
    pit_loss: dict            # GREEN / SC / VSC -> s
    lap1: np.ndarray          # gap to the leader after lap 1 by position
    track_overtake: float
    era26: int


def setup(d, r, m2_model, st, ages, cars=None):
    """cars: driver rows of race r (default: d.dr), needing driver_number, grid_position, pace_pred."""
    from .simulator import model2_cost
    rw = d.races[d.races.race_order == r].iloc[0]
    cars = (d.dr[d.dr.race_order == r] if cars is None else cars).copy()
    cars["g"] = cars.grid_position.fillna(99)
    cars = cars.sort_values(["g", "driver_number"])
    n_laps = int(rw.race_laps)
    temp = float(rw.mean_track_temp) if pd.notna(rw.mean_track_temp) else 35.0
    max_age = n_laps + 10
    cost = np.vstack([model2_cost(m2_model, c, temp, max_age) * rw.pole for c in SLICKS])
    pace = cars.pace_pred.fillna(cars.pace_pred.max()).to_numpy(float)
    return Setup(drivers=cars.driver_number.to_numpy(int), base=rw.pole * rw.track_prior * (1 + pace / 100),
                 pace=pace, n_laps=n_laps, pole=float(rw.pole), cost=cost,
                 later_age={COMP_CODE[c]: float(ages["later"].get(c, 0.0)) for c in SLICKS},
                 pit_loss=pitloss.table(st, r, rw.circuit_key), lap1=lap1_gaps(d, r),
                 track_overtake=float(cars.track_overtake.iloc[0]), era26=int(rw.year == 2026))


def _tyre_cost(cost, comp, age):
    """Tyre cost (s) for arrays of compound codes and (fractional) ages."""
    a0 = np.clip(np.floor(age).astype(int), 0, cost.shape[1] - 2)
    f = np.clip(age - a0, 0, 1)
    return cost[comp, a0] * (1 - f) + cost[comp, a0 + 1] * f


@dataclass
class Start:
    """Race state at the end of lap `lap`, to simulate the rest of the race from (Phase 5)."""
    lap: int
    T: np.ndarray             # [B, N] cumulative time at the line at the end of `lap` (leader ~ any origin)
    alive: np.ndarray         # [B, N]
    sc_run: np.ndarray        # [B] safety-car laps so far in the current period (0 if not under SC)


def _draws(rng, shape, crn, kind):
    """Random draws; with crn > 1 the B scenarios are crn identical blocks (common random numbers,
    so that candidate plans in different blocks face the same luck)."""
    B = shape[0]
    sub = (B // crn,) + shape[1:]
    x = rng.normal(0, NOISE_SD, sub) if kind == "normal" else rng.random(sub)
    return np.tile(x, (crn,) + (1,) * (len(shape) - 1)) if crn > 1 else x


def simulate(s, comps, stops, start_age, status, ovt_model, rng, retire_lap=None, start=None, crn=1, policy=None):
    """Run B scenarios.

    comps:      [B, N, MAX_STOPS + 1] compound codes per stint (-1 unused)
    stops:      [B, N, MAX_STOPS] laps at the end of which the car pits (-1 none)
    start_age:  [B, N] tyre age at the start
    status:     [B, n_laps + 1] lap status (0 green, 1 SC, 2 VSC), index = lap number
    retire_lap: [B, N] lap on which a car retires (large = never)
    start:      None = from the grid; a Start = from the end of lap start.lap. comps[:, :, 0] is then the
                compound on the car, start_age its tyre age and stops only the stops still to come.
    crn:        B is crn blocks that share their random draws (see _draws).
    policy:     None, or an object deciding lap by lap for one car (step 20): attribute `car` (index) and
                act(lap, view) -> (pit [B] bool, compound code [B]) to box at the end of `lap`; view holds the
                state at the start of the lap (T, alive, comp, age, stops made, compounds used, status,
                sc_run). That car's stops / comps beyond the first stint are ignored. Random draws do not
                depend on the decisions, so the same rng gives the same luck to every policy.
    Returns (final cumulative time [B, N], finishing position [B, N]; retired cars ranked last)."""
    B, N = stops.shape[:2]
    n = s.n_laps
    alive = np.ones((B, N), bool) if start is None else start.alive.copy()
    retire_lap = np.full((B, N), 10 ** 6) if retire_lap is None else retire_lap
    stint = np.zeros((B, N), int)
    comp = comps[:, :, 0].copy()
    age = start_age.astype(float).copy()
    T = np.zeros((B, N)) if start is None else start.T.astype(float).copy()
    first = 1 if start is None else start.lap + 1
    sc_run = np.zeros(B, int) if start is None else start.sc_run.copy()
    restart = np.zeros(B, bool) if start is None else (status[:, first - 1] == 1)
    later_age = np.array([s.later_age[c] for c in range(len(SLICKS))])
    rows = np.arange(B)[:, None]
    if policy is not None:
        me = policy.car
        made = np.zeros(B, int)
        used = np.zeros((B, len(SLICKS)), bool)
        used[np.arange(B), comp[:, me]] = True

    for lap in range(first, n + 1):
        st_l = status[:, lap]
        pitting = (stops == lap).any(2) & alive
        if policy is not None:
            view = {"T": T, "alive": alive, "comp": comp, "age": age, "made": made, "used": used,
                    "status": status, "sc_run": sc_run}
            pit_me, new_comp = policy.act(lap, view)
            pitting[:, me] = pit_me & alive[:, me]
        free = s.base[None, :] + _tyre_cost(s.cost, comp, age) + _draws(rng, (B, N), crn, "normal")
        loss = np.choose(st_l, [s.pit_loss["GREEN"], s.pit_loss["SC"], s.pit_loss["VSC"]])[:, None]
        if lap == 1:
            T = s.lap1[np.arange(N)][None, :].repeat(B, 0) + s.base.min()   # grid order, lap-1 gaps
            T = T + np.where(pitting, loss, 0.0)
        else:
            newT = T + free + np.where(pitting, loss, 0.0)
            green = st_l == 0
            # safety car: same slow lap for everyone (gaps kept), closing up after SC_HOLD laps; no passing
            sc = st_l == 1
            sc_run = np.where(sc, sc_run + 1, 0)
            if sc.any():
                order = np.argsort(np.where(alive, T, np.inf), 1)
                Ts = np.take_along_axis(T, order, 1)
                gaps = np.diff(Ts, axis=1)
                close = (sc_run > SC_HOLD)[:, None]
                gaps = np.where(close & np.isfinite(gaps) & (gaps > SC_GAP), SC_GAP + (gaps - SC_GAP) * SC_SHRINK, gaps)
                lead = Ts[:, :1] + s.base.min() * SC_FACTOR
                bunched_s = np.concatenate([lead, lead + np.cumsum(np.nan_to_num(gaps, posinf=0.0), 1)], 1)
                bunched = np.empty_like(T)
                np.put_along_axis(bunched, order, bunched_s, 1)
                newT[sc] = bunched[sc] + np.where(pitting[sc], loss[sc], 0.0)
            vsc = st_l == 2
            if vsc.any():
                newT[vsc] = T[vsc] + s.base.min() * VSC_FACTOR + np.where(pitting[vsc], loss[vsc], 0.0)
            if green.any():
                u = rng.random((int(green.sum()), N - 1)) if crn == 1 else _draws(rng, (B, N - 1), crn, "uniform")[green]
                newT[green] = _interact(s, T[green], newT[green], free[green], comp[green], age[green],
                                        pitting[green], alive[green], lap, restart[green], ovt_model, u)
            restart = st_l == 1                       # first green lap after an SC is a restart
            T = newT
        # retirements, tyre ageing and stops (after the lap)
        out = alive & (retire_lap <= lap)
        alive &= ~out
        age += 1
        if pitting.any():
            stint = stint + pitting
            nxt = comps[rows, np.arange(N)[None, :], np.minimum(stint, comps.shape[2] - 1)]
            comp = np.where(pitting & (nxt >= 0), nxt, comp)
            if policy is not None:
                p_ = pitting[:, me]
                comp[:, me] = np.where(p_, new_comp, comp[:, me])
                made += p_
                used[np.nonzero(p_)[0], comp[p_, me]] = True
            age = np.where(pitting, later_age[comp], age)
    T = np.where(alive, T, np.inf)
    pos = np.empty((B, N), int)
    pos[rows, np.argsort(T, 1, kind="stable")] = np.arange(1, N + 1)[None, :]
    return T, pos


def _interact(s, T, newT, free, comp, age, pitting, alive, lap, restart, ovt_model, u):
    """Overtaking and holding up on a green lap, cars processed from the front."""
    B, N = T.shape
    order = np.argsort(np.where(alive, T, np.inf), 1)
    take = lambda a: np.take_along_axis(a, order, 1)
    Ts, Ns, Fs, Cs, As, Ps, Al = map(take, (T, newT, free, comp, age, pitting, alive))
    pace = s.pace[order]
    gap = np.diff(Ts, axis=1)                                     # [B, N-1], to the car ahead
    elig = (gap < PASS_WINDOW) & Al[:, 1:] & Al[:, :-1] & ~(Ps[:, 1:] ^ Ps[:, :-1])   # both pitting: they queue
    prob = np.zeros((B, N - 1))
    bi, ki = np.nonzero(elig)
    if len(bi):
        X = pd.DataFrame({
            "log_gap": np.log(np.clip(gap[bi, ki], 0.05, 3.0)), "within_1s": (gap[bi, ki] < 1.0).astype(int),
            "tyre_adv": As[bi, ki] - As[bi, ki + 1], "comp_adv": Cs[bi, ki] - Cs[bi, ki + 1],
            "last_lap_adv": np.clip(Fs[bi, ki] - Fs[bi, ki + 1], -3, 3), "pace_adv": pace[bi, ki] - pace[bi, ki + 1],
            "prog": lap / s.n_laps, "restart": restart[bi].astype(int), "pos": ki + 2,
            "track_overtake": s.track_overtake, "era26": s.era26})[overtaking.FEATURES]
        prob[bi, ki] = ovt_model.predict_proba(X)[:, 1]
    for k in range(1, N):
        ahead, att = Ns[:, k - 1], Ns[:, k]
        attempt = elig[:, k - 1] & (att < ahead + HOLD_GAP)
        success = attempt & (att < ahead) & (u[:, k - 1] < prob[:, k - 1])
        held = attempt & ~success
        Ns[held, k] = ahead[held] + HOLD_GAP
    out = np.empty_like(newT)
    np.put_along_axis(out, order, Ns, 1)
    return out


# ------------------------------------------------------------------ inputs from real races

def actual_strategies(d, r, drivers):
    """Real stop laps (pit-stop table: tyre stops only, see dataset._tyre_stops), compound of each stint (the compound
    on the lap after each stop) and starting tyre age for each driver (grid order). Stint numbers
    alone are not used: OpenF1 sometimes starts a new stint without a pit stop."""
    L = d.laps[(d.laps.race_order == r) & d.laps.driver_number.isin(drivers)]
    P = d.pits[(d.pits.race_order == r) & d.pits.tyre_stop]
    N = len(drivers)
    comps = np.full((N, MAX_STOPS + 1), -1)
    stops = np.full((N, MAX_STOPS), -1)
    start_age = np.zeros(N)
    for i, drv in enumerate(drivers):
        x = L[L.driver_number == drv].set_index("lap_number").sort_index()
        slick = x[x.compound.isin(SLICKS)]
        if slick.empty:
            comps[i, 0] = COMP_CODE["MEDIUM"]
            continue
        laps_ = sorted(int(v) for v in P.loc[P.driver_number == drv, "lap_number"].dropna().unique())
        laps_ = [v for v in laps_ if v >= 1][:MAX_STOPS]
        first = slick.iloc[0]
        comps[i, 0] = COMP_CODE[first.compound]
        start_age[i] = 0.0 if pd.isna(first.tyre_age) else max(float(first.tyre_age) - (first.name - 1), 0.0)
        for j, lap in enumerate(laps_):
            after = slick[slick.index > lap]
            stops[i, j] = lap
            comps[i, j + 1] = COMP_CODE[after.compound.iloc[0]] if len(after) else comps[i, j]
    return comps, stops, start_age


def actual_status(d, r, n_laps):
    """Lap status of the real race (majority of cars): 0 green, 1 SC, 2 VSC."""
    L = d.laps[d.laps.race_order == r]
    st = L.groupby("lap_number").status.agg(lambda v: v.mode().iloc[0] if len(v) else "GREEN")
    out = np.zeros(n_laps + 1, np.int8)
    for lap, v in st.items():
        if 1 <= lap <= n_laps:
            out[int(lap)] = {"SC": 1, "VSC": 2}.get(v, 0)
    return out


def replay(d, st, m2_models, pairs, n_scen=60, seed=42):
    """Multi-car replay of every simulated test race with the real strategies, safety cars and
    retirements, from the grid with pre-race pace. Returns per-driver mean simulated position."""
    from .simulator import sim_races, tyre_ages
    out = []
    for r in sim_races(d).race_order:
        if r not in m2_models:
            continue
        tr = pairs[pairs.race_order < r]
        ovt = overtaking.make_model().fit(tr[overtaking.FEATURES], tr.passed)
        s = setup(d, r, m2_models[r], st, tyre_ages(d, r))
        comps, stops, start_age = actual_strategies(d, r, s.drivers)
        cars = d.dr[d.dr.race_order == r].set_index("driver_number").loc[s.drivers]
        retire = np.where(cars.target_eligible.to_numpy(bool), 10 ** 6, cars.laps_completed.fillna(0).to_numpy() + 1)
        B = n_scen
        rng = np.random.default_rng(seed + r)
        status = np.tile(actual_status(d, r, s.n_laps), (B, 1))
        _, pos = simulate(s, np.tile(comps, (B, 1, 1)), np.tile(stops, (B, 1, 1)), np.tile(start_age, (B, 1)),
                          status, ovt, rng, np.tile(retire, (B, 1)))
        out.append(pd.DataFrame({"race_order": r, "driver_number": s.drivers, "sim_pos": pos.mean(0),
                                 "grid_position": cars.grid_position.to_numpy(),
                                 "finish_position": cars.finish_position.to_numpy(),
                                 "target_eligible": cars.target_eligible.to_numpy(bool)}))
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------ pre-race use

def plan_arrays(rec, N):
    """Every car on the recommended plan: (comps [N, MAX_STOPS + 1], stops [N, MAX_STOPS])."""
    seq = [COMP_CODE[{"S": "SOFT", "M": "MEDIUM", "H": "HARD"}[x]] for x in rec["recommended"].split("-")]
    comps = np.full((N, MAX_STOPS + 1), -1)
    stops = np.full((N, MAX_STOPS), -1)
    comps[:, :len(seq)] = seq
    stops[:, :len(rec["stops"])] = rec["stops"]
    return comps, stops


def best_first_stop(d, s, rec, ages, ovt_model, r, n_cars=10, offsets=range(-12, 7, 2), n_scen=40, seed=42):
    """For each of the first n_cars on the grid: the first-stop lap (recommended lap + offset, the rest
    of the plan shifted with it) that gives the best expected finishing position while every other
    car runs the recommended plan. Same sampled safety-car scenarios for every option.
    Returns {driver_number: (best lap, expected position at the recommended lap, at the best lap)}."""
    from .simulator import MIN_STINT, sample_status
    N = len(s.drivers)
    comps, stops = plan_arrays(rec, N)
    first_c = {"S": "SOFT", "M": "MEDIUM", "H": "HARD"}[rec["recommended"][0]]
    start_age = np.full(N, ages["first"].get(first_c, 0.0))
    status, _ = sample_status(d, r, rec["circuit_key"], s.n_laps, n_scen, np.random.default_rng(seed + r))
    n_stops = rec["n_stops"]
    options = []
    for i in range(min(n_cars, N)):
        for off in offsets:
            new = np.array(rec["stops"]) + off
            if new[0] < MIN_STINT or new[-1] > s.n_laps - MIN_STINT:
                continue
            options.append((i, off, new))
    K = len(options)
    C = np.tile(comps, (K * n_scen, 1, 1))
    P = np.tile(stops, (K * n_scen, 1, 1))
    for k, (i, off, new) in enumerate(options):
        P[k * n_scen:(k + 1) * n_scen, i, :n_stops] = new
    rng = np.random.default_rng(seed + 1000 + r)
    _, pos = simulate(s, C, P, np.tile(start_age, (K * n_scen, 1)), np.tile(status, (K, 1)), ovt_model, rng)
    out = {}
    exp_pos = {(i, off): pos[k * n_scen:(k + 1) * n_scen, i].mean() for k, (i, off, _) in enumerate(options)}
    for i in range(min(n_cars, N)):
        mine = {off: v for (j, off), v in exp_pos.items() if j == i}
        if not mine:
            continue
        best = min(mine, key=lambda o: (mine[o], abs(o)))
        out[int(s.drivers[i])] = (int(rec["stops"][0] + best), float(mine.get(0, np.nan)), float(mine[best]))
    return out


def forecast(d, s, rec, ages, ovt_model, r, n_scen=100, seed=42):
    """Pre-race forecast: every car on the recommended plan from its grid slot, sampled safety cars.
    Returns mean simulated position per car (grid order)."""
    from .simulator import sample_status
    N = len(s.drivers)
    comps, stops = plan_arrays(rec, N)
    first_c = {"S": "SOFT", "M": "MEDIUM", "H": "HARD"}[rec["recommended"][0]]
    status, _ = sample_status(d, r, rec["circuit_key"], s.n_laps, n_scen, np.random.default_rng(seed + r))
    _, pos = simulate(s, np.tile(comps, (n_scen, 1, 1)), np.tile(stops, (n_scen, 1, 1)),
                      np.full((n_scen, N), ages["first"].get(first_c, 0.0)), status, ovt_model,
                      np.random.default_rng(seed + 2000 + r))
    return pos.mean(0)


MC_ENGINE = "Multi-car simulator"
MC_GRID = "Grid order (all classified finishers)"


def replay_rows(mc):
    """Rows for the replay table: multi-car replay vs grid on every classified finisher."""
    from .common import paired_bootstrap
    from scipy.stats import spearmanr
    f = mc[mc.target_eligible]
    per = f.groupby("race_order")[["sim_pos", "grid_position", "finish_position"]].apply(
        lambda g: pd.Series({"sim": spearmanr(g.sim_pos, g.finish_position).statistic,
                             "grid": spearmanr(g.grid_position, g.finish_position).statistic}))
    _, lo, hi = paired_bootstrap(per.sim - per.grid)
    return pd.DataFrame([
        {"engine": MC_ENGINE, "Spearman vs finish": per.sim.mean(), "position MAE": (f.sim_pos - f.finish_position).abs().mean(),
         "dSpearman vs grid 95% CI": f"[{lo:+.3f}, {hi:+.3f}]", "races better than grid": f"{int((per.sim > per.grid).sum())}/{len(per)}"},
        {"engine": MC_GRID, "Spearman vs finish": per.grid.mean(), "position MAE": (f.grid_position - f.finish_position).abs().mean()},
    ]).set_index("engine")
