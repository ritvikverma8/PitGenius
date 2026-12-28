"""Live strategy engine (step 17): pit-stop calls during a replayed race, by search.

When the chosen car completes lap L, the engine answers "box at the end of this lap (and for which
tyre), or stay out?":
  1. Every car's present is read from the race state (racesim.Start): time at the line, tyre and age,
     stops made, compounds used; cars not yet at lap L are projected forward with their expected
     lap times, a car seen just after its in-lap still has OUT_SHARE of its pit loss to come.
  2. Pace: pre-race pace (Model 0b) updated with the car's recent laps (lap time minus Model 2 tyre
     cost minus the field median of that lap; laps in traffic, in/out-laps and slow laps skipped),
     shrunk towards the pre-race value with PACE_K laps of prior weight.
  3. Rest-of-race safety cars: the pre-race scenarios (simulator.sample_status) after lap L; a
     period running now continues for a length drawn from earlier periods that lasted at least as long.
  4. Plans: every way to finish from here with 0, 1 or 2 more stops that meets the two-compound rule
     and keeps each set within the longest usual tyre age (95th percentile, earlier races), costed
     for one car alone (tyre cost + expected pit loss on that lap). Every other car is given its
     best such plan. The chosen car's candidates: the best plan for each first-stop lap in the next
     HORIZON laps, the best "box now" plan per compound, the best no-more-stops plan and the best
     plan overall.
  5. Each candidate is run in the multi-car simulator from lap L against the same N_SCEN scenarios
     and the same random draws (common random numbers); the call is the candidate with the best
     expected finishing position (ties: the shorter expected race time).
Not modelled: rivals reacting to the chosen car's call, red-flag tyre changes, wet tyres (no call).
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import dataset, racesim, simulator
from ..config import COMP_CODE, COMP_LETTER, SEED, SLICKS
from ..models import degradation, overtaking, pace, pitloss, stop_timing

OUT_SHARE = 0.81        # share of the pit loss on the out-lap (green tyre stops: in-lap +4.3 s, out-lap +18.6 s)
N_SCEN = 40
HORIZON = 15            # first-stop laps tried by the chosen car: the next HORIZON laps
PACE_WINDOW, PACE_K = 20, 5.0     # live pace: last 20 usable laps, 5 laps of prior weight; tuned on 36 dry test races
TRAFFIC_GAP = 1.0       # s, laps started this close behind another car are not used for pace
MIN_GAP = simulator.MIN_STINT    # laps between two stops still to come
SLOW_LAP = 2.0          # s, a lap of the chosen car this much slower than expected counts as slowed for everyone
TIE = 0.02              # expected positions closer than this are a tie
COVER_GAP = 3.0         # s, a rival this close ahead covers the chosen car's stop ...
COVER_WINDOW = 8        # ... if its own next stop was due within this many laps after it
PIT_ENTRY_MARGIN = 5.0  # s before the line: a car this close to the end of its lap can no longer box on it
WINDOW_POS = 0.1        # box window: first-stop laps within this many expected positions ...
WINDOW_TIME = 1.0       # ... and this many seconds of the best plan
PREF_SCALE = 1.0        # share of the learned tyre-age / per-stop cost added to the chosen car's race time
SC_WINDOW = 12          # laps: a stop due this soon after a SC / VSC lap is made under it instead
STATUS_CODE = {"GREEN": 0, "SC": 1, "VSC": 2}


@dataclass
class Context:
    """Everything about race r the engine needs, from races before r only (pre-race models)."""
    r: int
    s: racesim.Setup
    ovt: object
    cap: dict                 # compound -> longest usual tyre age (laps)
    cum: dict                 # compound -> cumulative tyre cost (s) by age, 0..max
    status_pool: np.ndarray   # [N_SCEN, n_laps + 2] pre-race safety-car scenarios
    lengths: dict             # "SC" / "VSC" -> lengths (laps) of earlier periods
    later_age: dict           # compound -> tyre age at the start of a later stint
    drivers: dict = field(default_factory=dict)    # driver number -> index in s.drivers
    per_stop: float = 0.0     # learned cost (s) per stop beyond the first (simulator.fit_count_penalty)
    stop_cost: dict = None    # learned tyre-age cost (models/stop_timing), inside cum (not s.cost)
    pref: dict = None         # compound -> cumulative learned tyre-age cost (s) by age, 0..max


def context(d, r):
    if "track_prior" not in d.dr.columns:
        dataset.add_features(d)
    if "pace_pred" not in d.dr.columns:
        pace.add_predictions(d)
    rw = d.races[d.races.race_order == r].iloc[0]
    st = pitloss.build_stops(d)
    m2 = degradation.fit(d.cl[d.cl.race_order < r])
    ages = simulator.tyre_ages(d, r)
    s = racesim.setup(d, r, m2, st, ages)
    # strategy calibration learned from teams' choices in earlier races (models/stop_timing, simulator.fit_count_penalty).
    # It is a preference cost, not lap time: it enters every car's single-car plan costs (cum) and the chosen
    # car's simulated result, but simulated lap times stay Model 2 (slowing rivals on old tyres in the
    # simulation would count the undercut twice: the learned cost already includes it).
    sc = stop_timing.fit_for(d, r, m2)
    max_age = s.cost.shape[1] - 1
    extra = np.vstack([stop_timing.extra_cost((sc or {}).get("theta"), c, max_age) for c in SLICKS])
    cp = simulator.fit_count_penalty(simulator.start_rows(d, st, before=r, m2_models={q: m2 for q in range(r)}, stop_cost=sc))
    pairs = overtaking.build_pairs(d, pitloss.lap_durations(d), d.dr.set_index(["race_session_key", "driver_number"]))
    tr = pairs[pairs.race_order < r]
    ovt = overtaking.make_model().fit(tr[overtaking.FEATURES], tr.passed)

    prior = d.laps[(d.laps.race_order < r) & d.laps.compound.isin(SLICKS) & d.laps.tyre_age.notna()]
    end_age = prior.groupby(["race_session_key", "driver_number", "stint_number"]).agg(c=("compound", "first"), a=("tyre_age", "max"))
    cap = end_age.groupby("c").a.quantile(0.95).to_dict()
    cum = {c: np.concatenate([[0.0], np.cumsum(s.cost[COMP_CODE[c]] + extra[COMP_CODE[c]])]) for c in SLICKS}
    pref = {c: np.concatenate([[0.0], np.cumsum(extra[COMP_CODE[c]])]) for c in SLICKS}
    status, _ = simulator.sample_status(d, r, int(rw.circuit_key), s.n_laps, N_SCEN, np.random.default_rng(SEED + r))
    ev = d.events[(d.events.race_order < r) & d.events.lap_start.notna() & d.events.lap_end.notna()]
    lengths = {k: (g.lap_end - g.lap_start + 1).clip(1, 8).to_numpy(int) for k, g in ev.groupby("kind")}
    return Context(r=r, s=s, ovt=ovt, cap=cap, cum=cum, status_pool=status, lengths=lengths,
                   later_age={c: s.later_age[COMP_CODE[c]] for c in SLICKS},
                   drivers={int(n): i for i, n in enumerate(s.drivers)},
                   per_stop=(cp or {}).get("per_stop", 0.0), stop_cost=sc, pref=pref)


# ------------------------------------------------------------------ single-car plans

def _tyre(ctx, c, a0, k):
    """Tyre cost (s) of k more laps on compound c starting at age a0 (arrays allowed)."""
    g = np.arange(len(ctx.cum[c]))
    return np.interp(a0 + k, g, ctx.cum[c]) - np.interp(a0, g, ctx.cum[c])


def plan_options(ctx, comp0, age0, used, L, eloss, relax=False, done=0):
    """Ways to finish the race from the end of lap L on compound comp0 at age age0 (laps done on it).
    eloss[p]: expected pit loss for a stop at the end of lap p; done: tyre stops already made (for the
    learned per-stop cost). Returns a list of (cost s, stops tuple, new compounds tuple), cheapest first."""
    extra = lambda k: ctx.per_stop * max(done + k - 1, 0)
    n = ctx.s.n_laps
    cap = {c: np.inf for c in SLICKS} if relax else ctx.cap
    rule = lambda new: len(set(used) | {comp0} | set(new)) >= 2
    out = []
    R = n - L
    if rule(()) and age0 + R <= cap[comp0]:
        out.append((float(_tyre(ctx, comp0, age0, R)) + extra(0), (), ()))
    p = np.arange(L + 1, n)
    if len(p):
        first = _tyre(ctx, comp0, age0, p - L) + eloss[p]
        ok0 = age0 + (p - L) <= cap[comp0]
        for c1 in SLICKS:
            a1 = ctx.later_age[c1]
            if rule((c1,)):
                cost = first + _tyre(ctx, c1, a1, n - p)
                ok = ok0 & (a1 + n - p <= cap[c1])
                out += [(float(cost[i]) + extra(1), (int(p[i]),), (c1,)) for i in np.nonzero(ok)[0]]
            P1, P2 = np.meshgrid(p, p, indexing="ij")
            for c2 in SLICKS:
                if not rule((c1, c2)):
                    continue
                a2 = ctx.later_age[c2]
                cost = (first[:, None] + _tyre(ctx, c1, a1, P2 - P1) + eloss[P2] + _tyre(ctx, c2, a2, n - P2))
                ok = (ok0[:, None] & (P2 - P1 >= MIN_GAP) & (a1 + P2 - P1 <= cap[c1]) & (a2 + n - P2 <= cap[c2]))
                cost = np.where(ok, cost, np.inf)
                j = cost.argmin(1)
                for i in np.nonzero(np.isfinite(cost[np.arange(len(p)), j]))[0]:
                    out.append((float(cost[i, j[i]]) + extra(2), (int(p[i]), int(p[j[i]])), (c1, c2)))
    if not out and not relax:
        return plan_options(ctx, comp0, age0, used, L, eloss, relax=True, done=done)
    return sorted(out, key=lambda o: o[0])


# ------------------------------------------------------------------ the present, from the race state

def future_status(ctx, L, official, elapsed, rng):
    """[N_SCEN, n_laps + 2] lap status: laps after L from the pre-race scenarios, conditioned on now."""
    status = ctx.status_pool.copy()
    code = STATUS_CODE.get(official, 0)
    for i in range(len(status)):
        if status[i, L] != 0:                      # a sampled period running at L is replaced by the real now
            j = L + 1
            while j < status.shape[1] and status[i, j] == status[i, L]:
                status[i, j] = 0
                j += 1
    status[:, :L + 1] = 0
    status[:, L] = code
    if code:
        lens = ctx.lengths.get(official, np.array([2]))
        longer = lens[lens > elapsed]
        draws = rng.choice(longer if len(longer) else np.array([elapsed + 1]), len(status))
        for i, k in enumerate(draws):
            status[i, L + 1:L + 1 + int(k) - elapsed] = code
    return status


def pace_rows(ctx, state):
    """Usable laps so far: (drv, lap, adj) with adj = lap time - tyre cost - that lap's field median (s).
    Skipped: lap 1, in/out-laps, laps started within TRAFFIC_GAP of the car ahead, non-slick laps,
    slow laps (field median over 7% above the fastest lap's), |adj| >= 3 s."""
    s = ctx.s
    crossings = {}
    for c in state.cars.values():
        for lap, t in c.crossings.items():
            crossings.setdefault(lap, []).append(t)
    for lap in crossings:
        crossings[lap].sort()
    rows = []
    for c in state.cars.values():
        if c.number not in ctx.drivers:
            continue
        pits = set(c.pit_laps)
        for lap, t in c.lap_times.items():
            tyre = c.lap_tyre.get(lap)
            if lap < 2 or lap in pits or (lap - 1) in pits or tyre is None or tyre[0] not in SLICKS or tyre[1] is None:
                continue
            start = c.crossings.get(lap - 1)
            if start is not None:
                ahead = [x for x in crossings.get(lap - 1, []) if x < start]
                if ahead and (start - ahead[-1]).total_seconds() < TRAFFIC_GAP:
                    continue
            cost = racesim._tyre_cost(s.cost, np.array([COMP_CODE[tyre[0]]]), np.array([float(tyre[1])]))[0]
            rows.append((c.number, lap, t - cost))
    df = pd.DataFrame(rows, columns=["drv", "lap", "res"])
    if df.empty:
        return df.assign(adj=[])
    med = df.groupby("lap").res.transform("median")
    fast = df.groupby("lap").res.median()
    df["adj"] = df.res - med
    return df[(df.lap.map(fast) < fast.min() * 1.07) & (df.adj.abs() < 3.0)]


def live_pace(ctx, state, k=None, window=None, rows=None):
    """Free-air base lap (s) per car (s.drivers order): pre-race value updated with recent laps,
    shrunk towards it with k laps of prior weight. Returns (base, {driver: change in s/lap})."""
    s = ctx.s
    k = PACE_K if k is None else k
    window = PACE_WINDOW if window is None else window
    df = pace_rows(ctx, state) if rows is None else rows
    base = s.base.copy()
    if df.empty:
        return base, {}
    prior_rel = base - np.median(base)
    obs = {}
    for drv, g in df.sort_values("lap").groupby("drv"):
        g = g.tail(window)
        i = ctx.drivers[int(drv)]
        w = len(g) / (len(g) + k)
        new_rel = prior_rel[i] + w * (g.adj.median() - prior_rel[i])
        obs[int(drv)] = round(float(new_rel - prior_rel[i]), 3)
        base[i] = np.median(s.base) + new_rel
    return base, obs


def sc_adapt(P, status, L, window=None):
    """Plans that react to a neutralisation: in each scenario b, a car whose next stop q (after lap L+1)
    is due within `window` laps after a SC / VSC lap t (L+1 <= t < q) makes that stop at the end of the
    first such lap instead; its later stops stay where they were (they only get further away).
    Without this a plan is a fixed list of laps, and staying out gets no value from a safety car to come.
    P: [B, N, MAX_STOPS] stop laps (-1 none); status: [B, laps] lap status codes."""
    window = SC_WINDOW if window is None else window
    P = P.copy()
    q = P[:, :, 0]                                            # [B, N]
    t = np.arange(status.shape[1])
    neutral = status != 0                                     # [B, laps]
    for j in range(P.shape[1]):
        qj = q[:, j]
        lo = np.maximum(L + 1, qj - window)
        ok = neutral & (t[None, :] >= lo[:, None]) & (t[None, :] < qj[:, None]) & (qj[:, None] > L + 1)
        has = ok.any(1)
        P[has, j, 0] = ok[has].argmax(1)
    return P


def _lap_time(ctx, base_i, comp, age):
    return base_i + racesim._tyre_cost(ctx.s.cost, np.array([COMP_CODE[comp]]), np.array([float(age)]))[0]


class Engine:
    def __init__(self, ctx, n_scen=N_SCEN, horizon=HORIZON, seed=SEED, pref_scale=None, diag_scales=()):
        self.ctx, self.n_scen, self.horizon, self.seed = ctx, n_scen, horizon, seed
        self.pref_scale = PREF_SCALE if pref_scale is None else pref_scale
        self.diag_scales = tuple(diag_scales)      # also score the options at these scales (for tuning)

    def _present(self, state, L, base, eloss, loss_now):
        """Per car (s.drivers order): T at the end of lap L, tyre and age then, compounds used,
        fixed stops already known after L, and the plan from its own present."""
        ctx, s = self.ctx, self.ctx.s
        n = s.n_laps
        me = state.cars[self.driver]
        ref = me.crossings[L]
        i_me = ctx.drivers[self.driver]
        # slow-lap excess (safety car, VSC) on each lap, from the chosen car's own laps: added when projecting others
        excess = {}
        for lap, t in me.lap_times.items():
            tyre = me.lap_tyre.get(lap)
            if tyre and tyre[0] in SLICKS and tyre[1] is not None:
                excess[lap] = max(t - _lap_time(ctx, base[i_me], tyre[0], tyre[1]), 0.0)
        cars = []
        for i, drv in enumerate(s.drivers):
            c = state.cars.get(int(drv))
            if c is None or c.retired or c.laps == 0 or c.compound not in SLICKS:
                cars.append(None if c is None or c.retired or c.laps == 0 else "wet")
                continue
            k = c.laps
            in_lane = c.in_pit and (k not in c.pit_laps)
            # own present at lap k: tyre after lap k (a stop at the end of lap k already applied)
            used = [x for x in c.compounds_used if x in SLICKS]
            fixed = []                          # stops still to apply in the simulation: (lap, compound)
            if in_lane:                         # compound not known yet: the car's best plan pitting now
                comp_k, age_k = c.lap_tyre.get(k, (c.compound, c.tyre_age))
                opts = [o for o in plan_options(ctx, comp_k, (age_k or 0) + 1, used, k - 1, eloss, done=c.stops) if o[1][:1] == (k,)]
                newc = opts[0][2][0] if opts else ("HARD" if comp_k != "HARD" else "MEDIUM")
                comp, age = newc, ctx.later_age[newc]
                used = used + [newc]
            else:
                comp, age = c.compound, float(c.tyre_age or 0) + (0 if k in c.pit_laps else 1)
            pitted_at_k = in_lane or (k in c.pit_laps)
            plan = plan_options(ctx, comp, age, used, k, eloss, done=c.stops + int(in_lane))
            best = plan[0] if plan else (0.0, (), ())
            if k >= L:
                T = (c.crossings[L] - ref).total_seconds()
                tyre_L = c.lap_tyre.get(L, (comp, age))
                comp_L, age_L = tyre_L[0], float(tyre_L[1] or 0) + 1
                for p in sorted(x for x in c.pit_laps if x > L):
                    fixed.append((p, c.lap_tyre.get(p + 1, (c.compound,))[0]))
                if in_lane and k > L:
                    fixed.append((k, comp))
                if L in c.pit_laps or (in_lane and k == L):
                    comp_L = comp if k == L else c.lap_tyre.get(L + 1, (comp,))[0]
                    age_L = ctx.later_age.get(comp_L, 0.0)
                    T += OUT_SHARE * loss_now
                if comp_L not in SLICKS:
                    cars.append("wet")
                    continue
                stops = [p for p, _ in fixed] + list(best[1])
                comps = [comp_L] + [x for _, x in fixed] + list(best[2])
            else:                               # not yet at lap L: project forward
                T = (c.crossings[k] - ref).total_seconds() + (OUT_SHARE * loss_now if pitted_at_k else 0.0)
                stops_, comps_ = list(best[1]), list(best[2])
                for lap in range(k + 1, L + 1):
                    slow = excess.get(lap, 0.0)
                    T += _lap_time(ctx, base[i], comp, age) + (slow if slow > SLOW_LAP else 0.0)
                    age += 1
                    if stops_ and stops_[0] == lap:
                        T += loss_now
                        stops_.pop(0)
                        comp = comps_.pop(0)
                        age = ctx.later_age[comp]
                comp_L, age_L = comp, age
                stops, comps = stops_, [comp_L] + comps_
            cars.append({"T": T, "comp": comp_L, "age": age_L, "stops": stops, "comps": comps,
                         "used": sorted(set(used) | {comp_L}), "k": k})
        return cars

    def decide(self, state, driver, extra=()):
        """Call for `driver`, who has just completed lap L = its laps. None if no call can be made.
        extra: plans (stops, compounds) to evaluate alongside but never to choose (e.g. the team's real
        plan, for evaluation); returned under "extra". The random draws do not depend on extra."""
        ctx, s = self.ctx, self.ctx.s
        self.driver = driver
        me = state.cars[driver]
        L, n = me.laps, s.n_laps
        if me.retired or L < 2 or L >= n - 1 or me.compound not in SLICKS or state.official == "RED" or me.in_pit:
            return None
        rng = np.random.default_rng(self.seed + ctx.r * 1000 + L)
        elapsed = max(L - state.status_lap, 0) if state.official in ("SC", "VSC") else 0
        status = future_status(ctx, L, state.official, elapsed, rng)
        loss_tab = np.array([s.pit_loss["GREEN"], s.pit_loss["SC"], s.pit_loss["VSC"]])
        eloss = loss_tab[status].mean(0)
        loss_now = float(loss_tab[STATUS_CODE.get(state.official, 0)])
        base, pace_adj = live_pace(ctx, state)
        cars = self._present(state, L, base, eloss, loss_now)
        i_me = ctx.drivers[driver]
        mine = cars[i_me]
        if not isinstance(mine, dict):
            return None

        # candidates for the chosen car
        opts = plan_options(ctx, mine["comp"], mine["age"], mine["used"], L, eloss, done=me.stops)
        cands = {}
        add = lambda o: cands.setdefault((o[1], o[2]), o)
        for p in range(L + 1, min(L + self.horizon, n - 1) + 1):
            o = next((o for o in opts if o[1][:1] == (p,)), None)
            if o:
                add(o)
        for c1 in SLICKS:
            o = next((o for o in opts if o[1][:1] == (L + 1,) and o[2][0] == c1), None)
            if o:
                add(o)
        o = next((o for o in opts if not o[1]), None)
        if o:
            add(o)
        if opts:
            add(opts[0])
        cands = list(cands.values())
        if not cands:
            return None
        n_own = len(cands)
        for st_, cs in extra:
            if all(c in SLICKS for c in cs) and all(p > L for p in st_) and len(st_) <= racesim.MAX_STOPS:
                cands.append((np.nan, tuple(st_), tuple(cs)))

        # multi-car simulation from the end of lap L
        K, S, N = len(cands), len(status), len(s.drivers)
        B = K * S
        comps = np.full((N, racesim.MAX_STOPS + 1), -1)
        stops = np.full((N, racesim.MAX_STOPS), -1)
        T0, age0, alive = np.zeros(N), np.zeros(N), np.zeros(N, bool)
        for i, c in enumerate(cars):
            if not isinstance(c, dict):
                continue
            alive[i] = True
            T0[i], age0[i] = c["T"], c["age"]
            cc = [COMP_CODE[x] for x in c["comps"]][:racesim.MAX_STOPS + 1]
            comps[i, :len(cc)] = cc
            ss = c["stops"][:racesim.MAX_STOPS]
            stops[i, :len(ss)] = ss
        C = np.tile(comps, (B, 1, 1))
        P = np.tile(stops, (B, 1, 1))
        for k, (_, st_, cs) in enumerate(cands):
            C[k * S:(k + 1) * S, i_me, :] = -1
            C[k * S:(k + 1) * S, i_me, :1 + len(cs)] = [COMP_CODE[mine["comp"]]] + [COMP_CODE[x] for x in cs]
            P[k * S:(k + 1) * S, i_me, :] = -1
            P[k * S:(k + 1) * S, i_me, :len(st_)] = st_
        # rivals cover: a car up to COVER_GAP ahead whose next stop is within COVER_WINDOW laps after the
        # chosen car's stop moves its stops forward so that it stops the lap after (no free undercut)
        for k, (_, st_, _) in enumerate(cands):
            if not st_:
                continue
            p = st_[0]
            for j, c in enumerate(cars):
                if j == i_me or not isinstance(c, dict) or not c["stops"]:
                    continue
                q = c["stops"][0]
                if 0 < T0[i_me] - T0[j] <= COVER_GAP and p < q <= p + COVER_WINDOW and p + 1 < n:
                    ss = [x - (q - p - 1) for x in c["stops"][:racesim.MAX_STOPS]]
                    P[k * S:(k + 1) * S, j, :len(ss)] = ss
        team_rows = P[n_own * S:, i_me].copy()                 # plans given as extra are kept as they are
        P = sc_adapt(P, np.tile(status, (K, 1)), L)
        P[n_own * S:, i_me] = team_rows
        sc_run = np.full(B, elapsed if state.official == "SC" else 0)
        start = racesim.Start(lap=L, T=np.tile(T0, (B, 1)), alive=np.tile(alive, (B, 1)), sc_run=sc_run)
        s_live = racesim.Setup(**{**s.__dict__, "base": base})
        Tf, pos = racesim.simulate(s_live, C, P, np.tile(age0, (B, 1)), np.tile(status, (K, 1)), ctx.ovt,
                                   np.random.default_rng(self.seed + ctx.r), start=start, crn=K)
        # the chosen car's learned tyre-age cost of each candidate, added to its race time
        pen = np.zeros(K)
        if ctx.pref:
            g = lambda c, a: np.interp(a, np.arange(len(ctx.pref[c])), ctx.pref[c])
            for k, (_, st_, cs) in enumerate(cands):
                bounds, seq = [L, *st_, n], [mine["comp"], *cs]
                for j, c in enumerate(seq):
                    a0 = mine["age"] if j == 0 else ctx.later_age[c]
                    pen[k] += g(c, a0 + bounds[j + 1] - bounds[j]) - g(c, a0)
        pen += np.array([ctx.per_stop * max(me.stops + len(st_) - 1, 0) for _, st_, _ in cands])   # learned per-stop cost
        pen -= pen[:n_own].min()                     # only differences between the car's own options matter
        raw_pos = pos[:, i_me].reshape(K, S).mean(1)
        others = np.delete(np.where(np.isfinite(Tf), Tf, np.nan), i_me, axis=1)
        best_other = np.nanmin(others, 1)

        def score(scale):
            T_me = Tf[:, i_me] + np.repeat(scale * pen, S)
            return ((1 + (others < T_me[:, None]).sum(1)).reshape(K, S).mean(1),
                    (T_me - best_other).reshape(K, S).mean(1))      # expected position, margin to the best other car
        exp_pos, exp_t = score(self.pref_scale)
        diag = {sc: score(sc) for sc in self.diag_scales}
        order = sorted(range(n_own), key=lambda k: (round(exp_pos[k] / TIE), exp_t[k]))
        label = lambda st_, cs: " ".join(f"L{p}->{COMP_LETTER[c]}" for p, c in zip(st_, cs)) or "no more stops"
        option = lambda k: {"stops": list(cands[k][1]), "compounds": list(cands[k][2]), "plan": label(cands[k][1], cands[k][2]),
                            "expected_position": float(exp_pos[k]), "expected_margin_s": float(exp_t[k]),
                            "expected_position_raw": float(raw_pos[k]), "tyre_age_cost_s": float(self.pref_scale * pen[k]),
                            "single_car_cost": float(cands[k][0]),
                            **({"by_scale": {sc: (float(p_[k]), float(t_[k])) for sc, (p_, t_) in diag.items()}} if diag else {})}
        options = [option(k) for k in order]
        best = options[0]
        box = bool(best["stops"]) and best["stops"][0] == L + 1
        box_opts = [o for o in options if o["stops"][:1] == [L + 1]]
        stay_opts = [o for o in options if o["stops"][:1] != [L + 1]]
        pos_now = [c.number for c in state.order()].index(driver) + 1
        window = box_window(options, best)
        return {"lap": L, "driver": me.driver, "driver_number": driver, "position": pos_now,
                "compound": mine["comp"], "tyre_age": mine["age"], "status": state.official,
                "call": f"BOX -> {COMP_LETTER[best['compounds'][0]]}" if box else "STAY OUT",
                "plan": best["plan"], "expected_position": best["expected_position"],
                "box_now": box_opts[0] if box_opts else None, "stay_out": stay_opts[0] if stay_opts else None,
                "options": options, "window": window, "pace_adjustment": pace_adj.get(driver),
                "extra": [option(k) for k in range(n_own, K)]}


def can_still_pit(state, n, t):
    """Whether car n, mid-lap at time t, can still be told to box at the end of the lap it is on (a call
    made when a SC / VSC is called mid-lap): not in the pit lane, and over PIT_ENTRY_MARGIN s from the line
    by its last lap time."""
    c = state.cars.get(n)
    if c is None or c.retired or c.in_pit or c.laps < 2 or c.laps not in c.crossings or not c.last_lap:
        return False
    return (t - c.crossings[c.laps]).total_seconds() < c.last_lap - PIT_ENTRY_MARGIN


def box_window(options, best, pos_tol=None, time_tol=None):
    """Laps of the next stop that are as good as the best plan's, within pos_tol expected positions and
    time_tol s: the run of such first-stop laps around the best one, [first, last]; None if the best
    plan makes no more stops. The model's cost of timing is flat over a few laps, so the window says more
    than the single lap of the call."""
    pos_tol = WINDOW_POS if pos_tol is None else pos_tol
    time_tol = WINDOW_TIME if time_tol is None else time_tol
    if not best["stops"]:
        return None
    by_lap = {}
    for o in options:
        if o["stops"]:
            p = o["stops"][0]
            if p not in by_lap or (o["expected_position"], o["expected_margin_s"]) < by_lap[p]:
                by_lap[p] = (o["expected_position"], o["expected_margin_s"])
    good = lambda p: p in by_lap and by_lap[p][0] <= best["expected_position"] + pos_tol \
        and by_lap[p][1] <= best["expected_margin_s"] + time_tol
    lo = hi = best["stops"][0]
    while good(lo - 1):
        lo -= 1
    while good(hi + 1):
        hi += 1
    return [lo, hi]


def format_call(c):
    fmt = lambda o: "-" if o is None else f"P{o['expected_position']:.2f} ({o['plan']})"
    return (f"L{c['lap']:>2} P{c['position']:<2} {COMP_LETTER.get(c['compound'], '?')}{int(c['tyre_age']):<2} {c['status']:<5} "
            f"{c['call']:<10} plan {c['plan']:<22} window {'-' if not c.get('window') else 'L%d-L%d' % tuple(c['window'])} | box now {fmt(c['box_now'])} | stay out {fmt(c['stay_out'])}")
