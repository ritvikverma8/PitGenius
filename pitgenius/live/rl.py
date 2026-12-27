"""Reinforcement-learning pit-stop policy (step 20), trained in the multi-car simulator.

One learning car decides lap by lap (stay out, or box for soft / medium / hard) while every other car
runs the recommended pre-race plan (moved onto safety cars as in the live engine). The reward is the
learning car's finishing position, known only at the end of the race, so the action values are
learned by Monte-Carlo control rather than by bootstrapping: Q(state, action) = expected finishing
position after taking the action and following the current policy, fitted by gradient boosting on
simulated episodes. Round 0 uses a broad exploration policy (random 1-2 stop plans, sometimes reacting
to safety cars); each later round plays the greedy policy of the previous Q (with some exploration)
and refits on all the data so far.

The state is described in race-independent terms (progress, position, gaps, tyre cost of staying out
versus fresh tyres, pit loss, safety car), so that a policy trained on early races applies to later
ones: training uses only races before the test window (walk-forward split).

    python -m pitgenius train-rl [--rounds 3] [--episodes 64]      # trains, saves models/rl/policy.pkl
"""
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .. import racesim, simulator
from ..config import COMP_CODE, SLICKS
from .engine import context, sc_adapt

ROOT = Path(__file__).resolve().parents[2]
POLICY_PATH = ROOT / "models" / "rl" / "policy.pkl"
N_ACT = 1 + len(SLICKS)            # 0 = stay out, 1 + compound code = box for that compound
MIN_LAPS_ON_SET = 3               # no stop on a set younger than this
MAX_STOPS = 3
EPS = 0.01                        # exploration while training: chance per lap of a random legal action
GAP_CAP = 30.0                    # s, gaps beyond this (or no car) are this
FEATURES = ["prog", "laps_left", "pos", "n_alive", "gap_ahead", "gap_behind", "comp", "age", "made",
            "rule_met", "status", "sc_run", "loss_green", "loss_now", "cost_now", "slope",
            "stay_to_end", "fresh_best", "act", "act_new", "act_fresh"]


# ------------------------------------------------------------------ state description

class Track:
    """Per-race tables the features need (from the simulator setup)."""

    def __init__(self, s):
        self.s = s
        self.n = s.n_laps
        cost = s.cost
        self.cum = np.concatenate([np.zeros((cost.shape[0], 1)), np.cumsum(cost, 1)], 1)    # [comp, age]
        self.later = np.array([s.later_age[c] for c in range(len(SLICKS))])
        self.loss = np.array([s.pit_loss["GREEN"], s.pit_loss["SC"], s.pit_loss["VSC"]])

    def _at(self, comp, a):
        hi = self.cum.shape[1] - 1
        a = np.clip(np.asarray(a, float), 0, hi)
        i = np.minimum(np.floor(a).astype(int), hi - 1)
        f = a - i
        return self.cum[comp, i] * (1 - f) + self.cum[comp, i + 1] * f

    def run_cost(self, comp, a0, k):
        """Tyre cost (s) of k laps on compound comp from age a0 (scalars or arrays)."""
        comp, a0, k = np.broadcast_arrays(np.asarray(comp, int), np.asarray(a0, float), np.asarray(k, float))
        return self._at(comp, a0 + k) - self._at(comp, a0)


def base_features(tr, lap, me, T, alive, comp, age, made, used, status_now, sc_run):
    """[B, ...] state features of car `me` at the start of `lap` (decision: box at the end of it)."""
    s = tr.s
    B = T.shape[0]
    Tm = np.where(alive, T, np.inf)
    mine = Tm[:, me][:, None]
    ahead = np.where(Tm < mine, Tm, -np.inf).max(1)
    behind = np.where((Tm > mine) & np.isfinite(Tm), Tm, np.inf).min(1)
    c, a = comp[:, me], age[:, me]
    left = tr.n - lap + 1                                   # laps still to run, this one included
    cost_now = racesim._tyre_cost(s.cost, c, a)
    slope = racesim._tyre_cost(s.cost, c, a + 1) - cost_now
    stay = tr.run_cost(c, a, left)
    fresh = np.array([[float(tr.run_cost(k, tr.later[k], max(left - 1, 0))) for k in range(len(SLICKS))]])
    fresh = np.repeat(fresh, B, 0)                          # [B, comp]: fresh set from the end of this lap
    return {"prog": np.full(B, lap / tr.n), "laps_left": np.full(B, left),
            "pos": 1 + (Tm < mine).sum(1), "n_alive": alive.sum(1),
            "gap_ahead": np.clip(np.nan_to_num(mine[:, 0] - ahead, posinf=GAP_CAP), 0, GAP_CAP),
            "gap_behind": np.clip(np.nan_to_num(behind - mine[:, 0], posinf=GAP_CAP), 0, GAP_CAP),
            "comp": c, "age": a, "made": made, "rule_met": (used.sum(1) >= 2).astype(int),
            "status": status_now, "sc_run": sc_run, "loss_green": np.full(B, tr.loss[0]),
            "loss_now": tr.loss[status_now], "cost_now": cost_now, "slope": slope,
            "stay_to_end": stay - fresh.min(1), "fresh_best": fresh.min(1), "_fresh": fresh, "_used": used}


def action_rows(f, acts):
    """Feature matrix for the given actions ([B] array of action codes)."""
    B = len(acts)
    c = np.clip(acts - 1, 0, len(SLICKS) - 1)
    new = (acts > 0) & ~f["_used"][np.arange(B), c]
    fr = np.where(acts > 0, f["_fresh"][np.arange(B), c] - f["fresh_best"], 0.0)
    cols = {k: v for k, v in f.items() if not k.startswith("_")}
    cols.update({"act": acts, "act_new": new.astype(int), "act_fresh": fr})
    return pd.DataFrame(cols)[FEATURES]


def legal(f, lap, tr):
    """[B, N_ACT] allowed actions; staying out is illegal on the last chance to meet the two-compound rule."""
    B = len(f["pos"])
    ok = np.ones((B, N_ACT), bool)
    can_pit = (lap >= 2) & (lap <= tr.n - 1) & (f["age"] >= MIN_LAPS_ON_SET) & (f["made"] < MAX_STOPS)
    ok[:, 1:] &= np.asarray(can_pit)[:, None] if np.ndim(can_pit) else can_pit
    must = (f["rule_met"] == 0) & (lap == tr.n - 1)
    ok[must, 0] = False
    # on the last chance a stop must bring a new compound
    for k in range(len(SLICKS)):
        ok[must & f["_used"][:, k], 1 + k] = False
    ok[~ok.any(1), 0] = True                     # no way to meet the rule any more: stay out (scored last)
    return ok


# ------------------------------------------------------------------ policies (racesim.simulate hook)

class Recorder:
    """Base: records (features, action) at every decision lap; subclasses choose the actions."""

    def __init__(self, tr, car, record=True):
        self.tr, self.car, self.record, self.rows = tr, car, record, []

    def act(self, lap, v):
        tr = self.tr
        B = v["T"].shape[0]
        self.rule_ok = v["used"].sum(1) >= 2         # compounds used so far (after the last lap: final)
        self.stops_made = v["made"].copy()
        if lap < 2 or lap > tr.n - 1:
            return np.zeros(B, bool), v["comp"][:, self.car]
        f = base_features(tr, lap, self.car, v["T"], v["alive"], v["comp"], v["age"], v["made"], v["used"],
                          v["status"][:, lap], v["sc_run"])
        ok = legal(f, lap, tr)
        a = self.choose(lap, f, ok, v)
        a = np.where(ok[np.arange(B), a], a, np.where(ok[:, 0], 0, ok.argmax(1)))
        alive = v["alive"][:, self.car]
        if self.record and alive.any():
            X = action_rows({k: (x[alive] if isinstance(x, np.ndarray) and len(x) == B else x) for k, x in f.items()}, a[alive])
            X["_b"] = np.nonzero(alive)[0]
            self.rows.append(X)
        return a > 0, np.maximum(a - 1, 0)

    def scored(self, final_pos):
        """Finishing positions, last place (field size) when the two-compound rule was not met."""
        return np.where(self.rule_ok, final_pos, len(self.tr.s.drivers))

    def data(self, final_pos):
        """Recorded rows with the target (finishing position of the episode, see scored)."""
        if not self.rows:
            return pd.DataFrame(columns=FEATURES + ["y"])
        X = pd.concat(self.rows, ignore_index=True)
        X["y"] = self.scored(final_pos)[X.pop("_b").to_numpy()]
        return X


class Explore(Recorder):
    """Round-0 behaviour: per scenario a random 1-2 stop plan and compounds meeting the rule; half the
    scenarios move a stop due within 12 laps onto a safety-car lap; small chance of a random stop."""

    def __init__(self, tr, car, rng, eps=0.01):
        super().__init__(tr, car)
        self.rng, self.eps, self.plan = rng, eps, None

    def _plans(self, B, comp0):
        n, rng = self.tr.n, self.rng
        two = rng.random(B) < 0.45
        p1 = np.where(two, rng.uniform(0.12, 0.45, B), rng.uniform(0.2, 0.7, B)) * n
        p2 = np.where(two, p1 + rng.uniform(0.2, 0.45, B) * n, 10 ** 6)
        p2 = np.where(p2 > n - 3, 10 ** 6, p2)
        c1 = rng.integers(0, len(SLICKS), B)
        c1 = np.where((c1 == comp0) & (p2 > n), (c1 + rng.integers(1, len(SLICKS), B)) % len(SLICKS), c1)
        c2 = rng.integers(0, len(SLICKS), B)
        c2 = np.where((c1 == comp0) & (c2 == comp0), (c2 + 1) % len(SLICKS), c2)
        self.plan = {"stops": np.stack([np.round(p1), np.round(p2)], 1).astype(int), "comps": np.stack([c1, c2], 1),
                     "react": rng.random(B) < 0.5}

    def choose(self, lap, f, ok, v):
        B = len(f["pos"])
        if self.plan is None:
            self._plans(B, v["comp"][:, self.car])
        k = np.minimum(f["made"], 1)
        nxt = self.plan["stops"][np.arange(B), k]
        nxt = np.where(f["made"] >= 2, 10 ** 6, nxt)
        due = nxt <= lap
        react = self.plan["react"] & (f["status"] > 0) & (nxt - lap <= 12)
        rand = self.rng.random(B) < self.eps
        pit = due | react | rand
        c = self.plan["comps"][np.arange(B), k]
        c = np.where(rand & ~due & ~react, self.rng.integers(0, len(SLICKS), B), c)
        return np.where(pit, 1 + c, 0)


class Greedy(Recorder):
    """argmin over legal actions of the expected finishing position; with probability eps per lap a random
    legal action (exploration while training)."""

    def __init__(self, tr, car, q, rng=None, eps=0.0, record=False):
        super().__init__(tr, car, record)
        self.q, self.rng, self.eps = q, rng, eps
        self.last = None

    def values(self, f):
        B = len(f["pos"])
        return np.stack([self.q.predict(action_rows(f, np.full(B, a))) for a in range(N_ACT)], 1)

    def choose(self, lap, f, ok, v):
        Q = np.where(ok, self.values(f), np.inf)
        a = Q.argmin(1)
        self.last = Q
        if self.eps and self.rng is not None:
            r = self.rng.random(len(a)) < self.eps
            if r.any():
                pick = np.array([self.rng.choice(np.nonzero(row)[0]) for row in ok[r]])
                a[r] = pick
        return a


# ------------------------------------------------------------------ episodes

class Race:
    """Simulator inputs for one race: setup, overtaking model, rivals' plan, sampled race status."""

    def __init__(self, d, r):
        from ..models import pitloss
        from ..models import degradation  # noqa: E401
        self.ctx = ctx = context(d, r)
        self.s, self.r = ctx.s, r
        self.tr = Track(ctx.s)
        rec = simulator.recommend(d, pitloss.build_stops(d), degradation.fit(d.cl[d.cl.race_order < r]), r,
                                  ages=simulator.tyre_ages(d, r), stop_cost=ctx.stop_cost,
                                  count_penalty={"per_stop": ctx.per_stop})
        self.rec = rec
        N = len(self.s.drivers)
        self.comps, self.stops = racesim.plan_arrays(rec, N)
        first_c = {"S": "SOFT", "M": "MEDIUM", "H": "HARD"}[rec["recommended"][0]]
        self.ages = simulator.tyre_ages(d, r)
        self.start_age = np.full(N, self.ages["first"].get(first_c, 0.0))
        self.circuit = int(rec["circuit_key"])
        self.d = d

    def status(self, B, seed):
        st, _ = simulator.sample_status(self.d, self.r, self.circuit, self.s.n_laps, B, np.random.default_rng(seed))
        return st

    def run(self, car, policy, B, seed, start_comp=None, rival_sc=True):
        """One simulation of B episodes with `policy` deciding for `car`. Returns final positions [B, N]."""
        N = len(self.s.drivers)
        status = self.status(B, seed)
        C = np.tile(self.comps, (B, 1, 1))
        P = np.tile(self.stops, (B, 1, 1))
        if rival_sc:
            P = sc_adapt(P, status, 0)
        age0 = np.tile(self.start_age, (B, 1))
        if policy is not None:
            P[:, car] = -1
            C[:, car, 1:] = -1
            if start_comp is not None:                     # [B] compound codes on the grid
                start_comp = np.broadcast_to(start_comp, (B,))
                C[:, car, 0] = start_comp
                age0[:, car] = [self.ages["first"].get(SLICKS[int(c)], 0.0) for c in start_comp]
        _, pos = racesim.simulate(self.s, C, P, age0, status, self.ctx.ovt, np.random.default_rng(seed + 1),
                                  policy=policy)
        return pos


def episodes(race, policy_for, cars, B, seed, rng):
    """Training rows from every car in `cars` learning in turn (others on the plan)."""
    out = []
    for car in cars:
        pol = policy_for(race.tr, car)
        start = rng.integers(0, len(SLICKS), B)              # varied start compounds for coverage
        pos = race.run(car, pol, B, seed + 7919 * car, start_comp=start)
        X = pol.data(pos[:, car])
        X["race"] = race.r
        out.append(X)
    return pd.concat(out, ignore_index=True)


class QModel:
    """Q(state, action) = expected finishing position. target "gain": the regressor learns the change of
    position from the decision lap to the finish (same ranking of actions, generalises better); "final":
    the finishing position itself. `drop`: features left out of the regressor."""

    def __init__(self, target="gain", min_leaf=40, drop=()):
        self.target, self.min_leaf, self.drop = target, min_leaf, tuple(drop)
        self.cols = [c for c in FEATURES if c not in self.drop]
        cat = [self.cols.index(c) for c in ("comp", "status", "act") if c in self.cols]
        self.m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, max_leaf_nodes=48, min_samples_leaf=min_leaf,
                                               l2_regularization=1.0, categorical_features=cat, random_state=0)

    def fit(self, X, y, sample_weight=None):
        t = y - X["pos"].to_numpy() if self.target == "gain" else y
        self.m.fit(X[self.cols], t, sample_weight=sample_weight)
        return self

    def predict(self, X):
        p = self.m.predict(X[self.cols])
        return p + X["pos"].to_numpy() if self.target == "gain" else p


def fit_q(X, stay_share=0.25, seed=0, **q):
    """Q on all rows taking pit actions and a sample of stay-out rows (most laps are stay-out laps)."""
    rng = np.random.default_rng(seed)
    keep = (X.act > 0) | (rng.random(len(X)) < stay_share)
    w = np.where(X.act[keep] > 0, 1.0, 1.0 / stay_share)
    return QModel(**q).fit(X.loc[keep, FEATURES], X.y[keep].to_numpy(), sample_weight=w)


def train_races(d, last=None):
    """Simulated races before the test window (walk-forward split), from race 9 (stop-timing fits need 8+)."""
    last = simulator.TEST_START if last is None else last
    rs = simulator.sim_races(d, first=9)
    return [int(r) for r in rs.race_order if r < last]


def _round_worker(args):
    r, round_, B, seed, q_bytes, cars, eps = args
    import warnings
    warnings.filterwarnings("ignore")
    from .. import dataset
    d = dataset.load()
    race = Race(d, r)
    rng = np.random.default_rng(seed + r)
    if q_bytes is None:
        pf = lambda tr, car: Explore(tr, car, rng)
    else:
        q = pickle.loads(q_bytes)
        pf = lambda tr, car: Greedy(tr, car, q, rng=rng, eps=eps, record=True)
    return episodes(race, pf, cars, B, seed + 1000 * round_ + r, rng)


def train(d=None, rounds=3, B=64, cars=range(10), eps=EPS, workers=None, races=None, seed=0, log=print, save=True,
          path=None, **qopt):
    """Monte-Carlo control. qopt: QModel options (target, min_leaf, drop). Returns (q, info)."""
    import os
    from concurrent.futures import ProcessPoolExecutor
    from .. import dataset
    d = dataset.load() if d is None else d
    rs = train_races(d) if races is None else list(races)
    workers = workers or max(1, min(len(rs), (os.cpu_count() or 2) - 2))
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    log(f"RL training: {len(rs)} races ({min(rs)}-{max(rs)}), {len(list(cars))} learning cars x {B} episodes, "
        f"{rounds} rounds, eps {eps}, {qopt or 'default Q'}")
    data, q, info = [], None, {"races": rs, "rounds": [], "eps": eps, "q": {k: list(v) if isinstance(v, tuple) else v for k, v in qopt.items()}}
    for k in range(rounds):
        t0 = time.time()
        qb = None if q is None else pickle.dumps(q)
        with ProcessPoolExecutor(workers) as ex:
            parts = list(ex.map(_round_worker, [(r, k, B, seed, qb, list(cars), eps) for r in rs]))
        X = pd.concat(parts, ignore_index=True)
        X["round"] = k
        data.append(X)
        q = fit_q(pd.concat(data, ignore_index=True), seed=seed + k, **qopt)
        played = X.groupby("race").y.mean().mean()
        info["rounds"].append({"round": k, "rows": int(len(X)), "pit_rows": int((X.act > 0).sum()),
                               "mean_finish_of_played_policy": float(played), "seconds": round(time.time() - t0, 1)})
        log(f"  round {k}: {len(X)} decisions ({(X.act > 0).sum()} stops), mean finish of the played policy "
            f"{played:.2f}, {time.time() - t0:.0f} s")
    if save:
        path = Path(path or POLICY_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps({"q": q, "info": info, "features": FEATURES}))
        log(f"saved {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    return q, info


def load(path=POLICY_PATH):
    return pickle.loads(Path(path).read_bytes())["q"]
