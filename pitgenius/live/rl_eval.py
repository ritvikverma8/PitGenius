"""Evaluation of the RL pit-stop policy (step 20) on the test races (none used in training).

  - in the simulator: each of the first `cars` grid slots in turn decides by the policy while everyone
    else runs the recommended plan; against the same car on the recommended plan (which also moves
    stops onto safety cars), with the same sampled race status and random draws (paired);
  - against the teams: the policy's call at every lap of the real race (and mid-lap when a SC / VSC is
    called), scored exactly like the live engine (evaluate.summarise), for the first `n_drivers` cars.

    python -m pitgenius evaluate-rl [--episodes 128] [--workers N]      # outputs/rl_eval/
"""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import COMP_CODE, SLICKS
from . import rl

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "rl_eval"
STATUS_CODE = {"GREEN": 0, "SC": 1, "VSC": 2}


def sim_compare(race, q, cars, B, seed):
    """Rows per (car): mean finishing position on the plan and by the policy (paired scenarios)."""
    rows = []
    first = COMP_CODE[{"S": "SOFT", "M": "MEDIUM", "H": "HARD"}[race.rec["recommended"][0]]]
    for car in cars:
        sd = seed + 7919 * car
        base = race.run(car, None, B, sd)[:, car]
        pol = rl.Greedy(race.tr, car, q)
        mine = pol.scored(race.run(car, pol, B, sd, start_comp=first)[:, car])
        rows.append({"race_order": race.r, "car": car, "plan_pos": float(base.mean()), "rl_pos": float(mine.mean()),
                     "rl_better": float((mine < base).mean()), "rl_worse": float((mine > base).mean()),
                     "rl_rule_broken": float((~pol.rule_ok).mean()), "rl_stops": float(np.mean(pol.stops_made))})
    return rows


def _state_features(race, st, drv, L):
    """Features of a real car after lap L (decision: box at the end of lap L + 1), as in the simulator."""
    tr, s = race.tr, race.s
    c = st.cars[drv]
    lap = L + 1
    # gaps from the line crossings of lap L (cars behind not yet across: their lap L - 1 gap)
    ref = c.crossings[L]
    ahead = [(ref - x.crossings[L]).total_seconds() for x in st.cars.values()
             if x is not c and not x.retired and L in x.crossings and x.crossings[L] < ref]
    behind = []
    for x in st.cars.values():
        if x is c or x.retired:
            continue
        if L in x.crossings and x.crossings[L] > ref:
            behind.append((x.crossings[L] - ref).total_seconds())
        elif L not in x.crossings and (L - 1) in x.crossings and (L - 1) in c.crossings and x.crossings[L - 1] > c.crossings[L - 1]:
            behind.append((x.crossings[L - 1] - c.crossings[L - 1]).total_seconds())
    alive = sum(1 for x in st.cars.values() if not x.retired and x.laps > 0)
    comp = COMP_CODE[c.compound]
    age = float(c.tyre_age or 0) + (0 if L in c.pit_laps else 1)
    used = np.zeros((1, len(SLICKS)), bool)
    for x in c.compounds_used:
        if x in SLICKS:
            used[0, COMP_CODE[x]] = True
    code = STATUS_CODE.get(st.official, 0)
    sc_run = max(L - st.status_lap, 0) if st.official == "SC" else 0
    N = 2
    T = np.zeros((1, N))
    T[0, 1] = np.inf
    f = rl.base_features(tr, lap, 0, T, np.array([[True, False]]), np.array([[comp, 0]]), np.array([[age, 0.0]]),
                         np.array([c.stops]), used, np.array([code]), np.array([sc_run]))
    pos = [x.number for x in st.order()].index(drv) + 1
    f.update({"pos": np.array([pos]), "n_alive": np.array([alive]),
              "gap_ahead": np.array([min(min(ahead), rl.GAP_CAP) if ahead else rl.GAP_CAP]),
              "gap_behind": np.array([min(min(behind), rl.GAP_CAP) if behind else rl.GAP_CAP])})
    return f, lap


def _race(args):
    r, n_drivers, cars, B, seed, q_path = args
    import warnings
    warnings.filterwarnings("ignore")
    from .. import dataset, racesim
    from ..config import COMP_CODE as CC
    from .engine import can_still_pit
    from .feed import ReplayFeed
    from .state import RaceState
    t0 = time.time()
    d = dataset.load()
    q = rl.load(q_path)
    race = rl.Race(d, r)
    sim = sim_compare(race, q, cars, B, seed + r)
    # replay against the teams
    s = race.s
    code_comp = {v: k for k, v in CC.items()}
    comps, stops, _ = racesim.actual_strategies(d, r, s.drivers)
    drivers = [int(x) for x in s.drivers[:n_drivers]]
    team = {}
    for i, n in enumerate(s.drivers):
        ps = [int(p) for p in stops[i] if p >= 0]
        team[int(n)] = (ps, [code_comp[int(c)] for c in comps[i][1:1 + len(ps)]])
    st = RaceState()
    pol = rl.Greedy(race.tr, 0, q)
    rows, official = [], {}
    for m in ReplayFeed(d, r):
        before = st.official
        st.update(m)
        if m.kind == "lap":
            official.setdefault(m.data["lap_number"], st.official)
        if m.kind == "lap" and m.data["driver_number"] in drivers:
            due, trigger = [m.data["driver_number"]], "lap"
        elif m.kind == "race_control" and st.official in ("SC", "VSC") and st.official != before:
            due, trigger = [n for n in drivers if can_still_pit(st, n, m.t)], "status"
        else:
            continue
        for drv in due:
            c = st.cars[drv]
            L = c.laps
            if c.retired or L < 2 or L >= s.n_laps - 1 or c.compound not in SLICKS or c.in_pit or st.official == "RED" \
                    or L not in c.crossings:
                continue
            f, lap = _state_features(race, st, drv, L)
            ok = rl.legal(f, lap, race.tr)
            Q = np.where(ok, pol.values(f), np.inf)[0]
            a = int(Q.argmin())
            ps, _ = team[drv]
            rows.append({"race_order": r, "driver_number": drv, "lap": L, "trigger": trigger, "status": st.official,
                         "position": int(f["pos"][0]), "box": a > 0, "compound": SLICKS[a - 1] if a else None,
                         "q_stay": float(Q[0]), "q_box": float(Q[1:].min()),
                         "call_pos": np.nan, "box_pos": np.nan, "stay_pos": np.nan, "team_pos": np.nan,
                         "team_boxes_next": bool((L + 1) in ps)})
    periods, run = [], None
    for lap in sorted(official):
        if official[lap] in ("SC", "VSC"):
            if run and run["kind"] == official[lap] and lap == run["end"] + 1:
                run["end"] = lap
            else:
                run = {"kind": official[lap], "start": lap, "end": lap}
                periods.append(run)
        else:
            run = None
    meta = {"race_order": int(r), "race_laps": int(s.n_laps), "plan_stops": race.rec["stops"], "plan": race.rec["recommended"],
            "team_stops": {n: team[n][0] for n in drivers}, "periods": periods, "seconds": time.time() - t0}
    return sim, rows, meta


def run(n_drivers=5, cars=range(10), B=128, workers=None, races=None, seed=11, q_path=None, out_dir=OUT_DIR, log=print):
    from .. import dataset, simulator
    from .evaluate import summarise
    d = dataset.load()
    rs = [int(r) for r in simulator.sim_races(d).race_order] if races is None else list(races)
    workers = workers or max(1, min(len(rs), (os.cpu_count() or 2) - 2))
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    q_path = str(q_path or rl.POLICY_PATH)
    t0 = time.time()
    log(f"RL policy evaluation: {len(rs)} test races; simulator: first {len(list(cars))} grid slots x {B} scenarios; "
        f"replay: first {n_drivers} cars")
    sims, calls, metas = [], [], []
    with ProcessPoolExecutor(workers) as ex:
        for sim, rows, meta in ex.map(_race, [(r, n_drivers, list(cars), B, seed, q_path) for r in rs]):
            sims += sim
            calls += rows
            metas.append(meta)
            log(f"  race {meta['race_order']}: {meta['seconds']:.0f} s")
    sim, calls = pd.DataFrame(sims), pd.DataFrame(calls)
    diff = sim.rl_pos - sim.plan_pos
    by_slot = sim.groupby("car").apply(lambda g: (g.rl_pos - g.plan_pos).mean()).round(3)
    summary = {
        "simulator": {"cars_x_races": int(len(sim)), "mean_plan_position": float(sim.plan_pos.mean()),
                      "mean_rl_position": float(sim.rl_pos.mean()), "mean_rl_minus_plan": float(diff.mean()),
                      "ci95": [float(diff.mean() - 1.96 * diff.std() / np.sqrt(len(diff))),
                               float(diff.mean() + 1.96 * diff.std() / np.sqrt(len(diff)))],
                      "share_rl_better_by_0.25": float((diff < -0.25).mean()),
                      "share_rl_worse_by_0.25": float((diff > 0.25).mean()),
                      "rl_minus_plan_by_grid_slot": {int(k) + 1: float(v) for k, v in by_slot.items()}},
        "replay": summarise(calls, metas),
        "seconds": round(time.time() - t0, 1)}
    summary["replay"].pop("simulator_judged", None)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sim.to_csv(out_dir / "sim.csv", index=False)
    calls.to_csv(out_dir / "calls.csv", index=False)
    (out_dir / "meta.json").write_text(json.dumps(metas, indent=1), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(json.dumps(summary, indent=2))
    return summary
