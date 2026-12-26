"""Replay evaluation of the live strategy engine (step 19).

Every dry test race the simulator runs on (simulator.sim_races) is replayed; for the first n cars on
the grid the engine makes its call at every lap, using only what was known then, and again mid-lap when a
SC / VSC is called (if the car can still reach the pit entry on that lap). The team's real
remaining plan (known only in hindsight) is evaluated alongside in the same simulation, never chosen.

Measures, against what the teams did (tyre stops of the pit table):
  - stop timing: share of team stops preceded by an engine BOX call in the k laps before (recall), share
    of the engine's BOX episodes (first lap of a run of BOX calls) with a team stop within k laps
    (precision); the pre-race plan's stop laps as the baseline;
  - first stop: engine's first BOX lap and the pre-race plan's first stop vs the team's first stop
    (earlier / within 2 laps / later);
  - safety cars: for each SC / VSC period and car, did the engine say BOX in a call made under it (from
    the mid-lap call when it was called), did the team stop;
  - box window: at the call 1 and 5 laps before each team stop, is the stop inside the engine's window
    (first-stop laps as good as the best plan, within 0.1 places and 1 s), and how wide is it;
  - value by the simulator's own judgement: expected finishing position of the engine's call minus that
    of the team's real plan, both from the same simulation (biased towards the engine: it is the model
    the engine optimises against).
"""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "live_eval"
KS = (0, 2, 5)


def _race(args):
    """Worker: all calls for one race. Returns (rows, meta)."""
    r, n_drivers, diag_scales = (*args, ())[:3]
    import warnings
    warnings.filterwarnings("ignore")
    from .. import dataset, racesim, simulator
    from ..config import COMP_CODE
    from ..models import degradation, pitloss
    from .engine import TIE, Engine, can_still_pit, context
    from .feed import ReplayFeed
    from .state import RaceState

    t0 = time.time()
    d = dataset.load()
    ctx = context(d, r)
    s = ctx.s
    code_comp = {v: k for k, v in COMP_CODE.items()}
    rec = simulator.recommend(d, pitloss.build_stops(d), degradation.fit(d.cl[d.cl.race_order < r]), r,
                              ages=simulator.tyre_ages(d, r), stop_cost=ctx.stop_cost,
                              count_penalty={"per_stop": ctx.per_stop})
    comps, stops, _ = racesim.actual_strategies(d, r, s.drivers)
    drivers = [int(x) for x in s.drivers[:n_drivers]]
    team = {}
    for i, n in enumerate(s.drivers):
        ps = [int(p) for p in stops[i] if p >= 0]
        team[int(n)] = (ps, [code_comp[int(c)] for c in comps[i][1:1 + len(ps)]])
    eng, st = Engine(ctx, diag_scales=diag_scales), RaceState()
    rows, n_calls, official = [], 0, {}
    for m in ReplayFeed(d, r):
        before = st.official
        st.update(m)
        if m.kind == "lap":
            official.setdefault(m.data["lap_number"], st.official)     # status when the leader completed the lap
        if m.kind == "lap" and m.data["driver_number"] in drivers:
            due = [m.data["driver_number"]]
            trigger = "lap"
        elif m.kind == "race_control" and st.official in ("SC", "VSC") and st.official != before:
            due = [n for n in drivers if can_still_pit(st, n, m.t)]      # mid-lap: may it box this lap?
            trigger = "status"
        else:
            continue
        for drv in due:
            L = st.cars[drv].laps
            ps, cs = team[drv]
            rest = [(p, c) for p, c in zip(ps, cs) if p > L]
            plan = (tuple(p for p, _ in rest), tuple(c for _, c in rest))
            c = eng.decide(st, drv, extra=[plan])
            n_calls += 1
            if c is None:
                continue
            tm = c["extra"][0] if c["extra"] else None
            rows.append({"race_order": r, "driver_number": drv, "lap": L, "trigger": trigger, "status": c["status"],
                         "position": c["position"], "box": c["call"].startswith("BOX"), "call_pos": c["expected_position"],
                         "box_pos": c["box_now"]["expected_position"] if c["box_now"] else np.nan,
                         "stay_pos": c["stay_out"]["expected_position"] if c["stay_out"] else np.nan,
                         "team_pos": tm["expected_position"] if tm else np.nan,
                         "team_boxes_next": bool(plan[0][:1] == (L + 1,)),
                         "window_lo": c["window"][0] if c["window"] else np.nan,
                         "window_hi": c["window"][1] if c["window"] else np.nan})
            for sc in diag_scales:
                box_ = [o["by_scale"][sc] for o in c["options"] if o["stops"][:1] == [L + 1]]
                stay = [o["by_scale"][sc] for o in c["options"] if o["stops"][:1] != [L + 1]]
                key = lambda x: (round(x[0] / TIE), x[1])
                b, s_ = min(box_, key=key, default=(np.nan, np.nan)), min(stay, key=key, default=(np.nan, np.nan))
                rows[-1].update({f"box_pos_{sc}": b[0], f"box_t_{sc}": b[1], f"stay_pos_{sc}": s_[0], f"stay_t_{sc}": s_[1]})
    periods = []
    run = None
    for lap in sorted(official):
        if official[lap] in ("SC", "VSC"):
            if run and run["kind"] == official[lap] and lap == run["end"] + 1:
                run["end"] = lap
            else:
                run = {"kind": official[lap], "start": lap, "end": lap}
                periods.append(run)
        else:
            run = None
    meta = {"race_order": int(r), "race_laps": int(s.n_laps), "plan_stops": rec["stops"], "plan": rec["recommended"],
            "team_stops": {n: team[n][0] for n in drivers}, "periods": periods,
            "seconds": time.time() - t0, "calls": n_calls}
    return rows, meta


def _episodes(g):
    """Box laps (lap + 1) of the first call of each run of BOX calls."""
    g = g.sort_values("lap", kind="stable")
    start = g.box & ~g.box.shift(1, fill_value=False)
    return (g.lap[start] + 1).tolist()


def summarise(calls, metas):
    """Tables from all calls (DataFrame) and per-race meta."""
    rec_rows, prec_rows, first_rows, sc_rows, win_rows = [], [], [], [], []
    for meta in metas:
        r, n = meta["race_order"], meta["race_laps"]
        for drv, team_stops in meta["team_stops"].items():
            g = calls[(calls.race_order == r) & (calls.driver_number == int(drv))]
            if g.empty:
                continue
            first_call, last_call = g.lap.min(), g.lap.max()
            box_laps = set((g.lap[g.box] + 1).tolist())
            ep = _episodes(g)
            stops = [p for p in team_stops if first_call + 1 <= p <= last_call + 1]
            for p in stops:
                rec_rows.append({**{f"engine_k{k}": any(p - k <= b <= p for b in box_laps) for k in KS},
                                 **{f"plan_k{k}": any(abs(q - p) <= k for q in meta["plan_stops"]) for k in KS}})
            if "window_lo" in g:
                for p in stops:
                    for k in (1, 5):
                        w = g[g.lap == p - k].head(1)                    # the call made at the line, k laps before
                        if len(w):
                            lo, hi = w.window_lo.iloc[0], w.window_hi.iloc[0]
                            win_rows.append({"k": k, "inside": bool(lo <= p <= hi) if pd.notna(lo) else False,
                                             "width": hi - lo + 1 if pd.notna(lo) else np.nan})
            for b in ep:
                prec_rows.append({"who": "engine", **{f"k{k}": any(abs(b - p) <= k for p in team_stops) for k in KS}})
            for q in meta["plan_stops"]:
                prec_rows.append({"who": "plan", **{f"k{k}": any(abs(q - p) <= k for p in team_stops) for k in KS}})
            if team_stops and team_stops[0] >= first_call + 1:
                p1 = team_stops[0]
                before = [b for b in ep if b <= p1]
                e1 = before[0] if before else None
                first_rows.append({"team": p1, "engine": e1, "plan": meta["plan_stops"][0] if meta["plan_stops"] else None})
            for per in meta["periods"]:
                # calls made under this period: from its first lap, or mid-lap when it was called
                in_per = g[(g.lap >= per["start"] - 1) & (g.lap <= per["end"]) & (g.status == per["kind"])]
                if in_per.empty:
                    continue
                sc_rows.append({"kind": per["kind"], "engine_box": bool(in_per.box.any()),
                                "team_stop": any(per["start"] <= p <= per["end"] + 1 for p in team_stops)})

    rec, prec, first = map(pd.DataFrame, (rec_rows, prec_rows, first_rows))
    sc = pd.DataFrame(sc_rows, columns=["kind", "engine_box", "team_stop"]).astype({"engine_box": bool, "team_stop": bool})
    cat = lambda x, p: "never before the team" if x is None or pd.isna(x) else ("within 2 laps" if abs(x - p) <= 2 else ("earlier" if x < p else "later"))
    first_tab = pd.DataFrame({who: first.apply(lambda row: cat(row[who], row.team), axis=1).value_counts(normalize=True)
                              for who in ("engine", "plan")}).fillna(0.0)
    diff = calls.team_pos - calls.call_pos
    out = {
        "races": int(calls.race_order.nunique()), "cars": int(calls.groupby(["race_order", "driver_number"]).ngroups),
        "calls": int(len(calls)), "box_calls_share": float(calls.box.mean()),
        "team_stops": int(len(rec)),
        "stop_recall": {who: {f"k={k}": float(rec[f"{who}_k{k}"].mean()) for k in KS} for who in ("engine", "plan")},
        "box_precision": {who: {f"k={k}": float(prec[prec.who == who][f"k{k}"].mean()) for k in KS} for who in ("engine", "plan")},
        "box_episodes": {"engine": int((prec.who == "engine").sum()), "plan": int((prec.who == "plan").sum())},
        "first_stop": {"n": int(len(first)), "categories": first_tab.round(3).to_dict(),
                       "engine_minus_team_laps_median": float((first.engine - first.team).median()) if first.engine.notna().any() else None,
                       "plan_minus_team_laps_median": float((first.plan - first.team).median())},
        "safety_car": {"periods_x_cars": int(len(sc)),
                       "team_stopped": float(sc.team_stop.mean()) if len(sc) else None,
                       "engine_box": float(sc.engine_box.mean()) if len(sc) else None,
                       "agreement": float((sc.team_stop == sc.engine_box).mean()) if len(sc) else None,
                       "engine_box_when_team_stopped": float(sc[sc.team_stop].engine_box.mean()) if sc.team_stop.any() else None,
                       "engine_box_when_team_stayed": float(sc[~sc.team_stop].engine_box.mean()) if (~sc.team_stop).any() else None},
        "box_window": ({f"k={k}": {"team_stop_inside": float(w.inside.mean()), "median_width_laps": float(w.width.median())}
                        for k, w in pd.DataFrame(win_rows).groupby("k")} if win_rows else None),
        "simulator_judged": {"mean_team_minus_engine_positions": float(diff.mean()),
                             "share_engine_better_by_0.25": float((diff > 0.25).mean()),
                             "share_team_better_by_0.25": float((diff < -0.25).mean()),
                             "disagreement_laps": float((calls.box != calls.team_boxes_next).mean())},
    }
    return out


def run(n_drivers=5, workers=None, races=None, out_dir=OUT_DIR, log=print, diag_scales=()):
    from .. import dataset, simulator
    d = dataset.load()
    rs = [int(r) for r in simulator.sim_races(d).race_order] if races is None else list(races)
    workers = workers or max(1, min(len(rs), (os.cpu_count() or 2) - 2))
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    t0 = time.time()
    log(f"live engine evaluation: {len(rs)} races, first {n_drivers} cars on the grid, {workers} workers")
    rows, metas = [], []
    with ProcessPoolExecutor(workers) as ex:
        for rr, meta in ex.map(_race, [(r, n_drivers, tuple(diag_scales)) for r in rs]):
            rows += rr
            metas.append(meta)
            log(f"  race {meta['race_order']}: {meta['calls']} calls, {meta['seconds']:.0f} s")
    calls = pd.DataFrame(rows)
    summary = summarise(calls, metas)
    summary["seconds"] = round(time.time() - t0, 1)
    summary["seconds_per_call"] = round(sum(m["seconds"] for m in metas) / max(1, sum(m["calls"] for m in metas)), 3)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    calls.to_csv(out_dir / "calls.csv", index=False)
    (out_dir / "meta.json").write_text(json.dumps(metas, indent=1), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(json.dumps(summary, indent=2))
    return summary
