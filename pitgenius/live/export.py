"""Replay export for the website's live view (step 18).

One JSON per race in outputs/replays/: for every lap, the timing screen (running order, gaps, tyres,
stops) and the race status (official and estimated); for the chosen drivers, the strategy engine's
call at every lap and the team's real stops. The website plays it back lap by lap.

Lap L's screen is taken when every running car has completed lap L, or just before the leader
completes lap L + 1 (so lapped cars do not hold it up).
"""
import json
import time
from pathlib import Path

from ..config import COMP_LETTER
from .engine import Engine, can_still_pit, context
from .feed import ReplayFeed
from .state import RaceState, hmm_params

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "replays"
TOP_OPTIONS = 6


def _letter(c):
    return COMP_LETTER.get(c, (c or "?")[0])


def _screen(snap):
    cars = [{"p": r["position"], "n": r["driver_number"], "d": r["driver"], "team": r["team"],
             "gap": r["gap"] if isinstance(r["gap"], (str, type(None))) else round(r["gap"], 1),
             "int": None if r["interval"] is None else round(r["interval"], 1),
             "c": _letter(r["compound"]) if r["compound"] else None,
             "age": None if r["tyre_age"] is None else int(r["tyre_age"]),
             "stops": r["stops"], "used": "".join(_letter(x) for x in r["compounds_used"]),
             "pit": r["in_pit"], "out": r["retired"], "grid": r["grid"]} for r in snap["cars"]]
    probs = snap["estimated_probs"]
    return {"lap": snap["lap"], "official": snap["official_status"], "estimated": snap["estimated_status"],
            "probs": None if probs is None else {k: round(v, 3) for k, v in probs.items()}, "cars": cars}


def _call(c):
    opt = lambda o: None if o is None else {"plan": o["plan"], "pos": round(o["expected_position"], 2),
                                            "margin": round(o["expected_margin_s"], 1)}
    return {"lap": c["lap"], "position": c["position"], "c": _letter(c["compound"]), "age": int(c["tyre_age"]),
            "status": c["status"], "call": c["call"], "plan": c["plan"], "pos": round(c["expected_position"], 2),
            "box": opt(c["box_now"]), "stay": opt(c["stay_out"]), "pace": c["pace_adjustment"],
            "options": [opt(o) for o in c["options"][:TOP_OPTIONS]], "window": c.get("window"),
            "mid": False}


def default_drivers(d, r, n=3):
    dr = d.dr[d.dr.race_order == r].sort_values("grid_position")
    return [int(x) for x in dr.driver_number.head(n)]


def export(d, r, drivers=None, out_dir=OUT_DIR, log=print):
    """Writes outputs/replays/<year>_<circuit>.json and returns its path."""
    t0 = time.time()
    rw = d.races[d.races.race_order == r].iloc[0]
    rid = f"{int(rw.year)}_{str(rw.circuit).lower().replace(' ', '-')}"
    drivers = default_drivers(d, r) if drivers is None else [int(x) for x in drivers]
    eng = Engine(context(d, r)) if drivers else None
    st = RaceState(hmm_params(d, r))
    screens, calls, stops = [], {n: [] for n in drivers}, {n: [] for n in drivers}
    done = 0
    for m in ReplayFeed(d, r):
        # lap `done + 1` is due if the leader is about to complete the lap after it
        if m.kind == "lap" and st.cars and m.data["lap_number"] >= done + 2:
            lead = max(c.laps for c in st.cars.values())
            if lead > done:
                done = lead
                screens.append(_screen(st.snapshot()))
        before = st.official
        st.update(m)
        if m.kind == "race_control" and eng and st.official in ("SC", "VSC") and st.official != before:
            for n in calls:                     # SC / VSC called mid-lap: new calls for the lap the cars are on
                if can_still_pit(st, n, m.t):
                    c = eng.decide(st, n)
                    if c:
                        calls[n].append({**_call(c), "mid": True})
        if m.kind == "lap":
            lead = max(c.laps for c in st.cars.values())
            if lead > done and all(c.laps >= lead or c.retired for c in st.cars.values()):
                done = lead
                screens.append(_screen(st.snapshot()))
            if m.data["driver_number"] in calls:
                c = eng.decide(st, m.data["driver_number"])
                if c:
                    calls[m.data["driver_number"]].append(_call(c))
        elif m.kind == "pit" and m.data["driver_number"] in stops and m.data["tyre_change"]:
            stops[m.data["driver_number"]].append({"lap": m.data["lap_number"], "c": _letter(m.data["compound_after"])})
    last = st.snapshot()
    if not screens or screens[-1]["lap"] != last["lap"]:
        screens.append(_screen(last))
    names = {c.number: c.driver for c in st.cars.values()}
    doc = {"id": rid, "race_order": int(r), "year": int(rw.year), "circuit": str(rw.circuit),
           "race_laps": int(rw.race_laps), "screens": screens,
           "status_history": [{"lap": h["lap"], "official": h["official"], "estimated": h["estimate"],
                               "confirmed": h.get("confirmed")} for h in st.history],
           "drivers": [{"n": n, "d": names.get(n, str(n)), "calls": calls[n], "stops": stops[n]} for n in drivers],
           "result": st.result}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{rid}.json"
    path.write_text(json.dumps(doc, separators=(",", ":"), default=float), encoding="utf-8")
    log(f"{rid}: {len(screens)} laps, calls for {', '.join(names.get(n, str(n)) for n in drivers) or 'nobody'} "
        f"-> {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path} ({path.stat().st_size // 1024} KB, {time.time() - t0:.0f} s)")
    return path
