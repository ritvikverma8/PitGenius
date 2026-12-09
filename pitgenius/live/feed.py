"""Race feed: a time-ordered stream of messages, each released when it would have been known live.

ReplayFeed plays a stored race. A live source (not used: the OpenF1 live tier is paid) would implement
the same interface: iterate over Message objects in time order, and expose `info`.

Messages (kinds and data fields), modelled on OpenF1's live endpoints:
  race_start    race_order, year, circuit, race_laps, grid: [{driver_number, driver, team, grid_position}]
                at the start (first car's lap-1 start time)
  lap           driver_number, lap_number, lap_duration (s or None), compound, tyre_age, stint_number,
                is_pit_in_lap, is_pit_out_lap; when the car crosses the line at the end of that lap
  pit           driver_number, lap_number (the in-lap), lane_duration, stop_duration, compound_after,
                tyre_change (False for drive-throughs, e.g. the safety car led through the pit lane);
                when the car leaves the pit lane
  race_control  event (SC_DEPLOYED, SC_ENDING, VSC_DEPLOYED, VSC_ENDING, RED_FLAG, RESTART), lap
  retirement    driver_number, laps_completed; when the car fails to complete its next lap
  result        classification: [{driver_number, driver, position (None if not classified), dnf}]
                last of all; for evaluation only

Fixes for replay fidelity: OpenF1 sometimes labels the in-lap with the stint that starts after the
stop, which would reveal the new tyre a lap early; lap messages show the tyre actually on the car.
"""
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ORDER = {"race_start": 0, "race_control": 1, "lap": 2, "pit": 3, "retirement": 4, "result": 5}
EVENT_NAMES = {"SC": ("SC_DEPLOYED", "SC_ENDING"), "VSC": ("VSC_DEPLOYED", "VSC_ENDING"), "RED": ("RED_FLAG", "RESTART")}


@dataclass(frozen=True)
class Message:
    t: pd.Timestamp
    kind: str
    data: dict = field(default_factory=dict)


class Feed:
    """Interface: iterate Messages in time order; `info` describes the race."""
    info: dict

    def __iter__(self):
        raise NotImplementedError


def _clean(v):
    """Plain Python value for a message (no numpy types, NaN -> None)."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def find_race(d, race):
    """race_order from an int or a name like '2026_yas-marina-circuit' (prediction file stem)."""
    if isinstance(race, (int, np.integer)) or str(race).isdigit():
        return int(race)
    year, _, slug = str(race).partition("_")
    m = d.races[(d.races.year == int(year)) & (d.races.circuit.str.lower().str.replace(" ", "-") == slug)]
    if m.empty:
        raise SystemExit(f"No race {race!r}. Use a race_order or a name like 2026_yas-marina-circuit.")
    return int(m.race_order.iloc[0])


class ReplayFeed(Feed):
    """Plays race `race_order` from the stored data in d. speed: None = as fast as possible,
    else seconds of race per second of wall time (e.g. 60)."""

    def __init__(self, d, race_order, speed=None):
        self.speed = speed
        rw = d.races[d.races.race_order == race_order].iloc[0]
        self.info = {"race_order": int(race_order), "year": int(rw.year), "circuit": rw.circuit,
                     "race_laps": int(rw.race_laps), "race_session_key": int(rw.race_session_key)}
        self.messages = self._build(d, rw)

    def __iter__(self):
        prev = None
        for m in self.messages:
            if self.speed and prev is not None:
                time.sleep(max((m.t - prev).total_seconds(), 0) / self.speed)
            prev = m.t
            yield m

    # ------------------------------------------------------------------ building the message list
    def _build(self, d, rw):
        rk = rw.race_session_key
        L = d.laps[d.laps.race_session_key == rk].sort_values(["driver_number", "lap_number"]).copy()
        L["t0"] = pd.to_datetime(L.date_start, utc=True, format="ISO8601")
        nxt = L.groupby("driver_number").t0.shift(-1)
        dur = pd.to_timedelta(L.lap_duration, unit="s")
        L["t_end"] = nxt.where(nxt.notna(), L.t0 + dur)          # crossing the line at the end of the lap
        L = L.dropna(subset=["t_end"])
        # tyre actually on the car on the in-lap (OpenF1 may label it with the next stint)
        prev = L.groupby("driver_number")[["compound", "tyre_age", "stint_number"]].shift(1)
        relabel = L.is_pit_in_lap & prev.compound.notna() & (prev.stint_number != L.stint_number)
        L.loc[relabel, "compound"] = prev.loc[relabel, "compound"]
        L.loc[relabel, "tyre_age"] = prev.loc[relabel, "tyre_age"] + 1
        L.loc[relabel, "stint_number"] = prev.loc[relabel, "stint_number"]

        dr = d.dr[d.dr.race_session_key == rk]
        names = dr.set_index("driver_number")
        out = []
        start = L.t0.min()
        grid = [{"driver_number": int(x.driver_number), "driver": x.name_acronym, "team": x.team,
                 "grid_position": _clean(x.grid_position)} for x in dr.sort_values("grid_position").itertuples()]
        out.append(Message(start, "race_start", {**self.info, "grid": grid}))

        for x in L.itertuples():
            out.append(Message(x.t_end, "lap", {
                "driver_number": int(x.driver_number), "lap_number": int(x.lap_number),
                "lap_duration": _clean(x.lap_duration), "compound": _clean(x.compound),
                "tyre_age": _clean(x.tyre_age), "stint_number": _clean(x.stint_number),
                "is_pit_in_lap": bool(x.is_pit_in_lap), "is_pit_out_lap": bool(x.is_pit_out_lap)}))

        t_end = L.set_index(["driver_number", "lap_number"]).t_end
        comp_next = L.set_index(["driver_number", "lap_number"]).compound
        P = d.pits[(d.pits.race_session_key == rk) & (d.pits.lap_status != "RED")]
        for x in P.itertuples():
            key = (x.driver_number, x.lap_number)
            if key not in t_end.index:
                continue
            lane = 0.0 if pd.isna(x.lane_duration) else float(x.lane_duration)
            after = comp_next.get((x.driver_number, x.lap_number + 1))
            out.append(Message(t_end[key] + pd.Timedelta(seconds=min(lane, 60.0)), "pit", {
                "driver_number": int(x.driver_number), "lap_number": int(x.lap_number),
                "lane_duration": _clean(x.lane_duration), "stop_duration": _clean(x.stop_duration),
                "compound_after": _clean(after) if bool(x.tyre_stop) else None, "tyre_change": bool(x.tyre_stop)}))

        E = d.events[d.events.race_session_key == rk]
        for x in E.itertuples():
            on, off = EVENT_NAMES.get(x.kind, (x.kind, x.kind + "_END"))
            for t, ev, lap in ((x.t_start, on, x.lap_start), (x.t_end, off, x.lap_end)):
                if pd.notna(t):
                    out.append(Message(pd.Timestamp(t), "race_control", {"event": ev, "lap": _clean(lap)}))

        typical = L.lap_duration.median()
        last_lap = L.groupby("driver_number").lap_number.max()
        for x in dr[dr.dnf].itertuples():
            n = int(last_lap.get(x.driver_number, 0))
            t = t_end.get((x.driver_number, n), start) if n else start + pd.Timedelta(seconds=typical)
            out.append(Message(t + pd.Timedelta(seconds=typical), "retirement",
                               {"driver_number": int(x.driver_number), "laps_completed": n}))

        classification = [{"driver_number": int(x.driver_number), "driver": x.name_acronym,
                           "position": _clean(x.finish_position), "dnf": bool(x.dnf)}
                          for x in dr.sort_values("finish_position").itertuples()]
        out.append(Message(max(m.t for m in out) + pd.Timedelta(seconds=1), "result", {"classification": classification}))
        return sorted(out, key=lambda m: (m.t, ORDER[m.kind]))


def ticker(feed, out=print):
    """Readable race ticker from any feed: lap counter, race control, pit stops, retirements."""
    leader_lap = 0
    for m in feed:
        k, x = m.kind, m.data
        clock = m.t.strftime("%H:%M:%S")
        if k == "race_start":
            out(f"{clock}  {x['year']} {x['circuit']}: {x['race_laps']} laps, {len(x['grid'])} cars")
        elif k == "lap" and x["lap_number"] > leader_lap:
            leader_lap = x["lap_number"]
            out(f"{clock}  Lap {leader_lap}/{feed.info['race_laps']} completed by car {x['driver_number']}")
        elif k == "race_control":
            out(f"{clock}  RACE CONTROL: {x['event']}")
        elif k == "pit":
            what = f"to {x['compound_after']}" if x["tyre_change"] else "drive-through, no tyre change"
            out(f"{clock}  PIT car {x['driver_number']} lap {x['lap_number']} ({what})")
        elif k == "retirement":
            out(f"{clock}  RETIRED car {x['driver_number']} after {x['laps_completed']} laps")
        elif k == "result":
            top = ", ".join(f"{c['position']}. {c['driver']}" for c in x["classification"][:3])
            out(f"{clock}  CHEQUERED FLAG: {top}")
