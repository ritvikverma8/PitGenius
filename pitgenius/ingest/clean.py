"""
PitGenius - cleaning step: raw OpenF1 CSVs -> model-ready tables
================================================================

Reads the folders written by pitgenius_openf1_pull.py and writes five tables.
No network needed.

Usage (from the project folder):
    python -m pitgenius clean                         # data/openf1 -> data/clean
    python -m pitgenius clean --raw data/openf1 --out data/clean

Tables written to data/clean/
    races.csv         one row per race: laps, SC/VSC/red-flag counts, weather, DNF counts
    driver_race.csv   one row per driver per race: grid, quali, practice, result, DNF flags
                      (this is the Model 0 and DNF-model table)
    laps_clean.csv    one row per lap with status flags, stint, compound, tyre age, weather
    pit_stops.csv     one row per real pit stop (red-flag waits removed)
    events.csv        safety car, VSC and red-flag periods with start and end times

Rules (all documented here so they can be challenged)
- Red flag: SessionStatus "SESSION ABORTED" until the next "SESSION STARTED".
  A red flag before the start (delayed start) is not an event; it is recorded
  as delayed_start_min on races.csv.
- Safety car: "SAFETY CAR DEPLOYED" until "SAFETY CAR IN THIS LAP". VSC:
  "VSC DEPLOYED" or "VIRTUAL SAFETY CAR DEPLOYED" until "... ENDING".
  A period with no end message is closed by the next red flag, by a safety car
  (VSC turned into SC), or at the end of the race. ended_by says which.
- A lap is flagged by the event it overlaps in TIME (lap start to lap start +
  lap_duration). The lap that starts after a SC or red-flag period ends is a
  restart lap. Laps with no start time have status UNKNOWN.
- Pit stop: a pit row with lane_duration under 100 s. Longer ones are
  red-flag waits and are dropped. In-lap = the pit row's lap, out-lap = the
  next lap (or is_pit_out_lap from the API).
- Tyre age (tyre_age) = laps already run on that set when the lap STARTS:
  tyre_age_at_start + (lap_number - stint lap_start). Stint boundaries use only
  lap_start (lap_end is unreliable around red flags). This convention was NOT
  matched against FastF1's TyreLife; the models only need it to be consistent.
- clean_lap = has a time, not lap 1, not in/out lap, GREEN status, not a
  restart lap, dry, and not slower than OUTLIER_FACTOR x the driver's median
  clean lap in that race. Track-limit deleted laps cannot be detected
  (OpenF1 has no deleted flag).
- Races with lap_gap_share above 0.05 get race_laps_incomplete = True on
  every lap. Filter on it before fitting lap-level models.
"""

import argparse

from pitgenius.config import DATA_CLEAN, DATA_RAW
import json
from pathlib import Path

import numpy as np
import pandas as pd

RED_LANE_SECONDS = 100
OUTLIER_FACTOR = 1.10
EVENT_COLS = ["kind", "t_start", "t_end", "ended_by", "lap_start", "lap_end"]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def rd(d, name):
    p = d / name
    if p.exists() and p.stat().st_size > 0:
        return pd.read_csv(p)
    return None


def to_dt(series):
    try:
        return pd.to_datetime(series, utc=True, format="ISO8601")
    except (ValueError, TypeError):
        return pd.to_datetime(series, utc=True, format="mixed", errors="coerce")


def utc(ts):
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def as_bool(s):
    return s.fillna(False).astype(bool)


def parse_list(v):
    if isinstance(v, list):
        return v
    if isinstance(v, str):
        try:
            x = json.loads(v)
            return x if isinstance(x, list) else None
        except ValueError:
            return None
    return None


# --------------------------------------------------------------------------
# events: safety car, VSC, red flag
# --------------------------------------------------------------------------
def build_events(rc, race_start):
    if rc is None:
        return pd.DataFrame(columns=EVENT_COLS), None
    rc = rc.copy()
    rc["t"] = to_dt(rc["date"])
    rc = rc[rc["t"] >= race_start].sort_values("t")
    events, open_ = [], {}

    def start(kind, t, lap):
        open_.setdefault(kind, {"kind": kind, "t_start": t, "lap_start": lap})

    def close(kind, t, how, lap):
        o = open_.pop(kind, None)
        if o:
            events.append({**o, "t_end": t, "ended_by": how, "lap_end": lap})

    first_start = None
    for _, r in rc.iterrows():
        msg = str(r["message"]).upper()
        cat = str(r["category"])
        t, lap = r["t"], r["lap_number"]
        if cat == "SafetyCar":
            is_vsc = "VSC" in msg or "VIRTUAL" in msg
            if "DEPLOYED" in msg:
                if is_vsc:
                    start("VSC", t, lap)
                else:
                    close("VSC", t, "converted_to_sc", lap)
                    start("SC", t, lap)
            elif "IN THIS LAP" in msg and not is_vsc:
                close("SC", t, "message", lap)
            elif "ENDING" in msg and is_vsc:
                close("VSC", t, "message", lap)
        elif cat == "SessionStatus":
            if "SESSION ABORTED" in msg:
                close("SC", t, "red_flag", lap)
                close("VSC", t, "red_flag", lap)
                start("RED", t, lap)
            elif "SESSION STARTED" in msg:
                if first_start is None:
                    first_start = t
                close("RED", t, "restart", lap)
    if len(rc):
        last_t, last_lap = rc["t"].max(), rc["lap_number"].dropna().max() if rc["lap_number"].notna().any() else np.nan
        for k in list(open_):
            close(k, last_t, "end_of_race", last_lap)
    ev = pd.DataFrame(events, columns=EVENT_COLS)
    return ev, first_start


# --------------------------------------------------------------------------
# laps
# --------------------------------------------------------------------------
def clean_laps(laps, stints, pit, weather, events, race_laps, results_laps_missing=False):
    laps = laps.copy()
    laps["driver_number"] = laps["driver_number"].astype(int)
    laps["lap_number"] = laps["lap_number"].astype(int)
    laps = laps.sort_values(["driver_number", "lap_number"]).reset_index(drop=True)

    laps["t0"] = to_dt(laps["date_start"])
    nxt = laps.groupby("driver_number")["t0"].shift(-1)
    laps["t1"] = (laps["t0"] + pd.to_timedelta(laps["lap_duration"], unit="s")).fillna(nxt)

    # status from events (priority RED > SC > VSC)
    laps["status"] = np.where(laps["t0"].isna(), "UNKNOWN", "GREEN")
    laps["is_restart_lap"] = False
    rank = {"RED": 3, "SC": 2, "VSC": 1}
    cur = pd.Series(0, index=laps.index)
    for _, e in events.iterrows():
        overlap = (laps["t0"] < e["t_end"]) & (laps["t1"] > e["t_start"])
        r = rank[e["kind"]]
        upd = overlap & (cur < r)
        laps.loc[upd, "status"] = e["kind"]
        cur[upd] = r
        if e["kind"] in ("SC", "RED") and e["ended_by"] in ("message", "restart"):
            after = laps[laps["t0"] >= e["t_end"]]
            if len(after):
                idx = after.groupby("driver_number")["t0"].idxmin()
                laps.loc[idx.values, "is_restart_lap"] = True

    # pit in / out laps
    if pit is not None and len(pit):
        real = pit[pit["lane_duration"] < RED_LANE_SECONDS]
        in_keys = set(zip(real["driver_number"].astype(int), real["lap_number"].astype(int)))
    else:
        in_keys = set()
    out_keys = {(d, l + 1) for d, l in in_keys}
    keys = list(zip(laps["driver_number"], laps["lap_number"]))
    laps["is_pit_in_lap"] = [k in in_keys for k in keys]
    api_out = as_bool(laps["is_pit_out_lap"]) if "is_pit_out_lap" in laps else False
    laps["is_pit_out_lap"] = api_out | pd.Series([k in out_keys for k in keys], index=laps.index)

    # stint, compound, tyre age (boundaries from lap_start only)
    laps["stint_number"], laps["compound"], laps["tyre_age"] = np.nan, None, np.nan
    if stints is not None and len(stints):
        s = stints.dropna(subset=["lap_start"]).copy()
        s["lap_start"] = s["lap_start"].astype(int)
        s["driver_number"] = s["driver_number"].astype(int)
        s = s.sort_values(["lap_start", "stint_number"])[
            ["driver_number", "lap_start", "stint_number", "compound", "tyre_age_at_start"]]
        left = laps[["driver_number", "lap_number"]].reset_index().sort_values("lap_number")
        m = pd.merge_asof(left, s, left_on="lap_number", right_on="lap_start",
                          by="driver_number", direction="backward").set_index("index").sort_index()
        laps["stint_number"] = m["stint_number"]
        laps["compound"] = m["compound"]
        laps["tyre_age"] = m["tyre_age_at_start"] + (laps["lap_number"] - m["lap_start"])

    # weather at lap start
    laps["air_temp"], laps["track_temp"], laps["rainfall"] = np.nan, np.nan, np.nan
    if weather is not None and len(weather):
        w = weather.copy()
        w["t"] = to_dt(w["date"]).dt.tz_convert(None)
        w = w.sort_values("t").reset_index(drop=True)
        wt = w["t"].to_numpy(dtype="datetime64[ns]")
        t0 = laps["t0"].dt.tz_convert(None)
        ok = t0.notna().to_numpy()
        idx = np.zeros(len(laps), dtype=int)
        idx[ok] = np.clip(np.searchsorted(wt, t0[ok].to_numpy(dtype="datetime64[ns]"),
                                          side="right") - 1, 0, len(w) - 1)
        for src, dst in (("air_temperature", "air_temp"), ("track_temperature", "track_temp"),
                         ("rainfall", "rainfall")):
            if src in w:
                vals = w[src].to_numpy()[idx].astype(float)
                vals[~ok] = np.nan
                laps[dst] = vals
    laps["is_wet"] = laps["rainfall"].fillna(0) > 0

    # clean lap
    base = (laps["lap_duration"].notna() & (laps["lap_number"] > 1)
            & ~laps["is_pit_in_lap"] & ~laps["is_pit_out_lap"]
            & (laps["status"] == "GREEN") & ~laps["is_restart_lap"] & ~laps["is_wet"])
    med = laps["lap_duration"].where(base).groupby(laps["driver_number"]).transform("median")
    laps["is_outlier"] = base & (laps["lap_duration"] > OUTLIER_FACTOR * med)
    laps["clean_lap"] = base & ~laps["is_outlier"]

    mx = laps.groupby("driver_number")["lap_number"].max().sum()
    gap = round(1 - len(laps) / mx, 3) if mx else np.nan
    laps["race_laps"] = race_laps
    laps["laps_remaining"] = race_laps - laps["lap_number"]
    laps["race_laps_incomplete"] = bool(gap > 0.05) if gap == gap else False
    return laps, gap


# --------------------------------------------------------------------------
# pit stops
# --------------------------------------------------------------------------
def build_pits(pit, laps):
    if pit is None or not len(pit) or laps is None:
        return pd.DataFrame()
    p = pit[pit["lane_duration"] < RED_LANE_SECONDS].copy()
    p["driver_number"] = p["driver_number"].astype(int)
    p["lap_number"] = p["lap_number"].astype(int)
    key = laps.set_index(["driver_number", "lap_number"])
    k_in = list(zip(p["driver_number"], p["lap_number"]))
    k_out = list(zip(p["driver_number"], p["lap_number"] + 1))

    def look(keys, col):
        return [key[col].get(k, np.nan) if k in key.index else np.nan for k in keys]

    p["lap_status"] = look(k_in, "status")
    p["compound_before"] = look(k_in, "compound")
    p["compound_after"] = look(k_out, "compound")
    p["tyre_age_at_stop"] = look(k_in, "tyre_age")
    p["green_flag_stop"] = p["lap_status"] == "GREEN"
    p["stop_number"] = p.sort_values("lap_number").groupby("driver_number").cumcount() + 1
    return p


# --------------------------------------------------------------------------
# driver_race table (Model 0 and DNF)
# --------------------------------------------------------------------------
def quali_table(q):
    q = q.copy()
    dur = q["duration"].map(parse_list) if "duration" in q else pd.Series([None] * len(q))
    for i in range(3):
        q[f"q{i + 1}"] = dur.map(lambda L, i=i: L[i] if L and len(L) > i and L[i] is not None else np.nan)
    q["quali_position"] = pd.to_numeric(q["position"], errors="coerce")
    times = q[["q1", "q2", "q3"]].apply(pd.to_numeric, errors="coerce")
    q["quali_best"] = times.min(axis=1)
    q["quali_stage"] = times.notna().sum(axis=1)
    pole = q["quali_best"].min()
    q["quali_gap_pct"] = (q["quali_best"] / pole - 1) * 100
    return q[["driver_number", "quali_position", "q1", "q2", "q3", "quali_best",
              "quali_stage", "quali_gap_pct"]]


def practice_table(d, tag):
    L = rd(d, f"{tag}_laps.csv")
    if L is None:
        return None
    L = L[L["lap_duration"].notna()]
    if "is_pit_out_lap" in L:
        L = L[~as_bool(L["is_pit_out_lap"])]
    if not len(L):
        return None
    best = L.groupby("driver_number")["lap_duration"].min()
    out = pd.DataFrame({f"{tag}_best": best, f"{tag}_gap_pct": (best / best.min() - 1) * 100})
    return out.reset_index()


def build_driver_race(d, meta, race_row):
    res = rd(d, "race_session_result.csv")
    if res is None:
        return pd.DataFrame()
    dr = res.copy()
    dr["finish_position"] = pd.to_numeric(dr["position"], errors="coerce")
    dr = dr.rename(columns={"number_of_laps": "laps_completed"})
    for c in ("dnf", "dns", "dsq"):
        dr[c] = as_bool(dr[c]) if c in dr else False
    dr = dr[["driver_number", "finish_position", "laps_completed", "dnf", "dns", "dsq"]]

    drv = rd(d, "race_drivers.csv")
    if drv is not None:
        cols = [c for c in ("driver_number", "name_acronym", "team_name") if c in drv]
        dr = dr.merge(drv[cols].drop_duplicates("driver_number"), on="driver_number", how="left")

    g = rd(d, "grid.csv")
    if g is not None and meta.get("quali_session_key") is not None:
        g = g[g["session_key"] == meta["quali_session_key"]].copy()
        g["grid_position"] = pd.to_numeric(g["position"], errors="coerce")
        dr = dr.merge(g[["driver_number", "grid_position"]].drop_duplicates("driver_number"),
                      on="driver_number", how="left")
    else:
        dr["grid_position"] = np.nan

    q = rd(d, "quali_session_result.csv")
    if q is not None:
        dr = dr.merge(quali_table(q).drop_duplicates("driver_number"), on="driver_number", how="left")
    for tag in ("fp1", "fp2"):
        pt = practice_table(d, tag)
        if pt is not None:
            dr = dr.merge(pt, on="driver_number", how="left")
    for c in ("quali_position", "fp1_best", "fp2_best"):
        if c not in dr:
            dr[c] = np.nan

    dr["grid_minus_quali"] = dr["grid_position"] - dr["quali_position"]
    dr["positions_gained"] = dr["grid_position"] - dr["finish_position"]
    dr["target_eligible"] = (~dr["dnf"] & ~dr["dns"] & ~dr["dsq"]
                             & dr["finish_position"].notna() & dr["grid_position"].notna())
    dr["dnf_eligible"] = ~dr["dns"] & ~dr["dsq"]
    dr["dnf_lap0"] = dr["dnf"] & (dr["laps_completed"].fillna(0) == 0)
    for c in ("year", "circuit_key", "circuit", "meeting_key", "race_session_key",
              "race_order", "red_flag_race", "n_sc", "n_vsc"):
        dr[c] = race_row[c]
    return dr


# --------------------------------------------------------------------------
def process_race(d, meta):
    race_start = utc(meta["race_date_start"])
    rc = rd(d, "race_race_control.csv")
    events, first_start = build_events(rc, race_start)
    res = rd(d, "race_session_result.csv")
    laps_raw = rd(d, "race_laps.csv")
    pit = rd(d, "race_pit.csv")
    weather = rd(d, "race_weather.csv")
    stints = rd(d, "race_stints.csv")

    race_laps = (int(res["number_of_laps"].max()) if res is not None and "number_of_laps" in res
                 else (int(laps_raw["lap_number"].max()) if laps_raw is not None else np.nan))

    laps, gap = (None, np.nan)
    if laps_raw is not None:
        laps, gap = clean_laps(laps_raw, stints, pit, weather, events, race_laps)
    pits = build_pits(pit, laps)

    red = events[events["kind"] == "RED"]
    row = {
        "year": meta["year"], "circuit_key": meta["circuit_key"],
        "circuit": meta["circuit_short_name"], "country": meta["country_name"],
        "meeting_key": meta["meeting_key"], "race_session_key": meta["race_session_key"],
        "race_date_start": meta["race_date_start"],
        "n_entries": 0 if res is None else len(res), "race_laps": race_laps,
        "n_sc": int((events["kind"] == "SC").sum()), "n_vsc": int((events["kind"] == "VSC").sum()),
        "n_red": len(red),
        "red_flag_race": len(red) > 0,
        "red_minutes": round(float((red["t_end"] - red["t_start"]).dt.total_seconds().sum() / 60), 1) if len(red) else 0.0,
        "delayed_start_min": (round((first_start - race_start).total_seconds() / 60, 1)
                              if first_start is not None else np.nan),
        "lap_gap_share": gap,
        "any_rain": bool(weather is not None and "rainfall" in weather and (weather["rainfall"] > 0).any()),
        "mean_air_temp": float(weather["air_temperature"].mean()) if weather is not None and "air_temperature" in weather else np.nan,
        "mean_track_temp": float(weather["track_temperature"].mean()) if weather is not None and "track_temperature" in weather else np.nan,
    }
    if res is not None:
        for c in ("dnf", "dns", "dsq"):
            row[f"n_{c}"] = int(as_bool(res[c]).sum()) if c in res else 0
    row["race_order"] = np.nan  # filled after all races are known
    ev = events.copy()
    for k in ("year", "circuit_key", "race_session_key"):
        ev[k] = meta[k] if k in meta else row[k]
    return row, events, ev, laps, pits, d, meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(DATA_RAW))
    ap.add_argument("--out", default=str(DATA_CLEAN))
    args = ap.parse_args(argv)
    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    results = []
    for d in sorted(p for p in raw.iterdir() if p.is_dir() and (p / "meta.json").exists()):
        meta = json.loads((d / "meta.json").read_text())
        results.append(process_race(d, meta))
    if not results:
        raise SystemExit("No race folders found. Run pitgenius_openf1_pull.py first.")

    races = pd.DataFrame([r[0] for r in results])
    races["race_order"] = races["race_date_start"].map(utc).rank(method="first").astype(int)
    order = dict(zip(races["race_session_key"], races["race_order"]))

    dr_parts, lap_parts, pit_parts, ev_parts = [], [], [], []
    for (row, events, ev, laps, pits, d, meta) in results:
        row["race_order"] = order[row["race_session_key"]]
        dr = build_driver_race(d, meta, row)
        if len(dr):
            dr_parts.append(dr)
        if laps is not None:
            laps = laps.copy()
            for k in ("year", "circuit_key", "race_session_key"):
                laps[k] = row[k]
            laps["race_order"] = row["race_order"]
            lap_parts.append(laps.drop(columns=["t1"]))
        if len(pits):
            pits = pits.copy()
            for k in ("year", "circuit_key", "race_session_key"):
                pits[k] = row[k]
            pit_parts.append(pits)
        if len(ev):
            ev_parts.append(ev)

    driver_race = pd.concat(dr_parts, ignore_index=True)
    laps_all = pd.concat(lap_parts, ignore_index=True)
    pits_all = pd.concat(pit_parts, ignore_index=True) if pit_parts else pd.DataFrame()
    ev_all = pd.concat(ev_parts, ignore_index=True) if ev_parts else pd.DataFrame(columns=EVENT_COLS)

    races.to_csv(out / "races.csv", index=False)
    driver_race.to_csv(out / "driver_race.csv", index=False)
    laps_all.to_csv(out / "laps_clean.csv", index=False)
    pits_all.to_csv(out / "pit_stops.csv", index=False)
    ev_all.to_csv(out / "events.csv", index=False)

    # ---- report ----
    print(f"\nRaces: {len(races)} | driver-race rows: {len(driver_race)} | laps: {len(laps_all)} "
          f"| pit stops: {len(pits_all)} | events: {len(ev_all)}")
    print("\nPer season:")
    g = laps_all.groupby("year").agg(laps=("lap_number", "size"), clean=("clean_lap", "mean"))
    g["clean"] = g["clean"].round(3)
    d2 = driver_race.groupby("year").agg(rows=("driver_number", "size"),
                                         target_rows=("target_eligible", "sum"),
                                         dnf=("dnf", "sum"), dnf_eligible=("dnf_eligible", "sum"))
    d2["dnf_rate"] = (d2["dnf"] / d2["dnf_eligible"]).round(3)
    e2 = ev_all.groupby(["year", "kind"]).size().unstack(fill_value=0) if len(ev_all) else pd.DataFrame()
    print(g.join(d2).join(e2).to_string())
    print("\nEvent endings:", ev_all["ended_by"].value_counts().to_dict() if len(ev_all) else {})
    rc = laps_all.groupby("race_session_key")["clean_lap"].mean()
    low = races.set_index("race_session_key").join(rc.rename("clean_share"))
    low = low[(low["clean_share"] < 0.5)]
    if len(low):
        print("\nRaces with under 50% clean laps (check these):")
        print(low[["year", "circuit", "clean_share", "red_flag_race", "n_sc", "n_vsc", "any_rain"]].round(2).to_string())
    unk = (laps_all["status"] == "UNKNOWN").sum()
    print(f"\nLaps with unknown status (no start time): {unk}")
    print(f"Delayed starts (over 15 min): {races[races['delayed_start_min'] > 15][['year','circuit','delayed_start_min']].values.tolist()}")
    print(f"Saved tables to {out}")


if __name__ == "__main__":
    main()