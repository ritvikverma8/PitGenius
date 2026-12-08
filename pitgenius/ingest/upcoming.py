"""Pre-race data for a race that has not been run yet (after Saturday qualifying).

pull()       fetches qualifying, the starting grid, practice and qualifying weather for the next race
             weekend into data/openf1/upcoming/<year>_<meeting>_<circuit>/.
build_rows() turns such a folder (or any past race folder, for an "as if upcoming" check) into one
             races row and the driver rows, with every result column left empty.

Things not known before the race: the lap count (taken from the last race at the circuit unless
given), the track temperature (qualifying-session weather, else the circuit's history) and rain
(assumed dry; the strategy simulator only models dry races).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DATA_RAW
from .clean import as_bool, practice_table, quali_table, rd
from .pull import OpenF1, save_csv, slug, to_frame

UPCOMING_DIR = DATA_RAW / "upcoming"


def _next_meeting(client, year):
    """The first race weekend whose qualifying has finished and whose race has not."""
    status, records = client.get("sessions", year=year)
    if status != 200 or not records:
        raise SystemExit(f"Could not get the {year} session list (status {status}).")
    s = to_frame(records)
    s["end"] = pd.to_datetime(s["date_end"], utc=True, errors="coerce")
    now = pd.Timestamp.now(tz="UTC")
    races = s[(s.session_name == "Race") & (s.end > now)].sort_values("date_start")
    for _, race in races.iterrows():
        q = s[(s.meeting_key == race.meeting_key) & (s.session_name == "Qualifying")]
        if len(q) and q.end.iloc[0] < now:
            return s, race
    raise SystemExit("No race weekend with qualifying done and the race still to come.")


def pull(year=None, meeting_key=None, out_dir=UPCOMING_DIR, delay=2.1):
    """Fetch the pre-race data for the next race weekend (or a given meeting). Always re-fetches,
    because the starting grid can change after penalties."""
    client = OpenF1(delay=delay)
    year = year or pd.Timestamp.now(tz="UTC").year
    if meeting_key is None:
        sess, race = _next_meeting(client, year)
    else:
        status, records = client.get("sessions", year=year)
        sess = to_frame(records)
        race = sess[(sess.meeting_key == meeting_key) & (sess.session_name == "Race")].iloc[0]
    mk = int(race.meeting_key)
    siblings = sess[sess.meeting_key == mk]
    quali = siblings[siblings.session_name == "Qualifying"].iloc[0]
    folder = Path(out_dir) / f"{year}_{mk}_{slug(race.circuit_short_name)}"
    folder.mkdir(parents=True, exist_ok=True)

    def fetch(endpoint, filename, **params):
        status, records = client.get(endpoint, **params)
        if status == 200 and records:
            save_csv(to_frame(records), folder / filename)
        print(f"  {filename}: status {status}, {len(records or [])} rows")

    qk = int(quali.session_key)
    fetch("session_result", "quali_session_result.csv", session_key=qk)
    fetch("drivers", "race_drivers.csv", session_key=qk)
    fetch("weather", "quali_weather.csv", session_key=qk)
    fetch("starting_grid", "grid.csv", meeting_key=mk)
    meta = {"year": int(year), "meeting_key": mk, "circuit_key": int(race.circuit_key),
            "circuit_short_name": race.circuit_short_name, "country_name": race.country_name,
            "race_session_key": int(race.session_key), "race_date_start": race.date_start,
            "quali_session_key": qk, "upcoming": True}
    for name, tag in [("Practice 1", "fp1"), ("Practice 2", "fp2")]:
        p = siblings[siblings.session_name == name]
        if len(p):
            pk = int(p.iloc[0].session_key)
            meta[f"{tag}_session_key"] = pk
            fetch("laps", f"{tag}_laps.csv", session_key=pk)
            fetch("stints", f"{tag}_stints.csv", session_key=pk)
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"Saved {folder}")
    return folder


def build_rows(folder, history_races, race_order, race_laps=None):
    """One races row and the driver rows for the race in `folder`, with no results.

    history_races: the completed races (for the lap count and temperature fallbacks).
    """
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    circ = meta["circuit_key"]
    before = history_races[history_races.circuit_key == circ].sort_values("race_order")
    laps_source = "given" if race_laps is not None else "last race at circuit"
    if race_laps is None:
        if not len(before):
            raise SystemExit(f"{meta['circuit_short_name']} has no earlier race: pass the lap count (--laps).")
        race_laps = int(before.race_laps.iloc[-1])

    weather = rd(folder, "quali_weather.csv")
    if weather is not None and "track_temperature" in weather:
        track_temp, temp_source = float(weather.track_temperature.mean()), "qualifying weather"
    elif len(before) and before.mean_track_temp.notna().any():
        track_temp, temp_source = float(before.mean_track_temp.mean()), "circuit history"
    else:
        track_temp, temp_source = float(history_races.mean_track_temp.mean()), "all-race average"

    race_row = {"year": meta["year"], "circuit_key": circ, "circuit": meta["circuit_short_name"],
                "country": meta["country_name"], "meeting_key": meta["meeting_key"],
                "race_session_key": meta["race_session_key"], "race_date_start": meta["race_date_start"],
                "race_laps": race_laps, "n_sc": 0, "n_vsc": 0, "n_red": 0, "red_flag_race": False,
                "any_rain": False, "mean_track_temp": track_temp, "race_order": race_order}

    # Entrants: everyone in qualifying or on the grid
    q = rd(folder, "quali_session_result.csv")
    g = rd(folder, "grid.csv")
    grid = pd.DataFrame(columns=["driver_number", "grid_position"])
    if g is not None and meta.get("quali_session_key") is not None:
        g = g[g.session_key == meta["quali_session_key"]].copy()
        g["grid_position"] = pd.to_numeric(g.position, errors="coerce")
        grid = g[["driver_number", "grid_position"]].drop_duplicates("driver_number")
    drivers = sorted(set(grid.driver_number) | (set(q.driver_number) if q is not None else set()))
    dr = pd.DataFrame({"driver_number": drivers})
    drv = rd(folder, "race_drivers.csv")
    if drv is not None:
        cols = [c for c in ("driver_number", "name_acronym", "team_name") if c in drv]
        dr = dr.merge(drv[cols].drop_duplicates("driver_number"), on="driver_number", how="left")
    dr = dr.merge(grid, on="driver_number", how="left")
    if q is not None:
        dr = dr.merge(quali_table(q).drop_duplicates("driver_number"), on="driver_number", how="left")
    for tag in ("fp1", "fp2"):
        pt = practice_table(folder, tag)
        if pt is not None:
            dr = dr.merge(pt, on="driver_number", how="left")
    for c in ("quali_position", "fp1_best", "fp1_gap_pct", "fp2_best", "fp2_gap_pct"):
        if c not in dr:
            dr[c] = np.nan

    dr["finish_position"] = np.nan
    dr["laps_completed"] = np.nan
    dr["dnf"] = dr["dns"] = dr["dsq"] = False
    dr["grid_minus_quali"] = dr.grid_position - dr.quali_position
    dr["positions_gained"] = np.nan
    dr["target_eligible"] = False            # no result yet
    dr["dnf_eligible"] = dr.grid_position.notna()
    dr["dnf_lap0"] = False
    for c in ("year", "circuit_key", "circuit", "meeting_key", "race_session_key", "race_order",
              "red_flag_race", "n_sc", "n_vsc"):
        dr[c] = race_row[c]
    dr["dnf"] = as_bool(dr.dnf)
    info = {"race_laps": race_laps, "race_laps_source": laps_source,
            "track_temp_c": round(track_temp, 1), "track_temp_source": temp_source, "n_drivers": len(dr)}
    return race_row, dr, info
