"""Loads the cleaned tables and builds every pre-race feature.

All history features for race r use only races with race_order < r (walk-forward).
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .common import decay
from .config import COMP_CODE, DATA_CLEAN, HL_FORM, SLICKS, STREET, TEAM_ALIAS, TEST_START

LAP_COLUMNS = [
    "race_session_key", "driver_number", "lap_number", "lap_duration", "status", "is_restart_lap",
    "is_pit_in_lap", "is_pit_out_lap", "stint_number", "compound", "tyre_age", "air_temp", "track_temp",
    "clean_lap", "race_laps", "race_laps_incomplete", "year", "circuit_key", "race_order", "date_start"]


@dataclass
class Data:
    races: pd.DataFrame          # one row per race
    dr: pd.DataFrame             # one row per driver per race (Model 0 table)
    laps: pd.DataFrame           # one row per lap
    pits: pd.DataFrame           # one row per pit stop
    events: pd.DataFrame         # SC / VSC / red-flag periods
    cl: pd.DataFrame = None      # clean, dry, slick laps (Models 1-2 training set)
    test_orders: list = field(default_factory=list)
    wet_races: set = field(default_factory=set)
    red_races: set = field(default_factory=set)

    @property
    def circ_name(self):
        return self.races.drop_duplicates("circuit_key").set_index("circuit_key").circuit

    @property
    def race_laps_of(self):
        return self.races.set_index("race_order").race_laps

    @property
    def year_of(self):
        return self.races.set_index("race_order").year


def _read(path: Path, **kw):
    """Read a table, preferring its Parquet copy (see store.py) when it is at least as new as the CSV."""
    pq = path.with_suffix(".parquet")
    if pq.exists() and pq.stat().st_mtime >= path.stat().st_mtime:
        df = pd.read_parquet(pq)
        obj = df.select_dtypes("object").columns            # Parquet returns None where CSV gives NaN
        df[obj] = df[obj].where(df[obj].notna(), np.nan)
        return df[[c for c in df.columns if c in kw["usecols"]]] if "usecols" in kw else df
    return pd.read_csv(path, **kw)


def _tyre_stops(pits, laps):
    """True for pit entries where the tyres were changed. False for red-flag entries and for
    drive-throughs: the safety car led through the pit lane (e.g. Montreal 2025 laps 66-69) or a
    drive-through penalty. A drive-through has the same compound and a still-rising tyre age on both
    sides of the pit lap (OpenF1 starts the new stint on the in-lap or the out-lap, so both are checked);
    entries whose neighbouring laps are missing count as stops."""
    idx = laps.set_index(["race_session_key", "driver_number", "lap_number"])
    key = lambda dl: list(zip(pits.race_session_key, pits.driver_number, pits.lap_number + dl))
    a = {dl: idx.tyre_age.reindex(key(dl)).to_numpy() for dl in (-1, 0, 1)}
    c = {dl: idx.compound.reindex(key(dl)).to_numpy() for dl in (-1, 0, 1)}
    changed = lambda x, y: (a[y] < a[x]) | (c[y] != c[x])
    known = ~np.isnan(a[-1]) & ~np.isnan(a[0]) & ~np.isnan(a[1])
    drive_through = known & ~changed(-1, 0) & ~changed(0, 1)
    return (pits.lap_status != "RED").to_numpy() & ~drive_through


def load(clean_dir: Path = DATA_CLEAN, last_race: int | None = None, upcoming=None) -> Data:
    """Load the cleaned tables and add the derived columns every model needs.

    last_race: keep only races with race_order <= last_race (run everything "as of" that race).
    upcoming:  (race_row, driver_rows) of a race not yet run (see ingest/upcoming.py); appended with
               empty results so the walk-forward models can predict it.
    """
    races = _read(clean_dir / "races.csv").sort_values("race_order").reset_index(drop=True)
    dr = _read(clean_dir / "driver_race.csv")
    laps = _read(clean_dir / "laps_clean.csv", low_memory=False, usecols=LAP_COLUMNS)
    pits = _read(clean_dir / "pit_stops.csv")
    events = _read(clean_dir / "events.csv")
    if last_race is not None:
        races = races[races.race_order <= last_race].reset_index(drop=True)
        keep = set(races.race_session_key)
        dr = dr[dr.race_session_key.isin(keep)].reset_index(drop=True)
        laps = laps[laps.race_session_key.isin(keep)].reset_index(drop=True)
        pits = pits[pits.race_session_key.isin(keep)].reset_index(drop=True)
        events = events[events.race_session_key.isin(keep)].reset_index(drop=True)
    if upcoming is not None:
        race_row, rows = upcoming
        races = pd.concat([races, pd.DataFrame([race_row])], ignore_index=True)
        dr = pd.concat([dr, rows[[c for c in dr.columns if c in rows.columns]]], ignore_index=True)
        for c in ("target_eligible", "dnf_eligible", "dnf", "dns", "dsq", "dnf_lap0", "red_flag_race"):
            dr[c] = dr[c].astype(bool)
        races["red_flag_race"] = races.red_flag_race.astype(bool)

    order_of = races.set_index("race_session_key").race_order
    pits["race_order"] = pits.race_session_key.map(order_of)
    pits["tyre_stop"] = _tyre_stops(pits, laps)
    events["race_order"] = events.race_session_key.map(order_of)
    dr["team"] = dr.team_name.replace(TEAM_ALIAS)
    dr["street"] = dr.circuit.isin(STREET).astype(int)

    # Lap times as a ratio to the race's pole time (known after qualifying): comparable across tracks.
    pole = dr.groupby("race_session_key").quali_best.min()
    races["pole"] = races.race_session_key.map(pole)
    dr["pole"] = dr.race_session_key.map(pole)
    laps["pole"] = laps.race_session_key.map(pole)
    laps["lap_ratio"] = laps.lap_duration / laps.pole
    laps["g"] = laps.race_session_key * 100 + laps.driver_number          # driver-race id
    laps["prog"] = laps.lap_number / laps.race_laps
    laps["compound_code"] = laps.compound.map(COMP_CODE)

    d = Data(races=races, dr=dr, laps=laps, pits=pits, events=events)
    d.wet_races = set(laps.loc[laps.compound.isin(["INTERMEDIATE", "WET"]), "race_session_key"])
    d.red_races = set(races.loc[races.red_flag_race, "race_session_key"])
    d.cl = laps[laps.clean_lap & ~laps.race_laps_incomplete & laps.compound.isin(SLICKS)
                & laps.tyre_age.notna() & (laps.tyre_age <= 60)].copy()
    d.test_orders = races.race_order[races.race_order >= TEST_START].tolist()
    return d


def _wform(prior, cur, w, key, col, mask, prior_mean, k):
    """Recency-weighted mean of `col` per `key` (driver or team) over earlier races, shrunk to prior_mean."""
    sub = prior[mask & prior[col].notna()]
    if len(sub) == 0:
        return pd.Series(prior_mean, index=cur.index)
    ww = w.loc[sub.index]
    g = pd.DataFrame({"key": sub[key], "w": ww, "wx": ww * sub[col].astype(float)}).groupby("key").sum()
    return cur[key].map((g.wx + k * prior_mean) / (g.w + k)).fillna(prior_mean)


def add_features(d: Data) -> None:
    """Race pace, current-race features (quali, practice) and history features. Modifies d in place."""
    dr, races, cl = d.dr, d.races, d.cl

    # Actual race pace: driver's median clean lap vs the field's median, in % (Model 0b target)
    med = cl.groupby(["race_session_key", "driver_number"]).lap_ratio.agg(["size", "median"])
    med = med[med["size"] >= 5]
    field_med = med.groupby(level=0)["median"].median()
    pace_actual = (med["median"] / field_med.reindex(med.index.get_level_values(0)).values - 1) * 100
    dr = dr.merge(pace_actual.rename("pace_actual").reset_index(), on=["race_session_key", "driver_number"], how="left")

    # Current-race features (known after qualifying)
    for col in ["fp1_gap_pct", "fp2_gap_pct"]:
        dr.loc[dr[col] > 10, col] = np.nan                    # e.g. a 1866% FP1 outlier
    dr["quali_gap_c"] = dr.quali_gap_pct.clip(0, 10)
    for src, dst in [("quali_gap_c", "quali_pace_rel"), ("fp1_gap_pct", "fp1_pace_rel"), ("fp2_gap_pct", "fp2_pace_rel")]:
        dr[dst] = dr[src] - dr.groupby("race_order")[src].transform("median")
    dr["quali_pace_rel"] = dr.quali_pace_rel.clip(-5, 5)
    dr["has_fp2"] = dr.fp2_best.notna().astype(int)
    dr["quali_pos_f"] = dr.quali_position.fillna(dr.grid_position)
    races["med_ratio"] = races.race_session_key.map(cl.groupby("race_session_key").lap_ratio.median())

    # History features: earlier races only, recency-weighted and shrunk toward a prior
    rows = []
    for r, circ, yr in races[["race_order", "circuit_key", "year"]].itertuples(index=False):
        prior = dr[dr.race_order < r]
        cur = dr[dr.race_order == r].copy()
        w = pd.Series(decay(prior.race_order, r, HL_FORM), index=prior.index)
        fin, elig = prior.target_eligible, prior.dnf_eligible
        base_dnf = prior.loc[elig, "dnf"].mean() if elig.any() else 0.12

        cur["drv_gain_form"] = _wform(prior, cur, w, "name_acronym", "positions_gained", fin, 0.0, 2)
        cur["drv_finish_form"] = _wform(prior, cur, w, "name_acronym", "finish_position", fin, 10.5, 2)
        cur["team_finish_form"] = _wform(prior, cur, w, "team", "finish_position", fin, 10.5, 2)
        cur["drv_pace_form"] = _wform(prior, cur, w, "name_acronym", "pace_actual", prior.pace_actual.notna(), 0.0, 1)
        cur["team_pace_form"] = _wform(prior, cur, w, "team", "pace_actual", prior.pace_actual.notna(), 0.0, 1)
        cur["team_quali_form"] = _wform(prior, cur, w, "team", "quali_pace_rel", prior.quali_pace_rel.notna(), 0.0, 1)
        cur["drv_dnf_rate"] = _wform(prior, cur, w, "name_acronym", "dnf", elig, base_dnf, 4)
        cur["team_dnf_rate"] = _wform(prior, cur, w, "team", "dnf", elig, base_dnf, 4)
        cur["drv_n_prior"] = cur.name_acronym.map(prior.groupby("name_acronym").size()).fillna(0)

        same_season = prior[elig & (prior.year == yr)]       # the 2026 reset roughly doubled retirements
        cur["season_dnf_rate"] = (same_season.dnf.sum() + 40 * base_dnf) / (len(same_season) + 40)
        cur["prior_dnf_rate"] = base_dnf

        at_track = prior[prior.circuit_key == circ]
        global_ot = prior.loc[fin, "positions_gained"].abs().mean() if fin.any() else 3.0
        ot = at_track.loc[at_track.target_eligible, "positions_gained"].abs()
        cur["track_overtake"] = (ot.sum() + 40 * global_ot) / (len(ot) + 40)
        at_el = at_track[at_track.dnf_eligible]
        cur["track_dnf_rate"] = (at_el.dnf.sum() + 60 * base_dnf) / (len(at_el) + 60)
        pr = races[races.race_order < r]
        pc = pr[pr.circuit_key == circ]
        global_sc = (pr.n_sc + pr.n_vsc).mean() if len(pr) else 1.0
        cur["track_sc_rate"] = ((pc.n_sc + pc.n_vsc).sum() + 3 * global_sc) / (len(pc) + 3)
        # Track lap-ratio prior: mean race/pole ratio here before, else median of all earlier races
        pm = pr[pr.med_ratio.notna()]
        pcm = pm[pm.circuit_key == circ]
        cur["track_prior"] = pcm.med_ratio.mean() if len(pcm) else (pm.med_ratio.median() if len(pm) else 1.07)
        rows.append(cur)
    d.dr = pd.concat(rows).sort_values(["race_order", "grid_position"]).reset_index(drop=True)
    races["track_prior"] = races.race_order.map(d.dr.groupby("race_order").track_prior.first())
