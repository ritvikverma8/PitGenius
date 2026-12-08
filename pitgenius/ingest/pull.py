#!/usr/bin/env python3
"""
PitGenius - OpenF1 data puller (raw data only, no cleaning)
===========================================================

Pulls every finished Race of the chosen seasons from the OpenF1 API, plus the
same weekend's Qualifying, Practice 1 and Practice 2, and saves the raw
responses as CSV files. Safe to stop (Ctrl-C) and re-run: finished calls are
remembered in manifest.json and skipped, failed calls (rate limit, network)
are retried on the next run.

Usage (from the project folder):
    python -m pitgenius pull                       # 2024-2026, everything
    python -m pitgenius pull --years 2026          # one season
    python -m pitgenius pull --limit 3             # first 3 races only (test)
    python -m pitgenius pull --no-practice         # skip FP1/FP2
    python -m pitgenius pull --retry-empty         # re-ask for 404 / empty answers
    python -m pitgenius pull --coverage-only       # rebuild report from disk, no network

Output (default folder data/openf1/):
    manifest.json                 status of every API call made
    sessions_<year>.csv           all sessions of the season (index)
    coverage.csv                  one row per race with data checks and issues
    <year>_<meeting_key>_<circuit>/
        meta.json                 session keys and circuit_key for this weekend
        race_laps.csv  race_stints.csv  race_pit.csv  race_weather.csv
        race_race_control.csv  race_session_result.csv  race_drivers.csv
        quali_session_result.csv  grid.csv
        fp1_laps.csv  fp1_stints.csv  fp2_laps.csv  fp2_stints.csv

Notes
- Columns that hold lists (for example qualifying duration [Q1, Q2, Q3]) are
  saved as JSON text. Read them back with json.loads.
- grid.csv is the whole meeting's starting_grid (it can include the Sprint
  grid). Filter it on session_key == meta["quali_session_key"].
- race_race_control.csv is saved raw, including rows dated before the race
  started. Filter on date >= meta["race_date_start"] when processing.
"""

import argparse

from pitgenius.config import DATA_RAW
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

BASE = "https://api.openf1.org/v1"

RACE_ENDPOINTS = ["laps", "stints", "pit", "weather", "race_control",
                  "session_result", "drivers"]
QUALI_ENDPOINTS = ["session_result"]
PRACTICE_ENDPOINTS = ["laps", "stints"]
PRACTICE_NAMES = {"Practice 1": "fp1", "Practice 2": "fp2"}

# lane_duration at or above this is a red-flag wait, not a strategic stop
RED_FLAG_LANE_SECONDS = 100


# --------------------------------------------------------------------------
# API client
# --------------------------------------------------------------------------
class OpenF1:
    """Thin client. get() returns (status, records). status is None when the
    network failed on every try. 429 and 5xx are retried with backoff."""

    def __init__(self, delay=2.1, max_tries=8):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "pitgenius-student-project"
        self.delay = delay
        self.max_tries = max_tries

    def get(self, endpoint, **params):
        status, data = None, None
        for attempt in range(self.max_tries):
            try:
                r = self.session.get(f"{BASE}/{endpoint}", params=params, timeout=60)
                status = r.status_code
            except requests.RequestException:
                status = None
                time.sleep(min(60, 5 * (attempt + 1)))
                continue
            if status == 429 or status >= 500:
                time.sleep(min(60, 5 * (attempt + 1)))
                continue
            if status == 200:
                try:
                    data = r.json()
                except ValueError:
                    status = None
            break
        time.sleep(self.delay)
        return status, data


# --------------------------------------------------------------------------
# Manifest: remembers what has been fetched
# --------------------------------------------------------------------------
class Manifest:
    def __init__(self, path):
        self.path = Path(path)
        self.d = {}
        if self.path.exists():
            try:
                self.d = json.loads(self.path.read_text())
            except ValueError:
                self.d = {}

    def is_done(self, key, retry_empty):
        e = self.d.get(key)
        if not e:
            return False
        if e["status"] == 200 and e["rows"] > 0:
            return True
        if e["status"] in (200, 404):  # empty answer
            return not retry_empty
        return False  # 429, 5xx, network failure: try again

    def record(self, key, status, rows):
        self.d[key] = {"status": status, "rows": rows,
                       "ts": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.d, indent=1))
        os.replace(tmp, self.path)


# --------------------------------------------------------------------------
# Saving
# --------------------------------------------------------------------------
def to_frame(records):
    df = pd.DataFrame(records)
    for col in df.columns:
        if df[col].map(lambda v: isinstance(v, (list, dict))).any():
            df[col] = df[col].map(
                lambda v: json.dumps(v) if isinstance(v, (list, dict)) else v)
    return df


def save_csv(df, path):
    tmp = Path(str(path) + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def fetch_and_save(client, man, key, path, endpoint, retry_empty, stats, **params):
    """One API call -> one CSV. Skips if already done."""
    if man.is_done(key, retry_empty) and (Path(path).exists() or
                                          man.d[key]["rows"] == 0):
        stats["skipped"] += 1
        return
    status, records = client.get(endpoint, **params)
    stats["calls"] += 1
    if status == 200 and records:
        save_csv(to_frame(records), path)
        man.record(key, 200, len(records))
    elif status == 200:
        man.record(key, 200, 0)
    elif status == 404:
        man.record(key, 404, 0)
    else:
        man.record(key, status if status is not None else -1, 0)
        stats["failed"].append(key)


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


# --------------------------------------------------------------------------
# Pull
# --------------------------------------------------------------------------
def pull(args, client):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    man = Manifest(out / "manifest.json")
    stats = {"calls": 0, "skipped": 0, "failed": []}
    now = pd.Timestamp.now(tz="UTC")

    # The session list changes as the season goes on, so it is always refreshed
    # (one call per year). If the refresh fails, the saved copy is used.
    for year in args.years:
        status, records = client.get("sessions", year=year)
        stats["calls"] += 1
        if status == 200 and records:
            save_csv(to_frame(records), out / f"sessions_{year}.csv")
        else:
            print(f"Could not refresh the {year} session list (status {status}); "
                  f"using the saved copy if there is one.")

    sess = []
    for year in args.years:
        p = out / f"sessions_{year}.csv"
        if p.exists():
            sess.append(pd.read_csv(p))
        else:
            print(f"Could not get the {year} session list, skipping that year.")
    if not sess:
        sys.exit("No session lists available. Check your connection and re-run.")
    sess = pd.concat(sess, ignore_index=True)
    sess["date_end_utc"] = pd.to_datetime(sess["date_end"], utc=True, errors="coerce")
    if "is_cancelled" in sess:
        sess = sess[~sess["is_cancelled"].fillna(False).astype(bool)]

    races = sess[(sess["session_name"] == "Race") & (sess["date_end_utc"] < now)]
    races = races.sort_values("date_start").reset_index(drop=True)
    if args.limit:
        races = races.head(args.limit)
    print(f"{len(races)} finished races to process.")

    for i, race in races.iterrows():
        year, mk = int(race["year"]), int(race["meeting_key"])
        d = out / f"{year}_{mk}_{slug(race['circuit_short_name'])}"
        d.mkdir(exist_ok=True)
        print(f"[{i + 1}/{len(races)}] {year} {race['circuit_short_name']}", flush=True)

        siblings = sess[sess["meeting_key"] == mk]
        quali = siblings[siblings["session_name"] == "Qualifying"]
        meta = {
            "year": year, "meeting_key": mk,
            "circuit_key": int(race["circuit_key"]),
            "circuit_short_name": race["circuit_short_name"],
            "country_name": race["country_name"],
            "race_session_key": int(race["session_key"]),
            "race_date_start": race["date_start"],
            "quali_session_key": int(quali.iloc[0]["session_key"]) if len(quali) else None,
        }

        rk = int(race["session_key"])
        for ep in RACE_ENDPOINTS:
            fetch_and_save(client, man, f"{rk}/{ep}", d / f"race_{ep}.csv", ep,
                           args.retry_empty, stats, session_key=rk)

        if meta["quali_session_key"] is not None:
            qk = meta["quali_session_key"]
            for ep in QUALI_ENDPOINTS:
                fetch_and_save(client, man, f"{qk}/{ep}", d / f"quali_{ep}.csv", ep,
                               args.retry_empty, stats, session_key=qk)
        fetch_and_save(client, man, f"meeting{mk}/starting_grid", d / "grid.csv",
                       "starting_grid", args.retry_empty, stats, meeting_key=mk)

        if not args.no_practice:
            for name, tag in PRACTICE_NAMES.items():
                s = siblings[siblings["session_name"] == name]
                if not len(s):
                    continue
                pk = int(s.iloc[0]["session_key"])
                meta[f"{tag}_session_key"] = pk
                for ep in PRACTICE_ENDPOINTS:
                    fetch_and_save(client, man, f"{pk}/{ep}", d / f"{tag}_{ep}.csv", ep,
                                   args.retry_empty, stats, session_key=pk)

        (d / "meta.json").write_text(json.dumps(meta, indent=1))

    print(f"\nAPI calls: {stats['calls']} | skipped (already done): {stats['skipped']} "
          f"| failed: {len(stats['failed'])}")
    if stats["failed"]:
        print("Failed (will be retried on the next run):")
        for k in stats["failed"]:
            print("  ", k)
    return stats


# --------------------------------------------------------------------------
# Coverage report (reads from disk only)
# --------------------------------------------------------------------------
def read(d, name):
    p = d / name
    if p.exists() and p.stat().st_size > 0:
        return pd.read_csv(p)
    return None


def to_dt(series):
    try:
        return pd.to_datetime(series, utc=True, format="ISO8601")
    except (ValueError, TypeError):
        return pd.to_datetime(series, utc=True, format="mixed", errors="coerce")


def coverage_row(d, meta):
    r = {"year": meta["year"], "circuit": meta["circuit_short_name"],
         "circuit_key": meta["circuit_key"], "meeting_key": meta["meeting_key"],
         "race_session_key": meta["race_session_key"]}
    issues = []

    laps = read(d, "race_laps.csv")
    if laps is None:
        r["laps_rows"] = 0
        issues.append("no_laps")
    else:
        r["laps_rows"] = len(laps)
        mx = laps.groupby("driver_number")["lap_number"].max().sum()
        r["lap_gap_share"] = round(1 - len(laps) / mx, 3) if mx else None
        r["null_lap_duration"] = int(laps["lap_duration"].isna().sum())
        if r["lap_gap_share"] is not None and r["lap_gap_share"] > 0.05:
            issues.append("lap_gaps")

    stints = read(d, "race_stints.csv")
    r["stints_rows"] = 0 if stints is None else len(stints)
    if stints is None:
        issues.append("no_stints")

    pit = read(d, "race_pit.csv")
    odd = 0
    if pit is None:
        r["pit_real"] = 0
        issues.append("no_pit")
    else:
        real = pit[pit["lane_duration"] < RED_FLAG_LANE_SECONDS]
        odd = len(pit) - len(real)
        r["pit_real"], r["pit_odd"] = len(real), odd
        r["stop_dur_share"] = (round(real["stop_duration"].notna().mean(), 2)
                               if "stop_duration" in real and len(real) else None)

    r["weather_rows"] = len(read(d, "race_weather.csv")) if read(d, "race_weather.csv") is not None else 0
    if r["weather_rows"] == 0:
        issues.append("no_weather")

    rc = read(d, "race_race_control.csv")
    red = 0
    if rc is None:
        issues.append("no_race_control")
    else:
        t0 = pd.Timestamp(meta["race_date_start"])
        t0 = t0.tz_localize("UTC") if t0.tzinfo is None else t0.tz_convert("UTC")
        rc = rc[to_dt(rc["date"]) >= t0]
        msg = rc["message"].fillna("").str.upper()
        cat = rc["category"].fillna("")
        red = int(((cat == "SessionStatus") & msg.str.contains("SESSION ABORTED")).sum())
        sc = rc[cat == "SafetyCar"]
        m = sc["message"].fillna("").str.upper()
        r["sc_rows"] = len(sc)
        r["sc_deployed"] = int((m.str.contains("DEPLOYED") & ~m.str.contains("VIRTUAL")).sum())
        r["vsc_deployed"] = int((m.str.contains("DEPLOYED") & m.str.contains("VIRTUAL")).sum())
    r["red_flags"] = red
    if red:
        issues.append("red_flag")
    if odd and not red:
        issues.append("odd_pit_rows_without_red_flag")

    res = read(d, "race_session_result.csv")
    if res is None:
        issues.append("no_results")
    else:
        r["result_rows"] = len(res)
        for c in ("dnf", "dns", "dsq"):
            r[c] = int(res[c].fillna(False).astype(bool).sum()) if c in res else None

    q = read(d, "quali_session_result.csv")
    if q is None:
        issues.append("no_quali")
    else:
        r["quali_rows"] = len(q)

    g = read(d, "grid.csv")
    if g is None or meta.get("quali_session_key") is None:
        issues.append("no_grid")
    else:
        g = g[g["session_key"] == meta["quali_session_key"]]
        r["grid_rows"] = len(g)
        if not len(g):
            issues.append("no_grid")
        elif q is not None:
            m2 = g.merge(q[["driver_number", "position"]], on="driver_number",
                         suffixes=("_grid", "_quali"))
            gp = pd.to_numeric(m2["position_grid"], errors="coerce")
            qp = pd.to_numeric(m2["position_quali"], errors="coerce")
            r["grid_differs_from_quali"] = int((gp != qp).sum())

    for tag in PRACTICE_NAMES.values():
        pl = read(d, f"{tag}_laps.csv")
        r[f"{tag}_laps"] = 0 if pl is None else len(pl)

    r["issues"] = ";".join(issues)
    return r


def coverage(out):
    out = Path(out)
    rows, sc_messages = [], []
    for d in sorted(p for p in out.iterdir() if p.is_dir()):
        mp = d / "meta.json"
        if not mp.exists():
            continue
        meta = json.loads(mp.read_text())
        rows.append(coverage_row(d, meta))
        rc = read(d, "race_race_control.csv")
        if rc is not None:
            sc = rc[rc["category"] == "SafetyCar"]["message"].dropna()
            sc_messages.extend(sc.str.replace(r"\d+", "N", regex=True))
    if not rows:
        print("Nothing to report yet.")
        return None
    cov = pd.DataFrame(rows)
    cov.to_csv(out / "coverage.csv", index=False)

    print(f"\n=== Coverage: {len(cov)} races ===")
    bad = cov[cov["issues"] != ""]
    print(cov.groupby("year").size().to_string())
    for _, r in bad.iterrows():
        print(f"  {r['year']} {r['circuit']:<20} {r['issues']}")
    if sc_messages:
        print("\nDistinct SafetyCar messages (check VSC wording):")
        print(pd.Series(sc_messages).value_counts().head(15).to_string())
    print(f"\nSaved {out / 'coverage.csv'}")
    return cov


# --------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", type=int, nargs="+",
                    default=list(range(2024, pd.Timestamp.now(tz="UTC").year + 1)))
    ap.add_argument("--out", default=str(DATA_RAW))
    ap.add_argument("--delay", type=float, default=2.1,
                    help="seconds to wait after every call (default 2.1: OpenF1 free tier allows 30 requests/minute)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N races")
    ap.add_argument("--no-practice", action="store_true")
    ap.add_argument("--retry-empty", action="store_true")
    ap.add_argument("--coverage-only", action="store_true")
    return ap.parse_args(argv)


def main(argv=None, client=None):
    args = parse_args(argv)
    if not args.coverage_only:
        pull(args, client or OpenF1(delay=args.delay))
    coverage(args.out)


if __name__ == "__main__":
    main()