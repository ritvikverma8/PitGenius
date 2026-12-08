"""Race-weekend automation: run `python -m pitgenius auto` every hour (Task Scheduler); it does
whatever is due and otherwise exits after one API call.

Jobs, decided by plan() from the OpenF1 session calendar, the races on disk and a small state file:
  after_race   a race ended more than RESULTS_DELAY ago and is not in data/clean/
               -> pull, clean (+ Parquet), retrain (gate + new model version), website data
  predict      qualifying ended more than QUALI_DELAY ago and the race has not started
               -> pull-upcoming, predict, website data. Runs once after qualifying and once more
               in the FINAL_WINDOW before the start (the official grid can change after penalties).
  idle         nothing due; the log says when the next job is expected.

    python -m pitgenius auto             do what is due
    python -m pitgenius auto --dry-run   only print the plan

Log: logs/auto.log. State: data/automation_state.json. A lock file stops overlapping runs.
"""
import json
import os
import runpy
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd

from .config import DATA_CLEAN, DATA_RAW, ROOT

RESULTS_DELAY = pd.Timedelta(hours=6)    # OpenF1 fills pit-stop durations within hours of the race
QUALI_DELAY = pd.Timedelta(hours=1)
FINAL_WINDOW = pd.Timedelta(hours=3)     # second prediction (final grid) within 3 h of the start
MAX_ATTEMPTS = 5                         # after_race tries per race before giving up (logged)
FIRST_SEASON = 2024

STATE = DATA_RAW.parent / "automation_state.json"
LOCK = DATA_RAW.parent / "automation.lock"
LOG = ROOT / "logs" / "auto.log"
LOCK_MAX_AGE_S = 2 * 3600


@dataclass
class Job:
    kind: str                                     # after_race | predict | idle
    reason: str
    races: list = field(default_factory=list)     # after_race: race session keys
    meeting_key: int = None                       # predict
    year: int = None
    final: bool = False                           # predict: the pre-start re-run
    next_check: pd.Timestamp = None               # idle: when something is next due


def _sessions_frame(sessions):
    s = sessions.copy()
    if "is_cancelled" in s:
        s = s[~s.is_cancelled.fillna(False).astype(bool)]
    s["start"] = pd.to_datetime(s.date_start, utc=True, errors="coerce")
    s["end"] = pd.to_datetime(s.date_end, utc=True, errors="coerce")
    return s


def plan(sessions, done_keys, state, now):
    """Pure decision function. sessions: OpenF1 session list (DataFrame); done_keys: race session
    keys in data/clean; state: the automation state dict; now: tz-aware Timestamp."""
    s = _sessions_frame(sessions)
    races = s[s.session_name == "Race"].sort_values("start")
    gave_up = {int(k) for k, n in state.get("after_race_attempts", {}).items() if n >= MAX_ATTEMPTS}
    pending = races[(races.end + RESULTS_DELAY < now) & ~races.session_key.isin(done_keys)
                    & ~races.session_key.isin(gave_up)]
    if len(pending):
        names = ", ".join(f"{int(r.year)} {r.circuit_short_name}" for r in pending.itertuples())
        return Job("after_race", f"finished race(s) not on disk: {names}", races=[int(k) for k in pending.session_key])

    # a race that has ended but whose results are not due yet
    waiting = races[(races.end <= now) & ~races.session_key.isin(done_keys) & ~races.session_key.isin(gave_up)]
    if len(waiting):
        r = waiting.iloc[0]
        return Job("idle", f"{int(r.year)} {r.circuit_short_name}: race results due", next_check=r.end + RESULTS_DELAY)

    ahead = races[races.start > now]
    if not len(ahead):
        return Job("idle", "no upcoming race in the calendar")
    race = ahead.iloc[0]
    label = f"{int(race.year)} {race.circuit_short_name}"
    q = s[(s.meeting_key == race.meeting_key) & (s.session_name == "Qualifying")]
    if not len(q):
        return Job("idle", f"{label}: no qualifying session listed", next_check=race.start)
    ready = q.end.iloc[0] + QUALI_DELAY
    if now < ready:
        return Job("idle", f"next: {label} prediction after qualifying", next_check=ready)
    done = state.get("predictions", {}).get(str(int(race.meeting_key)))
    in_final = race.start - now <= FINAL_WINDOW
    job = Job("predict", "", meeting_key=int(race.meeting_key), year=int(race.year), final=in_final)
    if done is None:
        job.reason = f"{label}: qualifying done, no prediction yet"
        return job
    if in_final and not done.get("final"):
        job.reason = f"{label}: final-grid prediction before the start"
        return job
    if done.get("final"):
        return Job("idle", f"{label}: final prediction made; results after the race", next_check=race.end + RESULTS_DELAY)
    return Job("idle", f"{label}: predicted; final-grid re-run before the start", next_check=race.start - FINAL_WINDOW)


# ---------------------------------------------------------------- running jobs

def _done_keys():
    from .dataset import _read
    p = DATA_CLEAN / "races.csv"
    return set(_read(p).race_session_key.astype(int)) if p.exists() else set()


def load_state(path=STATE):
    return json.loads(path.read_text()) if path.exists() else {}


def save_state(state, path=STATE):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=1))


def _seasons(now):
    return list(range(FIRST_SEASON, now.year + 1))


def fetch_calendar(client, now):
    """Session lists of the current season (and the previous one in January-February)."""
    from .ingest.pull import to_frame
    frames = []
    for year in ([now.year - 1] if now.month <= 2 else []) + [now.year]:
        status, records = client.get("sessions", year=year)
        if status == 200 and records:
            frames.append(to_frame(records))
    if not frames:
        raise RuntimeError("could not get the OpenF1 session calendar")
    return pd.concat(frames, ignore_index=True)


def build_website(log):
    script = ROOT / "website" / "build_data.py"
    log("website: rebuilding website/data/site_data.js")
    runpy.run_path(str(script), run_name="__main__")


def run_after_race(job, state, now, log):
    from . import store
    from .ingest import clean, pull
    from .retrain import retrain
    attempts = state.setdefault("after_race_attempts", {})
    for k in job.races:
        attempts[str(k)] = attempts.get(str(k), 0) + 1
    save_state(state)

    args = pull.parse_args(["--years", *map(str, _seasons(now))])
    stats = pull.pull(args, pull.OpenF1(delay=args.delay))
    if stats["failed"]:
        log(f"pull: {len(stats['failed'])} calls failed; stopping, the next run retries")
        return False
    clean.main([])
    store.build(log=log)
    missing = set(job.races) - _done_keys()
    if missing:
        log(f"race(s) {sorted(missing)} still not in data/clean after cleaning (data not published yet?)")
        return False
    for k in job.races:
        attempts.pop(str(k), None)
    out = retrain(log=log)
    if not out["gate_passed"]:
        log("WARNING: quality gate failed, no new model version; predictions fall back to a fresh fit: "
            + "; ".join(out["gate_failures"]))
    build_website(log)
    return True


def run_predict(job, state, now, log):
    from .ingest import upcoming
    from .predict import predict
    folder = upcoming.pull(year=job.year, meeting_key=job.meeting_key)
    doc = predict(folder, log=log)
    state.setdefault("predictions", {})[str(job.meeting_key)] = {
        "at": now.isoformat(), "final": job.final, "model_version": doc["race"].get("model_version"),
        "file": str(folder)}
    save_state(state)
    build_website(log)
    return True


def _logger():
    LOG.parent.mkdir(parents=True, exist_ok=True)

    def log(msg):
        line = f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}Z {msg}"
        print(line, flush=True)
        with LOG.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    return log


def _acquire_lock(log):
    if LOCK.exists():
        age = time.time() - LOCK.stat().st_mtime
        if age < LOCK_MAX_AGE_S:
            log(f"another run is in progress (lock {age / 60:.0f} min old); exiting")
            return False
        log("removing a stale lock")
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(str(os.getpid()))
    return True


def auto(dry_run=False, now=None, client=None):
    """One automation tick. Returns the Job that was planned."""
    from .ingest.pull import OpenF1
    log = _logger()
    now = now or pd.Timestamp.now(tz="UTC")
    state = load_state()
    sessions = fetch_calendar(client or OpenF1(delay=2.1), now)
    job = plan(sessions, _done_keys(), state, now)
    nxt = f" (next check due {job.next_check:%Y-%m-%d %H:%M} UTC)" if job.next_check is not None else ""
    log(f"plan: {job.kind}: {job.reason}{nxt}")
    if dry_run or job.kind == "idle":
        return job
    if not _acquire_lock(log):
        return job
    try:
        ok = (run_after_race if job.kind == "after_race" else run_predict)(job, state, now, log)
        log(f"{job.kind}: {'done' if ok else 'incomplete, will retry'}")
    except Exception:
        log(f"{job.kind}: FAILED\n{traceback.format_exc()}")
        raise
    finally:
        LOCK.unlink(missing_ok=True)
    return job
