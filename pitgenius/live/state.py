"""Race state rebuilt from a feed, message by message, using nothing that is not yet known.

RaceState.update(message) keeps:
  - each car: laps completed, line-crossing times, last lap, compound, tyre age, stint, tyre stops,
    compounds used, in the pit lane or not, retired;
  - running order: laps completed (more first), then time of the last line crossing (earlier first);
    gap to the leader and interval to the car ahead at the same timing line (lapped cars: "+n laps");
  - race status: the official one from race-control messages, and an estimate from lap times alone
    with the safety-car HMM run online (forward filtering: only laps so far, unlike the Viterbi decoding
    of the backtest, which sees the whole race). Each lap also gets a "confirmed" status one lap later
(one lap of hindsight), which is more accurate.

The HMM's per-lap observation (as in models/safety_car.py) uses every car's lap time on that lap; a
lap is summarised once LAP_QUORUM of the running cars have completed it. "Race median lap" is not
known live, so the running median of the per-lap medians so far is used instead.
"""
import numpy as np
import pandas as pd

from ..models.safety_car import STATES, log_gauss

LAP_QUORUM = 0.8          # share of running cars that must have completed a lap to summarise it
MIN_CARS = 5              # as in safety_car.build_laps


def hmm_params(d, r):
    """Safety-car HMM fitted on the races before r (no information from race r or later)."""
    from ..models import safety_car
    seqs = safety_car.build_laps(d)
    return safety_car.fit([s for rr, s in seqs.items() if rr < r])


class OnlineHMM:
    """Forward filter over laps: P(state | laps so far)."""

    def __init__(self, pi, A, means, variances):
        self.pi, self.A, self.means, self.variances = map(np.asarray, (pi, A, means, variances))
        self.alpha = None
        self.medians = []
        self.confirmed = None          # P(state of the previous lap | laps so far): one lap of hindsight

    def step(self, lap_times):
        """lap_times: every car's time on one lap (s). Returns the filtered state probabilities."""
        v = np.asarray(lap_times, float)
        med = float(np.median(v))
        q1, q3 = np.percentile(v, [25, 75])
        self.medians.append(med)
        x = np.array([[np.log(med / np.median(self.medians)), np.log((q3 - q1) / med * 100 + 0.05)]])
        lb = log_gauss(x, self.means, self.variances)[0]
        b = np.exp(lb - lb.max())
        if self.alpha is not None:
            back = self.alpha * (self.A @ b)
            self.confirmed = back / back.sum()
        a = self.pi * b if self.alpha is None else (self.alpha @ self.A) * b
        self.alpha = a / a.sum()
        return self.alpha


class Car:
    __slots__ = ("number", "driver", "team", "grid", "laps", "crossings", "last_lap", "compound", "tyre_age",
                 "stint", "stops", "compounds_used", "in_pit", "retired", "lap_times", "lap_tyre", "pit_laps")

    def __init__(self, number, driver, team, grid):
        self.number, self.driver, self.team, self.grid = number, driver, team, grid
        self.laps, self.crossings, self.lap_times = 0, {}, {}
        self.lap_tyre, self.pit_laps = {}, []          # lap -> (compound, tyre age); in-laps of tyre stops
        self.last_lap = self.compound = self.tyre_age = self.stint = None
        self.stops, self.compounds_used, self.in_pit, self.retired = 0, [], False, False


class RaceState:
    def __init__(self, hmm_params=None):
        self.info, self.cars, self.t = {}, {}, None
        self.official = "GREEN"
        self.status_lap = 0                         # leader's laps when the current official status began
        self.hmm = OnlineHMM(*hmm_params) if hmm_params is not None else None
        self.estimate, self.estimate_probs = "GREEN", None
        self.summarised = 1                         # laps summarised for the HMM (lap 1 is skipped)
        self.history = []                           # per summarised lap: lap, official, estimate, probs
        self.result = None

    # ---------------------------------------------------------------- updates
    def update(self, m):
        self.t = m.t
        x = m.data
        if m.kind == "race_start":
            self.info = {k: v for k, v in x.items() if k != "grid"}
            for g in x["grid"]:
                self.cars[g["driver_number"]] = Car(g["driver_number"], g["driver"], g["team"], g["grid_position"])
        elif m.kind == "lap":
            c = self._car(x["driver_number"])
            c.laps = max(c.laps, x["lap_number"])
            c.crossings[x["lap_number"]] = m.t
            c.last_lap = x["lap_duration"]
            if x["lap_duration"] is not None:
                c.lap_times[x["lap_number"]] = x["lap_duration"]
            if x["compound"] is not None:
                c.compound, c.tyre_age, c.stint = x["compound"], x["tyre_age"], x["stint_number"]
                c.lap_tyre[x["lap_number"]] = (x["compound"], x["tyre_age"])
                if not c.compounds_used or c.compounds_used[-1] != x["compound"]:
                    c.compounds_used.append(x["compound"])
            c.in_pit = bool(x["is_pit_in_lap"])
            self._summarise_laps()
        elif m.kind == "pit":
            c = self._car(x["driver_number"])
            c.in_pit = False
            if x["tyre_change"]:
                c.stops += 1
                c.pit_laps.append(x["lap_number"])
                if x["compound_after"]:
                    c.compound, c.tyre_age = x["compound_after"], 0.0
                    if c.compounds_used[-1:] != [x["compound_after"]]:
                        c.compounds_used.append(x["compound_after"])
        elif m.kind == "race_control":
            ev = x["event"]
            new = {"SC_DEPLOYED": "SC", "VSC_DEPLOYED": "VSC", "RED_FLAG": "RED"}.get(ev, "GREEN")
            if new != self.official:
                self.status_lap = max((c.laps for c in self.cars.values()), default=0)
            self.official = new
        elif m.kind == "retirement":
            self._car(x["driver_number"]).retired = True
            self._summarise_laps()
        elif m.kind == "result":
            self.result = x["classification"]

    def _car(self, n):
        if n not in self.cars:
            self.cars[n] = Car(n, str(n), "", None)
        return self.cars[n]

    def _summarise_laps(self):
        """Feed the HMM every lap that enough running cars have completed."""
        running = [c for c in self.cars.values() if not c.retired]
        if not running:
            return
        while True:
            lap = self.summarised + 1
            done = [c for c in running if c.laps >= lap]
            if len(done) < max(MIN_CARS, LAP_QUORUM * len(running)):
                return
            times = [c.lap_times[lap] for c in self.cars.values() if lap in c.lap_times]
            self.summarised = lap
            if self.hmm is not None and len(times) >= MIN_CARS:
                probs = self.hmm.step(times)
                self.estimate, self.estimate_probs = STATES[int(np.argmax(probs))], probs
                if self.history and self.hmm.confirmed is not None:
                    self.history[-1]["confirmed"] = STATES[int(np.argmax(self.hmm.confirmed))]
                self.history.append({"lap": lap, "official": self.official, "estimate": self.estimate,
                                     "probs": probs.tolist()})

    # ---------------------------------------------------------------- reading the state
    def order(self):
        """Running cars in order, then retired ones."""
        key = lambda c: (c.retired, -c.laps, c.crossings.get(c.laps, pd.Timestamp.max.tz_localize("UTC")))
        return sorted(self.cars.values(), key=key)

    def snapshot(self):
        cars = self.order()
        leader = cars[0] if cars else None
        rows, prev = [], None
        for pos, c in enumerate(cars, 1):
            gap = interval = None
            if leader is not None and c is not leader and not c.retired:
                down = leader.laps - c.laps
                if c.laps in leader.crossings and c.laps in c.crossings and down == 0:
                    gap = (c.crossings[c.laps] - leader.crossings[c.laps]).total_seconds()
                elif down > 0:
                    gap = f"+{down} lap{'s' if down > 1 else ''}"
                if prev is not None and prev.laps == c.laps and c.laps in prev.crossings and c.laps in c.crossings:
                    interval = (c.crossings[c.laps] - prev.crossings[c.laps]).total_seconds()
            rows.append({"position": pos, "driver_number": c.number, "driver": c.driver, "team": c.team,
                         "grid": c.grid, "laps": c.laps, "gap": gap, "interval": interval, "last_lap": c.last_lap,
                         "compound": c.compound, "tyre_age": c.tyre_age, "stops": c.stops,
                         "compounds_used": list(c.compounds_used), "in_pit": c.in_pit, "retired": c.retired})
            prev = c
        return {"t": self.t, "lap": leader.laps if leader else 0, "race_laps": self.info.get("race_laps"),
                "official_status": self.official, "estimated_status": self.estimate,
                "estimated_probs": None if self.estimate_probs is None else dict(zip(STATES, map(float, self.estimate_probs))),
                "confirmed_previous_lap": (self.history[-2].get("confirmed") if len(self.history) > 1 else None),
                "cars": rows}


def format_snapshot(s):
    """Text timing screen."""
    fmt = lambda v: "" if v is None else (v if isinstance(v, str) else f"+{v:.1f}")
    lines = [f"Lap {s['lap']}/{s['race_laps']}   official {s['official_status']}   estimated from lap times {s['estimated_status']}"]
    for r in s["cars"]:
        tyre = f"{(r['compound'] or '?')[0]}{int(r['tyre_age']) if r['tyre_age'] is not None else ''}"
        status = "OUT" if r["retired"] else ("PIT" if r["in_pit"] else "")
        lines.append(f"{r['position']:>3} {r['driver']:<4} {fmt(r['gap']):>9} {fmt(r['interval']):>7}  "
                     f"{tyre:<4} stops {r['stops']}  {'-'.join(x[0] for x in r['compounds_used'])} {status}")
    return "\n".join(lines)
