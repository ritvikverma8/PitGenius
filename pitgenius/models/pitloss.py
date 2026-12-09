"""Model 4: time lost by a pit stop at each track (green flag, safety car, VSC).

pit loss = (in-lap + out-lap) - (field median of the same two laps among cars not pitting).
Per-circuit medians from earlier races, shrunk toward the global median with 6 pseudo-stops.
"""
import numpy as np


def lap_durations(d):
    """Lap time indexed by (race, driver, lap); shared with the overtaking model."""
    return d.laps.set_index(["race_session_key", "driver_number", "lap_number"]).lap_duration


def build_stops(d):
    """One row per green / SC / VSC stop with its measured pit loss."""
    laps, pits = d.laps, d.pits
    dur = lap_durations(d)
    normal = laps[~laps.is_pit_in_lap & ~laps.is_pit_out_lap & laps.lap_duration.notna()]
    ref = normal.groupby(["race_session_key", "lap_number"]).lap_duration.median()
    st = pits[pits.tyre_stop & pits.lap_status.isin(["GREEN", "SC", "VSC"])].copy()
    st["in_lap"] = dur.reindex(list(zip(st.race_session_key, st.driver_number, st.lap_number))).values
    st["out_lap"] = dur.reindex(list(zip(st.race_session_key, st.driver_number, st.lap_number + 1))).values
    st["ref2"] = (ref.reindex(list(zip(st.race_session_key, st.lap_number))).values
                  + ref.reindex(list(zip(st.race_session_key, st.lap_number + 1))).values)
    st["pit_loss"] = st.in_lap + st.out_lap - st.ref2
    st["cat"] = np.where(st.green_flag_stop, "GREEN", st.lap_status)
    return st[st.pit_loss.between(-5, 60) & ((st.cat != "GREEN") | (st.pit_loss > 8))].dropna(subset=["pit_loss"])


def table(st, r, circ, k=6):
    """Pit loss (s) by condition for circuit `circ`, using stops from races before r."""
    prior = st[st.race_order < r]
    out = {}
    for cat in ["GREEN", "SC", "VSC"]:
        p = prior[prior.cat == cat]
        glob = p.pit_loss.median() if len(p) else {"GREEN": 22.0, "SC": 10.0, "VSC": 14.0}[cat]
        pc = p[p.circuit_key == circ].pit_loss
        out[cat] = float((len(pc) * pc.median() + k * glob) / (len(pc) + k)) if len(pc) else float(glob)
    return out
