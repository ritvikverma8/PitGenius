"""Model 3: converts the simulator's clean-air race time into a finishing position.

Ridge on positions gained from grid, simulated-time rank, simulated gap to the fastest car and the
track's overtaking index. Kept for the multi-car simulator (Phase 4); Model 0a is the headline order.
"""
from ..common import paired_bootstrap, ridge, score_positions
from ..config import PACE_START, TEST_START

FEATURES = ["grid_position", "sim_rank", "sim_gap_s", "track_overtake", "grid_vs_sim_ot"]
MODEL_COL = "Model 3 Ridge"


def add_sim_features(d):
    """sim_rank, sim_gap_s (s over the race) and the grid x overtaking interaction. Modifies d.dr."""
    dr = d.dr
    dr["sim_rank"] = dr.groupby("race_order").pace_pred.rank(method="first")
    dr["sim_gap_s"] = (dr.race_order.map(d.race_laps_of) * dr.pole * dr.track_prior
                       * (dr.pace_pred - dr.groupby("race_order").pace_pred.transform("min")) / 100).clip(0, 150)
    dr["grid_vs_sim_ot"] = (dr.grid_position - dr.sim_rank) * dr.track_overtake / 3.0


def evaluate(d, m0):
    """Model 3 vs grid, sim-time rank and Model 0a. Returns (table, kept?)."""
    dr = d.dr
    m3 = dr[dr.race_order >= TEST_START].copy()
    m3["Grid (baseline)"] = m3.grid_position.astype(float)
    m3["Sim-time rank (baseline)"] = m3.sim_rank
    m3["Model 0a"] = m3.set_index(["race_session_key", "driver_number"]).index.map(
        m0.set_index(["race_session_key", "driver_number"]).pred_finish)
    for r in d.test_orders:
        tr = dr[(dr.race_order < r) & (dr.race_order >= PACE_START) & dr.target_eligible]
        idx = m3.index[m3.race_order == r]
        m3.loc[idx, MODEL_COL] = m3.loc[idx, "grid_position"] - ridge(10.0).fit(
            tr[FEATURES], tr.positions_gained).predict(m3.loc[idx, FEATURES])
    table, per_race = score_positions(m3, ["Grid (baseline)", "Sim-time rank (baseline)", "Model 0a", MODEL_COL])
    _, _, hi = paired_bootstrap(per_race[MODEL_COL] - per_race["Sim-time rank (baseline)"])
    return table, bool(hi < 0)
