"""Metric history and quality gates.

Every `retrain` appends one line to metrics/history.jsonl (kept in git) with the headline backtest
metrics. Before models are saved, `check()` applies two kinds of gates:
  1. every gated model must beat its baseline, and the 80% range must cover 75-90% of finishers;
  2. no gated metric may be much worse than the last accepted run.
Strategy and replay are reported but not gated: their results against the baselines are mixed.
"""
import json
from datetime import datetime, timezone

from .config import ROOT

HISTORY = ROOT / "metrics" / "history.jsonl"

# metric name -> (table, row, column)
METRICS = {
    "finish_mae": ("model0_finish", "Ridge | base", "MAE"),
    "finish_mae_grid": ("model0_finish", "Grid (baseline)", "MAE"),
    "pace_mae": ("model0_pace", "Ridge", "MAE (% of lap)"),
    "pace_mae_baseline": ("model0_pace", "Quali gap (baseline)", "MAE (% of lap)"),
    "dnf_brier_skill": ("model0_dnf", "Logistic, recency-weighted (production)", "Brier skill"),
    "laptime_mae": ("model1_laptime", "Model 1 XGBoost", "MAE (s)"),
    "laptime_mae_baseline": ("model1_laptime", "Constant lap per driver", "MAE (s)"),
    "shape_mae": ("t3_degradation", "Polynomial d=2", "MAE (s)"),
    "shape_mae_baseline": ("t3_degradation", "Per-compound slope (baseline)", "MAE (s)"),
    "strategy_stop_count": ("strategy_backtest", "stop count matches top-10 mode", "simulator"),
    "strategy_stop_count_baseline": ("strategy_backtest", "stop count matches top-10 mode", "historical baseline"),
    "strategy_order": ("strategy_backtest", "compound order matches", "simulator"),
    "strategy_order_baseline": ("strategy_backtest", "compound order matches", "historical baseline"),
    "strategy_first_stop_error": ("strategy_backtest", "first-stop lap error (laps)", "simulator"),
    "replay_spearman": ("replay", "Model 2 structural", "Spearman vs finish"),
    "replay_spearman_grid": ("replay", "Grid order (no simulation)", "Spearman vs finish"),
    "replay_spearman_multicar": ("replay", "Multi-car simulator", "Spearman vs finish"),
    "replay_spearman_grid_all": ("replay", "Grid order (all classified finishers)", "Spearman vs finish"),
    "overtaking_pr_auc": ("overtaking", "Gradient boosting", "PR-AUC"),
    "overtaking_pr_auc_baseline": ("overtaking", "Gap-bin rate (baseline)", "PR-AUC"),
    "hmm_macro_f1": ("safety_car_hmm", "HMM, Viterbi", "macro F1"),
    "hmm_macro_f1_baseline": ("safety_car_hmm", "Threshold rule (baseline)", "macro F1"),
}

# (metric, baseline, direction): the model must be better than the baseline
BEAT_BASELINE = [("finish_mae", "finish_mae_grid", "lower"), ("pace_mae", "pace_mae_baseline", "lower"),
                 ("laptime_mae", "laptime_mae_baseline", "lower"), ("shape_mae", "shape_mae_baseline", "lower"),
                 ("overtaking_pr_auc", "overtaking_pr_auc_baseline", "higher"),
                 ("hmm_macro_f1", "hmm_macro_f1_baseline", "higher")]
# metric -> (direction, allowed worsening vs the last accepted run, "rel" or "abs")
NO_REGRESSION = {"finish_mae": ("lower", 0.05, "rel"), "pace_mae": ("lower", 0.05, "rel"),
                 "laptime_mae": ("lower", 0.05, "rel"), "shape_mae": ("lower", 0.05, "rel"),
                 "dnf_brier_skill": ("higher", 0.02, "abs"), "overtaking_pr_auc": ("higher", 0.03, "abs"),
                 "hmm_macro_f1": ("higher", 0.03, "abs")}
COVERAGE_RANGE = (0.75, 0.90)


def extract(result):
    """Headline metrics from a run_backtest() result."""
    t = result["tables"]
    m = {name: float(t[table].loc[row, col]) for name, (table, row, col) in METRICS.items()}
    m["finish_range_coverage"] = float(result["extra"]["model0_range_coverage_80"])
    return m


def last_accepted(path=HISTORY):
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    accepted = [r for r in rows if r.get("gate_passed")]
    return accepted[-1] if accepted else None


def check(metrics, previous=None):
    """Returns (passed, list of failure messages)."""
    fails = []
    for m, base, direction in BEAT_BASELINE:
        better = metrics[m] < metrics[base] if direction == "lower" else metrics[m] > metrics[base]
        if not better:
            fails.append(f"{m} {metrics[m]:.4f} does not beat baseline {metrics[base]:.4f}")
    if not metrics["dnf_brier_skill"] > 0:
        fails.append(f"dnf_brier_skill {metrics['dnf_brier_skill']:+.4f} is not above 0")
    lo, hi = COVERAGE_RANGE
    if not lo <= metrics["finish_range_coverage"] <= hi:
        fails.append(f"80% range coverage {metrics['finish_range_coverage']:.3f} outside {lo}-{hi}")
    if previous:
        for m, (direction, tol, kind) in NO_REGRESSION.items():
            old, new = previous["metrics"][m], metrics[m]
            worse = new - old if direction == "lower" else old - new
            limit = tol * abs(old) if kind == "rel" else tol
            if worse > limit:
                fails.append(f"{m} worsened from {old:.4f} to {new:.4f} (allowed {limit:.4f})")
    return not fails, fails


def append(record, path=HISTORY):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def new_record(metrics, last_race, last_race_name, n_test_races, passed, fails, version=None, git=None):
    return {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "version": version,
            "git_commit": git, "last_race": last_race, "last_race_name": last_race_name,
            "n_test_races": n_test_races, "gate_passed": passed, "gate_failures": fails, "metrics": metrics}
