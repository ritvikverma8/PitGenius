"""Retrain: backtest -> quality gate -> save versioned models -> record metrics.

    python -m pitgenius retrain              # after each race (after pull + clean)

1. Runs the full walk-forward backtest (and writes outputs/ unless write=False).
2. Checks the quality gate (history.check): models beat their baselines, range coverage is sane,
   and nothing regressed much since the last accepted run.
3. If the gate passes (or force=True), fits every production model on all completed races and
   saves them as a new version in models/ (registry.save). `predict` then uses that version.
4. Appends the metrics and the gate result to metrics/history.jsonl, pass or fail.
"""
from . import history, registry
from .pipeline import run_backtest


def retrain(write=True, last_race=None, force=False, models_dir=registry.MODELS_DIR,
            history_path=history.HISTORY, log=print):
    """Returns {"version", "gate_passed", "gate_failures", "metrics"}; version is None if not saved."""
    result = run_backtest(write=write, last_race=last_race, log=log)
    d = result["data"]
    metrics = history.extract(result)
    previous = history.last_accepted(history_path)
    passed, fails = history.check(metrics, previous)
    if previous:
        log(f"gate: compared with {previous['version'] or 'run'} of {previous['timestamp']} "
            f"(last race {previous['last_race']})")
    for f in fails:
        log(f"gate FAILED: {f}")

    version = None
    if passed or force:
        models = registry.train_final(d, result["m0"], result["start_choices"])
        gate = {"passed": passed, "failures": fails, "forced": bool(force and not passed)}
        version = registry.save(models, d, metrics, gate, models_dir)
        log(f"saved models {version} -> {models_dir / version} (predicts race_order {models['r_next']})")
    else:
        log("models NOT saved (gate failed); `predict` keeps using the previous version. "
            "Use --force to save anyway.")

    last = d.races.sort_values("race_order").iloc[-1]
    record = history.new_record(metrics, int(last.race_order), f"{int(last.year)} {last.circuit}",
                                len(d.test_orders), passed, fails, version, registry.git_commit())
    history.append(record, history_path)
    log(f"metrics appended to {history_path}")
    return {"version": version, "gate_passed": passed, "gate_failures": fails, "metrics": metrics}
