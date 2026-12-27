# PitGenius

Pre-race Formula 1 predictions (finishing position with an 80% range, retirement risk, race pace)
and pit-strategy simulation, built on the public [OpenF1](https://openf1.org) API. Unofficial fan
project, not associated with Formula 1. Non-commercial use only (OpenF1 terms).

Progress, decisions and reference results: [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md).

## Setup

Python 3.14 with the pinned libraries:

```
pip install -r requirements.txt
```

## Commands (from the project folder)

```
python -m pitgenius pull        # raw OpenF1 data -> data/openf1/ (resumable; ~30 requests/minute)
python -m pitgenius clean       # data/openf1/ -> data/clean/ (CSV) + Parquet copies
python -m pitgenius store       # rebuild the Parquet copies only
python -m pitgenius backtest    # walk-forward backtest of every model -> outputs/ (1-2 minutes)
python -m pitgenius retrain     # backtest + quality gate + save models/<version> + log metrics/history.jsonl
python -m pitgenius pull-upcoming               # after qualifying: next race weekend -> data/openf1/upcoming/
python -m pitgenius predict <folder>            # predict that race with the saved models -> outputs/upcoming/
python -m pitgenius auto [--dry-run]            # race-weekend automation: does whatever is due (run hourly)
python -m pitgenius replay 2025_montreal [--speed 60]   # replay a stored race as a lap-by-lap feed (ticker)
python -m pitgenius replay 2025_montreal --screen 10    # timing screen every 10 laps (order, gaps, tyres, race status)
python -m pitgenius replay 2025_montreal --driver VER   # the live strategy engine's pit call for one car, lap by lap
python -m pitgenius replay 2025_montreal --export       # replay for the website's Replay page (then python website/build_data.py)
python -m pitgenius evaluate-live                       # evaluate the live engine's calls against team decisions (~26 min on 14 processes)
python -m pitgenius train-rl [--rounds 3]               # train the RL pit-stop policy in the multi-car simulator -> models/rl/policy.pkl (~4 min)
python -m pitgenius evaluate-rl                         # RL policy vs the plan (simulator) and vs team decisions (replay) -> outputs/rl_eval/
python website/build_data.py    # outputs/ -> website/data/
python -m unittest discover -s tests -t . -v    # regression tests (backtest reproduces the reference; next-race mode matches it)
```

## Layout

| Path | What |
|---|---|
| `pitgenius/` | the package: `dataset.py` (loading, features), `models/` (one module per model), `simulator.py` (strategy + replay), `pipeline.py` (backtest), `retrain.py` / `registry.py` / `history.py` (versioned models, metric history, quality gate), `predict.py` (next race), `outputs.py` (JSON), `ingest/` (pull, clean), `store.py` (Parquet) |
| `metrics/history.jsonl` | one line per `retrain`: headline metrics and the quality-gate result (in git) |
| `models/` | saved model versions, `registry.json` lists them (not in git) |
| `pitgenius/live/` | Project A (lap-by-lap decisions) on replayed races: `feed.py` (time-ordered race feed), `state.py` (race state, online safety-car detection), `engine.py` (live pit-stop calls and box windows by search in the multi-car simulator, re-decided mid-lap when a safety car is called), `export.py` (replays for the website), `evaluate.py` (engine calls vs team decisions), `rl.py` (reinforcement-learning pit-stop policy, an experiment: no gain over the plan on the test races), `rl_eval.py` (its evaluation) |
| `scripts/schedule_windows.ps1` | registers the hourly `auto` task in Windows Task Scheduler |
| `tests/` | regression test and the reference outputs it compares against |
| `website/` | static site reading the JSON outputs |
| `coursework/` | the original coursework notebook material, report, figures and old scripts |
| `data/`, `outputs/` | data and generated files (not in git) |

After each race: `pull`, `clean`, `retrain`. After the next qualifying: `pull-upcoming`, `predict <folder>`.
`python -m pitgenius auto` does both automatically when they are due (6 h after a race; 1 h after qualifying,
and again within 3 h of the start for grid penalties) and rebuilds the website data. To run it every hour:
`powershell -ExecutionPolicy Bypass -File scripts\schedule_windows.ps1` (`-Unregister` removes it). Log: `logs/auto.log`.
