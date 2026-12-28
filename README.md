# PitGenius

Formula 1 race prediction and pit-strategy engine. After qualifying it predicts each driver's finishing
position (with an 80% range), retirement risk and race pace, and recommends a pit strategy from a
multi-car race simulator. During a replayed race it makes a pit call for a chosen car at the end of
every lap, using only what was known at that moment.

Built in Python on the public [OpenF1](https://openf1.org) API (2024–2026 seasons, 71 races).
Every number below comes from a **walk-forward backtest**: each race is predicted only from the races
before it, and each result is compared with a simple baseline.

![Season page: prediction error per race, PitGenius against the starting grid](docs/screenshots/season.png)

## Results

Walk-forward over 47 test races (2025 Melbourne to 2026 Abu Dhabi):

| What is predicted | PitGenius | Baseline |
|---|---|---|
| Finishing position, mean absolute error | **2.20 places** | 2.89 (finish where you start) |
| Races where PitGenius beat the grid | **40 / 47** | |
| Finishers inside the 80% range | **84.5%** | target 80% |
| Race pace, error as % of lap time | **0.53%** | 0.64% (qualifying gap) |
| Retirement risk, Brier skill score | **+0.039** | 0 (season-to-date rate) |
| Overtakes, PR-AUC | **0.52** | 0.24 (gap bins) |
| Safety-car / VSC laps detected from lap times, macro F1 | **0.82** | 0.57 (threshold rule) |
| Multi-car race replay, Spearman with the real result | **0.85** | 0.81 (grid) |

**Live strategy engine (replays).** The engine called the exact lap of the team's real tyre stop 52% of
the time; it called 18% before its stop-timing calibration. Under safety cars it says BOX 72% of the time
when the team really stopped and 12% when the team stayed out.

**A reinforcement-learning pit policy that did not beat the engine.** It was trained in the simulator on 2024
races and showed clear gains there. On the 36 held-out races it finished 0.07 places worse than the
pre-race plan (95% CI −0.02 to +0.16). The search-based engine therefore stays in use. The full
experiment is in [`pitgenius/live/rl.py`](pitgenius/live/rl.py) and [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md).

## How it works

```
OpenF1 API ─► pull (resumable, rate-limited) ─► clean ─► Parquet store
                                                        │
                       pre-race features (grid, pace, weather, circuit history)
                                                        │
   ┌────────────────────────┬───────────────────────────┼─────────────────────────────┐
   Finishing position       Race pace / DNF risk        Tyre degradation, lap time,   Safety-car HMM,
   (Ridge + 80% range)      (Ridge / logistic)          pit loss, overtaking models   SC/VSC sampler
   └────────────────────────┴──────────────┬────────────┴─────────────────────────────┘
                                           │
              Multi-car Monte Carlo race simulator (traffic, overtakes, safety cars)
                     │                                          │
       Pre-race strategy recommendation            Live engine: lap-by-lap BOX / STAY OUT
                     │                                          │
                     └──────────── JSON ─► static website ◄─────┘
```

- **Models.** Ridge regression for finishing position and pace, a recency-weighted logistic model for
  retirements and a polynomial tyre-degradation model. XGBoost predicts lap times, gradient boosting
  predicts overtakes, and a hidden Markov model detects safety cars from lap times. Each was chosen
  against alternatives such as Huber, CART, random forests and SVMs.
- **Simulator.** Runs every car lap by lap across many vectorised scenarios, with traffic, the
  overtaking model, pit-lane queues and safety-car bunching.
- **Live engine.** At the end of each lap it rebuilds the race state from the timing feed, simulates
  every option (box now on each compound, or stay out) and returns the call with the full option list
  and a box window. Each call takes about 0.6 s.
- **MLOps.** `retrain` runs the backtest, applies a quality gate and saves a versioned model with a
  manifest (data, git commit, library versions). The gate requires each model to beat its baseline and
  rejects any regression of more than 5%. Metrics are logged to
  [`metrics/history.jsonl`](metrics/history.jsonl). An hourly `auto` job pulls each new race, retrains
  and predicts the next one.
- **Tests.** 75 `unittest` regression tests. Among them, the backtest has to reproduce the reference
  numbers exactly, and next-race predictions have to match the backtest.

## Website

A static site with no backend and no external libraries. It reads the generated JSON and has season
accuracy, per-race predictions against the results, model details and a lap-by-lap race replay with the
strategy engine's calls.

| Race prediction | Lap-by-lap replay |
|---|---|
| ![Race page](docs/screenshots/race.png) | ![Replay page](docs/screenshots/replay.png) |

## Run it

Python 3.14:

```
pip install -r requirements.txt
python -m pitgenius pull        # OpenF1 data -> data/openf1/ (resumable; free tier is 30 requests/minute, so the first pull is slow)
python -m pitgenius clean       # -> data/clean/ (CSV) + Parquet copies
python -m pitgenius backtest    # walk-forward backtest of every model -> outputs/ (1-2 minutes)
python website/build_data.py    # outputs/ -> website/data/
cd website && python -m http.server 8765   # open http://127.0.0.1:8765
```

Data, generated outputs and saved models are not stored in git. The commands above rebuild them.

<details>
<summary>All commands</summary>

```
python -m pitgenius store                       # rebuild the Parquet copies only
python -m pitgenius retrain                     # backtest + quality gate + save models/<version> + log metrics/history.jsonl
python -m pitgenius pull-upcoming               # after qualifying: next race weekend -> data/openf1/upcoming/
python -m pitgenius predict <folder>            # predict that race with the saved models -> outputs/upcoming/
python -m pitgenius auto [--dry-run]            # race-weekend automation: does whatever is due (run hourly)
python -m pitgenius replay 2025_montreal [--speed 60]   # replay a stored race as a lap-by-lap feed
python -m pitgenius replay 2025_montreal --screen 10    # timing screen every 10 laps (order, gaps, tyres, race status)
python -m pitgenius replay 2025_montreal --driver VER   # the live strategy engine's pit call for one car, lap by lap
python -m pitgenius replay 2025_montreal --export       # replay for the website's Replay page
python -m pitgenius evaluate-live               # engine calls vs real team decisions (~26 min on 14 processes)
python -m pitgenius train-rl [--rounds 3]       # train the RL pit-stop policy in the simulator (~4 min)
python -m pitgenius evaluate-rl                 # RL policy vs the plan and vs team decisions
python -m unittest discover -s tests -t . -v    # regression tests (need the pulled data)
```

To run `auto` every hour on Windows: `powershell -ExecutionPolicy Bypass -File scripts\schedule_windows.ps1`
(`-Unregister` removes it).

</details>

## Repository layout

| Path | What |
|---|---|
| [`pitgenius/`](pitgenius/) | the package: `dataset.py` (features), `models/` (one module per model), `simulator.py` (strategy), `racesim.py` (multi-car simulator), `pipeline.py` (backtest), `retrain.py` / `registry.py` / `history.py` (versioned models, quality gate), `predict.py` (next race), `ingest/` (OpenF1 pull and cleaning) |
| [`pitgenius/live/`](pitgenius/live/) | lap-by-lap work on replayed races: `feed.py` (race feed), `state.py` (race state, online safety-car detection), `engine.py` (live pit calls), `evaluate.py` (calls vs teams), `rl.py` (RL policy) |
| [`tests/`](tests/) | regression tests and the reference outputs they compare against |
| [`website/`](website/) | static site |
| [`PROJECT_CONTEXT.md`](PROJECT_CONTEXT.md) | full engineering log: plan, every result, decisions and their reasons |

## Background

PitGenius began as university coursework, a team notebook. I then rebuilt it alone as a tested Python
package and added the multi-car simulator, the live strategy engine, the RL experiment, automation and
the website.

## Data and licence

Code: [MIT licence](LICENSE). Data from [OpenF1](https://openf1.org), used under its non-commercial
terms; the MIT licence covers the code only, not the data. This is an unofficial fan project, not
associated with Formula 1, the FIA or any team.
