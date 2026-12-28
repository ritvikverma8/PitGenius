# PitGenius: project context and progress log

Living file. Read this first in any new session; update it whenever something changes.
Newest log entries at the top of the change log.

## 1. What the project is

PitGenius predicts Formula 1 races after qualifying (finishing position with an 80% range,
P(DNF), race pace) and recommends pit strategies with a Monte Carlo simulator.

- **Project B** (pre-race predictions + strategy): built as coursework (submitted Nov 2026), now
  being turned into a real product.
- **Project A** (live, lap-by-lap pit-wall decisions): **in scope**, Phase 5.
- Solo developer (Ritvik). Coursework team is no longer involved.

## 2. Plan and status

| Phase | Step | Status |
|---|---|---|
| 1 Foundation | 1. Check OpenF1 live-data access | done (see section 5) |
| | 2. Repository setup (git, archive coursework) | done; first commit `f735340` (local only, no remote; coursework not versioned) |
| | 3. Refactor notebook into `pitgenius/` package, reproduce the notebook's numbers | done: 44/44 prediction files byte-identical, 62 s vs 4-5 min |
| | 4. Walk-forward backtest as an automatic test | done: `tests/test_backtest.py` (4 tests, about 1 min) |
| | 5. Local storage (Parquet) with incremental, resumable pulls | done: Parquet store; puller resumable via manifest (pull not re-run since the move) |
| 2 Project B for real races | 6. Next-race prediction mode (official grid, forecast weather, new-circuit fallbacks) | done: `pull-upcoming` + `predict`; replaying past races gives identical driver predictions (`tests/test_predict.py`); `pull-upcoming` cannot be tested live until the 2027 season |
| | 7. Retrain + versioned models + metric history | done: `retrain` (backtest, quality gate, `models/<version>/`, `metrics/history.jsonl`); `predict` uses the saved version; first version `r071-20261208T065534` |
| | 8. Scheduled automation on race weekends | done: `auto` command + website "Next race" page; Task Scheduler script written, **not registered yet** (user to decide); first live run possible at the 2027 season opener |
| 3 Website | 9. Dashboard pages | **basic local site done** (`website/`) |
| | 10. Deploy | not decided (local only for now) |
| 4 Fix weaknesses | 11. Start-tyre / compound-order term | done: learned start cost per compound (logit on top-10 start choices, walk-forward); compound order 0.056 -> 0.333 (= historical baseline) |
| | 12. Tyre-set availability | done in aggregate form: learned stint starting tyre ages (first vs later stint, per compound); per-driver set tracking deferred to step 13 |
| | 13. Multi-car simulator (overtaking model + Model 3) | done: `racesim.py`; multi-car replay beats the grid (0.848 vs 0.809); as a pre-race forecast it adds nothing to Model 0a, so Model 3 is not needed; undercut explains only ~2 of the ~8 laps of late first-stop bias |
| | 14. Re-test replay vs grid | done within step 13: multi-car replay Spearman 0.848 vs grid 0.809 (47 races; 95% CI of the difference above 0) |
| 5 Project A (**replay only**: no OpenF1 paid tier, decided 2026-12-09) | 15. Replay feed | done: `pitgenius/live/feed.py`, `python -m pitgenius replay <race>` |
| | 16. Live race state + online HMM | done: `pitgenius/live/state.py`; online SC/VSC macro F1 0.688 (0.724 with one lap of hindsight; offline Viterbi 0.815); `replay <race> --screen N` |
| | 17. Live strategy engine (search in the multi-car simulator) | done: `pitgenius/live/engine.py`, `replay <race> --driver VER`; ~0.6 s per call; quality of the calls is measured in step 19 |
| | 18. Live view | done: `pitgenius/live/export.py` (`replay <race> --export`), website Replay page (`#/replay/<race>[/<lap>]`) |
| | 19. Replay evaluation | done: `pitgenius/live/evaluate.py`, `python -m pitgenius evaluate-live`; the engine stopped too late (no BOX call before the team's first stop in 75% of cars). Fixed by the stop-timing calibration (below): exact-lap matches 18% -> 52%. Engine v3 (below): safety-car response now tells stop from stay (BOX 72% when the team stopped, 12% when it stayed; was 17% / 17%); early calls only partly fixed (first-stop median -7 -> -5 laps); calls now carry a box window |
| | 20. Reinforcement-learning pit-stop policy, trained in the multi-car simulator, compared with step 17 | done 2026-12-27 (no gain out of sample; engine stays, see section 6) |
| 6 Polish | 21. Improve the frontend (website) | restyle done 2026-12-27 (timing-sheet layout, dark black/white/red); new features to be agreed |
| | 22. Model cards, README, write-up | README rewritten for GitHub 2026-12-27 (results, architecture, screenshots in `docs/screenshots/`); model cards and write-up not started |

### Further improvements (not scheduled; build only when the owner picks one)

- Track map on the Replay page (added 2026-12-27). Cars drawn on the circuit outline next to the running
  order, in the site's look (thin grey track line, small dots with driver codes, red for the driver
  selected in the strategy engine). Two ways, choice open:
  - real positions: pull OpenF1 `location` (free tier, non-commercial) for the engine-call drivers of
    each replay (3 at Imola and Montreal, 4 at Yas Marina), thinned to about 1 point per second (a few
    hundred KB per replay); cars move with the smooth lap slider, showing pit entries and safety-car
    bunching;
  - gap-based positions: one lap of `location` per circuit for the outline only; cars placed from gap to
    leader and lap time; lighter, but only exact at lap ends.
  Also open: engine-call drivers only, or all 20 cars with them highlighted. No location data is stored
  yet.
- Replay: tyre-stint chart for every driver; box window drawn on the race-status strip.
- Race page: gap chart; predicted vs actual finishing order (slope chart); team filter on the driver
  table.
- Season page: accuracy by circuit and by conditions (wet / dry, safety car / none).
- Method page: strategy-engine results (step 19 engine vs teams, step 20 RL vs plan) as tables.
- Print layout (hide the header and footer; a race page prints as a clean sheet).

Deadline set by user: basic website (everything except Phase 5) wanted by Tue 8 Dec 2026;
agreed realistic scope was the local website first, then Phase 1.

## 3. Reference numbers (reproduced exactly by the package; checked by `tests/test_backtest.py`)

Walk-forward, 44 test races (race_order >= 25, 2025 Melbourne onward), seed 42. The strategy rows of
the test reference were updated deliberately in step 11; everything else is still the notebook's output.

| Model | Metric | Value | Baseline |
|---|---|---|---|
| 0a finishing position (Ridge, base features) | MAE | 2.225 | grid 2.898 |
| 0a 80% range | coverage | 0.843 | target 0.80 |
| 0b race pace (Ridge, recency 24) | MAE % of lap | 0.529 | quali gap 0.636 |
| 0c DNF (logistic, recency 12) | Brier skill vs season-to-date | +0.040 | 0 |
| 1 lap time (XGBoost shape) | MAE s | 1.673 | constant lap 1.787 |
| 2 degradation (poly d=2, per-track terms in fit) | lap-shape MAE s | 0.535 | per-compound slope 0.836 |
| Strategy backtest | stop count / first-stop error | 0.697 / 5.55 laps after the stop-timing calibration (step 11: 0.636 / 8.02; step 12: 0.667 / 8.92; step 13: 0.697 / 8.91) | historical 0.576 / 6.61 |
| Strategy backtest | compounds used / compound order | 0.697 / 0.030 (step 11: 0.667 / 0.364; step 12: 0.788 / 0.515) | historical 0.727 / 0.364 |
| Replay | Spearman (structural engine) | 0.576 (0.561 after step 13's drive-through fix) | grid 0.785 |
| Replay, multi-car (step 13) | Spearman / position MAE, all classified finishers | 0.846 / 1.93 | grid 0.811 / 2.58 |
| Overtaking (gradient boosting) | PR-AUC / ROC AUC | 0.525 / 0.905 | gap bins 0.235 / 0.824 |
| HMM safety-car detection (Viterbi) | macro F1 | 0.812 | threshold rule 0.569 |

## 4. Decisions (do not reopen without reason)

- Production models: 0a Ridge, 0b Ridge, 0c recency-weighted logistic, Model 2 (degree 2,
  per-track terms used only during fitting), Model 1 XGBoost, Model 4 pit-loss table,
  SC/VSC sampler, strategy simulator, overtaking GB, safety-car HMM. Model 3 kept for the
  multi-car simulator (Phase 4).
- Dropped from production (kept in `coursework/` as evidence): Huber, CART, random forest,
  SVM, Bayesian logistic, LDA, recency-weighted Ridge variant, polynomial degree sweep,
  Bayesian linear, practice long-run pace, circuit clustering, per-track terms in prediction.
- Simulator is a strategy-comparison tool, not a finishing-order predictor (Model 0a does that).
- Website: static, reads JSON only; no backend. Local first, deployment decided later.
- OpenF1 use must stay non-commercial (see section 5).

## 5. Facts established

- **OpenF1 access** (checked 6 Dec 2026, openf1.org, /docs, /auth.html, /contact):
  - Historical data: free, no authentication, 3 req/s and 30 req/min.
  - Live data: paid "Sponsor" tier, EUR 9.90/month, OAuth2 token (1 h expiry); MQTT
    (mqtt.openf1.org:8883), WebSocket (wss://mqtt.openf1.org:8084/mqtt) or REST; about 3 s
    latency; 6 req/s, 60 req/min. "Live" = 30 min before to 30 min after a session.
  - From 2026, pit `stop_duration` may be missing live (filled within hours).
  - Terms: intended for non-commercial use and fan engagement; paid tiers are labelled
    "Personal use"; credit appreciated, not required; contact OpenF1 for other use.
- Data on disk: 71 races 2024-2026, the full 2026 season to Abu Dhabi (race_order 71; Las Vegas 69,
  Lusail 70, Abu Dhabi 71 pulled 2026-12-08). Re-cleaning left races 1-68 byte-identical.
- Current full backtest (47 test races, race_order 25-71): Model 0a MAE 2.204 vs grid 2.891
  (better in 40/47 races), coverage 0.845; pace 0.530%; DNF Brier skill +0.039; lap time 1.745 s;
  lap shape 0.536 s; strategy stop count 0.611, first-stop error 8.08 laps; replay Spearman 0.556;
  overtaking PR-AUC 0.523 / ROC AUC 0.902; HMM macro F1 0.815. The regression test stays pinned to
  race 68 (section 3), so new races do not break it.
- New race-control wording seen in the 2026 pull: "SAFETY CAR THROUGH THE PIT LANE" (2x); not a
  deploy/end message, so the SC period rule is unaffected.
- Environment: Python 3.14, pandas 2.3, numpy 2.4, scikit-learn 1.9, xgboost 3.4, pyarrow
  available; no pytest (tests use unittest); git 2.53.

## 6. Repository layout and commands

| Path | What |
|---|---|
| `PROJECT_CONTEXT.md` | this file |
| `README.md`, `requirements.txt` | project overview for GitHub (results vs baselines, architecture, screenshots, commands); pinned library versions |
| `LICENSE` | MIT, covers the code only (not OpenF1 data) |
| `docs/screenshots/` | website screenshots used by the README (1440 px, taken from the local site) |
| `pitgenius/config.py` | paths and constants (seed 42, test window from race_order 25, ...) |
| `pitgenius/common.py` | decay weights, model fitting, Ridge pipeline, Spearman, race-level bootstrap, position scoring |
| `pitgenius/dataset.py` | loads cleaned tables (Parquet if fresh, else CSV) and builds all pre-race features |
| `pitgenius/models/` | `finishing` (0a), `pace` (0b), `dnf` (0c), `pitloss` (4), `degradation` (2), `laptime` (1), `position` (3), `overtaking`, `safety_car` (HMM) |
| `pitgenius/simulator.py` | strategy optimiser, strategy backtest, single-car replay |
| `pitgenius/racesim.py` | multi-car race simulator (traffic, overtaking, safety cars), multi-car replay |
| `pitgenius/pipeline.py` | `run_backtest()`: runs everything in the notebook's order |
| `pitgenius/outputs.py` | writes `outputs/predictions/*.json` and `outputs/results_summary.json` |
| `pitgenius/ingest/` | `pull.py` (was `openF1_dataPull.py`), `clean.py` (was `openf1_cleaning.py`) |
| `pitgenius/store.py` | Parquet copies of `data/clean/` (laps 28.4 MB CSV -> 3.5 MB) |
| `pitgenius/retrain.py`, `registry.py`, `history.py` | retrain command; versioned model store; metric history and quality gate |
| `metrics/history.jsonl` | metric history (in git) |
| `models/` | saved model versions + `registry.json` (not in git) |
| `pitgenius/automation.py`, `scripts/schedule_windows.ps1` | race-weekend automation; hourly Task Scheduler registration |
| `tests/` | `test_backtest.py`, `test_predict.py`, `test_registry.py`, `test_automation.py`, `test_racesim.py`, `test_feed.py`, `test_state.py`, `test_engine.py`, `test_export.py`, `test_live_eval.py` + `reference/` (the notebook's outputs) |
| `website/` | static site; reads `website/data/site_data.js` built from `outputs/` |
| `coursework/` | notebook-era material: report PDF, guide, graphs, old scripts, legacy FastF1 data, stale outputs |
| `PitGenius_Models_0_3.ipynb` | coursework notebook (still at the root; it has the algorithm comparisons; no longer needed for outputs) |
| `data/`, `outputs/`, `f1_cache/` | not in git (`f1_cache/` is the obsolete FastF1 cache, 87 MB, safe to delete) |
| `JFLAP_*` | unrelated to PitGenius; left in place and ignored by git |

Commands (project folder): `python -m pitgenius pull | clean | store | backtest | retrain | pull-upcoming | predict | auto`,
`python website/build_data.py`, `python -m unittest discover -s tests -t . -v`.

Notes for the next steps:
- The package keeps only production models; the algorithm comparisons (Huber, CART, SVM, ...)
  remain in the coursework notebook. `results_summary.json` therefore has fewer tables than the
  notebook's; the website only uses the production rows.
- `pull.py` default delay raised from 0.6 s to 2.1 s per call (OpenF1 free tier: 30 requests/min).
- Parquet returns None for missing text values where CSV gives NaN; `dataset._read` normalises this.
- Next-race mode (step 6): `pitgenius/ingest/upcoming.py` (pull + build rows with empty results) and
  `pitgenius/predict.py` (appends the race, runs the same walk-forward functions for it, writes
  `outputs/upcoming/<race>.json` with `status: upcoming`, `dnf: null`). Pre-race unknowns: lap count
  = last race at the circuit (`--laps` for new circuits); track temperature = qualifying weather,
  else circuit history; rain assumed dry. The starting grid is re-fetched on every `pull-upcoming`
  because penalties can change it. Weekend workflow: after qualifying run `pull-upcoming`, then
  `predict <folder>`; after the race run `pull`, `clean`, `backtest`.
- `dataset.load(last_race=..., upcoming=...)`: run "as of" any race, or with an upcoming race added.
- Step 7: `pitgenius/retrain.py` runs the backtest, then `history.check` (quality gate), then
  `registry.train_final` + `registry.save` and appends to `metrics/history.jsonl` (pass or fail).
  Gate: 0a/0b/Model 1/Model 2/overtaking/HMM must beat their baselines, DNF Brier skill > 0,
  80% range coverage 0.75-0.90, and no gated metric worse than the last accepted run by more than
  5% (MAEs) or 0.02-0.03 (skill, PR-AUC, F1). Strategy and replay are logged, not gated. A failed
  gate saves no models (exit code 1) unless `--force`.
- Saved version = `models/<r###-UTCtimestamp>/models.joblib` + `manifest.json` (data, git commit,
  library versions, gate, metrics). It holds 0a + its 80% range offsets, 0b, 0c, Model 2, the pit-loss
  stops (used by `predict`) and Model 1, overtaking GB and the HMM parameters (for Project A). Each fit
  equals the walk-forward fit for the next race, so saved and fresh predictions are identical
  (`tests/test_registry.py`). `predict` falls back to a fresh fit when the latest version is for a
  different race (e.g. replays) or `--fresh` is given; the output records `race.model_version`.
- Step 8: `pitgenius/automation.py`. `plan()` (pure, unit-tested) reads the OpenF1 calendar, the races
  in data/clean and `data/automation_state.json`: `after_race` when a race ended > 6 h ago and is not on
  disk (pull with all seasons 2024..now, clean, Parquet, retrain, website data; stops if any pull call
  failed; gives up on a race after 5 attempts); `predict` 1 h after qualifying and once more within 3 h
  of the start (pull-upcoming, predict with the saved models, website data); otherwise idle (one API
  call). Lock file `data/automation.lock` (stale after 2 h); log `logs/auto.log` (not in git). If the
  retrain gate fails, predictions fall back to a fresh fit and the log says so.
- Website: `build_data.py` adds `upcoming` (newest `outputs/upcoming/*.json` for a race not yet on disk);
  season page shows a "Next race" banner, `#/next` shows the prediction (no result columns).
- Puller default seasons are now 2024..current year (was fixed 2024-2026).
- Checked end to end with a fake 2027 race (copy of Abu Dhabi with an unused session key): saved
  models used, prediction written, website rebuilt; the fake files were deleted afterwards.
- Step 11: the simulator ran every car alone in clean air and the best Hard-start and Medium-start plans
  were usually < 0.6 s apart, so it recommended H-M in most races while the top 10 start on Mediums.
  `simulator.fit_start_penalty` learns a start cost per compound (Medium = 0) by maximum likelihood:
  P(start c) proportional to exp(-(best simulated cost of a c-start plan + cost_c) / tau), trained on the top-10
  start shares of every earlier simulated race from race_order 8 (`START_FIRST`; pre-test races are
  computed without penalty), weak L2 towards 0. Added to every plan by its first compound. On 71 races:
  Soft +3.7 s, Hard +10.9 s, tau 5.9 s (stable from the first test race: Hard 12-14 s). Each
  recommendation's JSON now has `cost_by_start` and `start_penalty`. Saved versions store
  `start_penalty`; the fresh `predict` path recomputes it (about 25 s more). Recency weighting
  (half-life 12/24) made no difference. Start compound alone: 25% -> 75% match, equal to "always the
  usual start" (Soft starts are not explained by simulated cost). 47-race results: stop count 0.611,
  compounds 0.667, order 0.056 -> 0.333 (= historical), first-stop error 8.08 -> 8.03 laps. On the
  44-race reference: order 0.030 -> 0.364, compounds 0.697 -> 0.667, first-stop error 7.65 -> 8.02.
- Step 12: race stints mostly start on new tyres (87% of first stints; Medium 92%), but the simulator
  assumed a 2-lap-old first set and new sets afterwards. Later stints are on used sets 15-21% of the
  time for H/M and 49% for S, median age 3 laps (practice/qualifying scrubs). `simulator.tyre_ages(d, r)`
  gives the mean starting age per compound for first and later stints from earlier dry races
  (71 races: first H 0.14 / M 0.17 / S 0.80; later H 1.25 / M 1.39 / S 2.01); `recommend(ages=...)`
  uses them (fractional ages by interpolation; `ages=None` keeps the old assumption, reproduced
  exactly). 47 races: stop count 0.611 -> 0.639, compounds 0.667 -> 0.778 (beats historical 0.694),
  order 0.333 -> 0.472 (beats historical 0.333; better in 5 races, worse in 0), first-stop error
  8.03 -> 9.03 laps (worse in 21 races, better in 7). The simulator already pitted ~5.7 laps later
  than the top 10 (signed); new starting tyres lengthen the first stint to +8.1. Cause: no undercut /
  traffic in a single-car simulator -> to address in step 13. Adopted because the tyre model is
  more realistic and 3 of 4 checks improve. Per-driver set tracking would need FP3, qualifying and
  sprint stints (not pulled; ~280 calls) and only helps once plans are per driver (step 13).
- Step 13: `pitgenius/racesim.py`, multi-car lap-by-lap simulator, vectorised over scenarios. Free-air lap =
  pole x track prior x (1 + pace/100) + Model 2 tyre cost + pit loss + noise (0.3 s). Green laps: cars
  within 3 s that would catch the car ahead pass with the overtaking model's probability, else are held
  0.2 s behind; two cars pitting on the same lap queue. SC: same slow lap, gaps kept for 2 laps, then
  halved towards 1 s per lap (measured: gaps barely change for 2-3 SC laps); VSC: equal slow lap.
  Lap 1 from the grid with median lap-1 gaps (earlier races). Constants measured from data (SC lap
  x1.45, VSC x1.24). Not modelled: blue flags, lap-1 incidents, team orders, opportunistic SC stops.
  - Drive-through fix (`dataset._tyre_stops`, column `pits.tyre_stop`): 238 of 2434 pit entries were
    not tyre stops (SC led through the pit lane, e.g. Montreal 2025 laps 66-69, Monaco/Baku 2026;
    drive-through penalties). Detected as same compound + rising tyre age across the pit lap (OpenF1
    starts the new stint on the in-lap or out-lap, so both boundaries are checked). Used by pit loss,
    the top-10 "actual" strategies and both replays. Effect (47 races): stop count 0.639 -> 0.667,
    first-stop error 9.03 -> 9.01; historical baseline stop count 0.528 -> 0.556.
  - Pit-table `lap_number` p = the in-lap: the car pits at the end of lap p (the simulator's convention).
  - Multi-car replay (real strategies, safety cars and retirements; pre-race pace; from the grid):
    47 races Spearman 0.848 vs grid 0.809, position MAE ~1.9 vs ~2.6. Bugs found on the way: phantom
    stops (above) and instant SC bunching (made the "cheap stop under SC" impossible; Silverstone 2026).
  - Pre-race forecast (all cars on the recommended plan, 100 SC scenarios): alone MAE 2.73 vs grid 2.89;
    added to Model 0a as a feature: 2.203 vs 2.204 (CI +-0.02) -> not used; Model 0a stays the headline
    and Model 3 is no longer needed (code still in place; tidy in Phase 6).
  - Best-response first stop (each top-10 car tries its first stop at -12..+6 laps around the plan,
    others on the plan): moves stops ~2 laps earlier, first-stop error 9.0 -> 8.0 laps (historical 6.5),
    expected gain 0.12 places. Teams stop ~8 laps earlier than the plan, so the undercut is a small part;
    the rest is likely Model 2 underestimating early-stint wear or team caution. Not wired into outputs
    (adds ~2 min per backtest); `racesim.best_first_stop` kept for Phase 5's live strategy engine.
  - `simulator.sample_status` extracted from `recommend` (identical draws, checked).
  - Backtest now ~75-90 s (multi-car replay +16 s). Website Method page: replay card shows the
    multi-car replay; the race count is data-driven.
- Project A without the paid tier (decided 2026-12-09): OpenF1 data is locked from 30 min before to
  30 min after a session on the free tier, so Project A is built as a replay system on stored races
  (same interface a live feed would use, so a live source could be added later). F1's own live-timing
  stream (used by FastF1) is free but unofficial with unclear terms: not used unless the user decides so.
- Step 15: `live/feed.py`. `Feed` interface (iterate `Message(t, kind, data)` in time order, `info`);
  `ReplayFeed(d, race_order, speed=None)` builds every message from stored tables with the time it
  would have been known: `race_start` (grid), `lap` (at the line crossing ending the lap = next lap's
  start, else start + duration), `pit` (in-lap end + lane time; `tyre_change` false for drive-throughs),
  `race_control` (SC/VSC/RED deployed/ending from events), `retirement` (one typical lap after the
  car's last lap), `result` (last; evaluation only). In-laps are relabelled with the tyre actually on
  the car (OpenF1 sometimes labels the in-lap with the next stint, which would reveal the new tyre a
  lap early). `find_race` accepts a race_order or a name like `2026_yas-marina-circuit`; `ticker()`
  prints a readable feed. All 71 races build (3.4 s total); 207 of 79,792 laps have no time and are
  skipped. `tests/test_feed.py` (7 tests: order, completeness, no early tyre info, pits after
  in-laps, Montreal 2025 drive-throughs vs the four real late stops, retirements = results).
- Step 16: `live/state.py`. `RaceState(hmm_params).update(message)` keeps each car (laps, line
  crossings, last lap, compound, tyre age, stint, tyre stops, compounds used, in pit, retired), the
  running order (laps completed, then last crossing time), gap/interval at the same timing line
  ("+n laps" for lapped cars), the official status from race control (SC/VSC/RED; "ending" = GREEN)
  and an estimated status from lap times: the safety-car HMM (`hmm_params(d, r)` fits it on races
  before r only) run as a forward filter. A lap is summarised once 80% of running cars (min 5) have
  completed it; the median-lap reference is the running median of per-lap medians (the race median is
  not known live). One lap later each lap gets a `confirmed` status (one-step smoothing).
  Evaluation on the 43 test races (race_order >= 25 with SC data): online macro F1 0.688 (SC 0.623,
  VSC 0.469), confirmed 0.724, offline Viterbi 0.815, simple online threshold rule 0.571; 60 SC/VSC
  periods, 95% detected, delay in laps {0: 39, 1: 8, 2: 6, 3: 2, 4: 1, 5: 1}; final running order vs
  classification Spearman 0.992 mean (min 0.886); 2.7 s for all races. Official race-control messages
  are what the strategy engine should use; the estimate is a fallback/check. `snapshot()` (dict) and
  `format_snapshot()` (text timing screen); `tests/test_state.py` (5 tests: final order, stops = tyre
  stops, Montreal late SC official + detected, confirmed one lap later, lead-lap gaps ordered).
- Step 17: `live/engine.py`. `context(d, r)` builds the pre-race models for race r from earlier races
  (Model 0b pace, Model 2, Model 4 pit loss, overtaking model, tyre-age caps, safety-car scenarios);
  `Engine(ctx).decide(state, driver)` is called when the car completes lap L and answers "box at the
  end of lap L+1 (which tyre) or stay out", with the full option list. Method: every car's present
  from the race state (cars not yet at lap L projected forward; slow-lap excess of the chosen car
  added under SC/VSC; a car just after its in-lap still has OUT_SHARE = 0.81 of its pit loss to come:
  green tyre stops lose +4.3 s on the in-lap and +18.6 s on the out-lap, medians); every other car on
  its cheapest single-car plan from its own state; the chosen car's candidates (best plan per first-stop
  lap in the next 15, best box-now per compound, best no-more-stops, best overall) run in the
  multi-car simulator from lap L (`racesim.Start`) with 40 safety-car scenarios conditioned on now and
  common random numbers (`simulate(crn=K)`; old random stream kept when crn = 1, so step 13 numbers are
  unchanged). Call = best expected position; ties (within 0.02) by expected margin to the best other car.
  Plans: 0-2 more stops, two-compound rule (waived if wet tyres used), every set within the 95th
  percentile of stint-end tyre age (relaxed if nothing fits), at least 6 laps between future stops.
  Live pace: lap time - Model 2 tyre cost - field median of that lap, skipping lap 1, in/out-laps,
  laps started within 1 s of another car, slow laps; median of the last 20 such laps, shrunk to the
  pre-race pace with k = 5 laps of prior weight. Chosen on 36 dry test races (rest-of-race pace MAE,
  s/lap): after lap 10 / 20 / 35: pre-race 0.360 / 0.366 / 0.407, updated 0.297 / 0.279 / 0.309.
  Bugs found while checking: lap 1 treated cars that had not finished lap 1 as retired (no calls on
  lap 1 now); green-lap projection under a safety car put cars behind ~30 s too early; ties went to
  "box now" when the car won in every scenario. Seen on replays: Abu Dhabi 2026 Norris box call on laps
  29-30 (team: 31); Imola 2025 Verstappen: boxing is cheap early in the SC period and costs more as the
  field bunches. Known limits: other cars' plans inherit the late first-stop bias of Model 2 (teams
  stop ~8 laps earlier than the plan, step 13), no rival reaction, no red-flag tyre change, no call on
  wet tyres. `tests/test_engine.py` (9 tests). RaceState now also keeps per-lap tyres, stop in-laps and
  the lap the current race status began.
- Step 18: live view as a replay page on the static site (no server needed, works from file://).
  `python -m pitgenius replay <race> --export [--drivers VER,NOR | all | none]` writes
  `outputs/replays/<year>_<circuit>.json` (same ids as the race pages): one timing screen per lap
  (taken when every running car has completed the lap, or just before the leader completes the next
  one, so lapped cars do not hold it up), the status history (official, estimated, confirmed), and
  for the chosen drivers (default: top 3 on the grid) the engine's call each lap (top 6 options) and
  the team's real stops. ~100-140 s per race with 3-4 drivers (engine calls), ~3 s without; ~270 KB.
  `website/build_data.py` writes one `website/data/replays/<id>.js` per replay (loaded by a script
  tag only when the page opens) and an index in `site_data.js`. Page: play/pause, lap slider, speed
  (1/2/4 laps per second), official vs estimated status badges with the HMM probabilities, a status
  strip for the whole race, the running order (gap, interval, tyre and age, stops, compounds used,
  PIT/OUT), and the engine panel (call, plan, box-now vs stay-out, options, and a chart of expected
  position by lap with the engine's box calls and the team's real stops). Race pages link to their
  replay. Exported now: Imola 2025, Montreal 2025, Abu Dhabi 2026. Checked in headless Chrome.
  `tests/test_export.py` (5 tests: one screen per lap, complete screens, lead-lap gaps known when shown,
  final order = winner, Montreal late SC).
- Step 19: `live/evaluate.py` (`python -m pitgenius evaluate-live [--drivers 5] [--workers N] [--races ..]`,
  outputs/live_eval/: calls.csv, meta.json, summary.json). All 36 simulated test races, first 5 cars on
  the grid, an engine call every lap (9,556 calls, 177 cars, 276 team tyre stops; 22 min on 14 processes,
  ~1.5 s per call under contention). The team's real remaining plan is evaluated in the same simulation
  (`Engine.decide(extra=...)`, never chosen; random draws unchanged). Baseline: the pre-race plan's stops.
  Results (engine / pre-race plan):
  - team stops with a BOX call (plan stop) in the k laps before: k=0 18% / 3%, k=2 24% / 12%, k=5 25% / 31%;
  - BOX episodes (plan stops) with a team stop within k laps: k=0 7% / 4%, k=2 25% / 16%, k=5 46% / 41%;
  - first stop: engine never says BOX before the team's first stop for 75% of cars (20% earlier, 5% within
    2 laps); the plan is later than the team for 79% (median +8 laps);
  - safety cars (165 car x period): teams stopped in 28%, the engine said BOX in 7% (11% when the team
    stopped, 5% when it stayed out); agreement 71% only because both mostly stay out;
  - by the simulator's own judgement the engine's call is 0.53 positions better than the team's plan
    (team better by > 0.25 on 1% of laps): this is the simulator grading itself and mostly says the
    simulator believes teams stop too early.
  Reading: live information helps timing (exact-lap matches 18% vs 3%), but the engine shares the
  pre-race simulator's flaw: Model 2 underestimates early-stint wear, so it waits too long and a cheaper
  stop under a safety car rarely pays in its world. Next: calibrate tyre wear / stop timing to real team
  stops (walk-forward) before the RL policy (step 20), then re-run this evaluation. `tests/test_live_eval.py`
  (4 scoring tests on made-up calls).
- First-stop bias fix (stop-timing calibration, after step 19). Diagnosis: Model 2 is NOT the cause.
  Residuals (actual - predicted lap time, relative to each stint's first 3 laps, test races) stay within
  +0.1..+0.27 s up to stint lap 17 for M/H and turn negative for long stints (soft -0.7 / -1.5 s at laps
  18-22 / 23-27): long stints are only run on sets that are still good, and the cliff never appears in
  lap times because teams stop before it. By lap times alone the late stop really is fastest; teams pay
  for the undercut, clean air and cliff risk. So the cost they act on is learned from their choices
  (revealed preference, like the step-11 start term):
  - `models/stop_timing.py`: extra cost theta_c x (tyre age / 10)^2 s per lap on compound c. Choice
    model over every timing of each top-10 finisher's own compound sequence and stop count (all-slick,
    1-2 stops, all stops under green, stints >= 6 laps), costed with Model 2; theta and tau by maximum
    likelihood (analytic gradient, L-BFGS-B). Walk-forward (`fit_for(d, r, m2)`: races before r costed
    with race r's Model 2). Typical fit: S 0.29-0.41, M 0.17-0.32, H 0.05-0.11, tau ~7.5 s. theta and tau
    trade off within one race length (equal likelihood on made-up data), so tests check the implied
    stop lap, not the parameters.
  - `simulator.fit_count_penalty`: the age term made 2 stops too attractive (stop count 0.667 -> 0.583),
    so a cost per stop beyond the first is learned from earlier races' top-10 stop counts:
    P(2+ stops) = sigmoid((raw best 1-stop - best 2-stop cost - per_stop) / tau), tau bounded to
    0.5-60 s (a flat share sends it to infinity). ~3.6 s by race 50, ~6.4 s by race 72.
  - Used for strategy only (never lap-time predictions): `simulator.recommend(stop_cost=, count_penalty=)`,
    the backtest (`stop_cal=True`), saved models (`stop_cost`, `count_penalty` in train_final; older
    saved versions lack them, so retrain once), `predict`, and the live engine. In the engine it is a
    preference cost: it enters every car's single-car plan costs and the chosen car's result (its
    candidates' extra cost relative to its cheapest option, plus the per-stop cost), but simulated lap
    times stay Model 2. Putting it into everyone's simulated lap times (first try) counted the undercut
    twice (rivals on old tyres artificially slow): engine first BOX a median 7 laps early, 2.9 s per call.
  - Strategy backtest, 36 simulated test races (before -> after; historical): stop count 0.667 -> 0.667
    (0.556), compounds 0.778 -> 0.750 (0.694), order 0.472 -> 0.500 (0.333), first-stop error 9.01 ->
    5.63 laps (6.53): beats the historical baseline for the first time. Reference window (33 races to
    race 68): 0.697 -> 0.697, 0.788 -> 0.788, 0.515 -> 0.545, 8.91 -> 5.55. Only strategy parts of the
    reference changed (tests/reference updated, see tests/test_backtest.py).
  - Live evaluation (before -> after; calibrated pre-race plan in brackets): team stops with a BOX call
    on the stop lap 18% -> 52% [5%], within 2 laps before 24% -> 57% [27%]; BOX episodes with a team stop
    within 2 laps 25% -> 25% [29%]; first stop within 2 laps 5% -> 19% [30%, plan median +1 lap vs +8
    before], no BOX call before the team's first stop 75% -> 34%, earlier 20% -> 47% (median 7 laps
    early when it does call first); under SC/VSC the engine says BOX 7% -> 17% (teams 28%), but equally
    when the team stopped (17%) and stayed out (17%); 1.9 s per call.
  - Left open: the engine's early calls (median 7 laps before the team when it calls first, precision
    ~25%) and its safety-car response, which does not yet tell a good stop from a bad one.
  `tests/test_stop_timing.py` (6 tests).
- Engine v3: early calls and safety-car response (2026-12-27). Diagnosis from the v2 calls:
  - SC: on laps where the team boxed next lap under SC/VSC the engine already agreed 75% of the time. The
    17% / 17% came from timing: calls were only made at the line, most SC stops are made on the lap the
    SC is called, and at the last crossing the status was still green.
  - Early calls: BOX on 16.5% of green laps (~5-lap runs), median gain of BOX over the best stay-out plan
    0.05 places, a quarter exact ties; a margin on positions or seconds cuts recall without raising
    precision. Model 2 is unbiased within stints (residual slope vs tyre age ~0 for S/M/H, 8 races).
    Scaling the learned tyre-age cost (lambda 0-1) does not move the median either (-7 even at 0, where
    the engine mostly never calls). In the engine's model the cost of timing is flat: any first stop in a
    window of a few laps is within ~0.1 places / 1 s, and the tie-break picked the earliest.
  - Changes (`live/engine.py`, `live/evaluate.py`, `live/export.py`):
    - mid-lap calls: when a SC / VSC is called, new calls for the tracked cars for the lap they are on,
      if they are more than 5 s (`PIT_ENTRY_MARGIN`) from the line by their last lap time
      (`can_still_pit`); in the evaluation and in replay exports (`"mid": true`, shown on the Replay page);
    - `sc_adapt`: in every scenario a car (chosen car and rivals) whose next stop is due within 12 laps
      (`SC_WINDOW`) after a SC/VSC lap makes it under that lap; the team's real plan (extra) is not adapted.
      Without it a plan is a fixed list of laps and staying out gets no value from a safety car to come;
    - rivals cover: a car up to 3 s ahead whose next stop is within 8 laps after the chosen car's stops the
      lap after it (no measurable effect, kept for realism);
    - `box_window`: the first-stop laps around the best plan within 0.1 places and 1 s, in every call
      (`window`), printed by `format_call` and shown on the Replay page;
    - `Engine(pref_scale=, diag_scales=)` and `evaluate.run(diag_scales=)` for tuning (default scale 1.0,
      chosen on 14 races: lower scales or margins only trade recall for "never");
    - SC table now counts calls made under the period (status = period kind, from the lap before it).
  - Results, all 36 races (v2 -> v3; v2's SC figures use the old period definition, on the 14 tuning races
    under the new one v2 was 29% / 7%): 9,740 calls (184 mid-lap), 1.8 s per call. Team stops with BOX
    on the stop lap 52% -> 59%, within 2 laps 57% -> 63%; BOX episodes with a team stop within 2 laps
    25% -> 30% (5 laps 40% -> 44%); first stop within 2 laps 19% -> 25%, earlier 47% -> 45%, never 34% ->
    31%, median when earlier -7 -> -5 laps; SC/VSC (194 car x period, teams stopped 34%): BOX 72% when the
    team stopped, 12% when it stayed (17% / 17%), agreement 64% -> 83%; box window at the call 1 lap
    before a team stop contains it 65% (5 laps before: 33%), median width 2-3 laps.
    Held-out 22 races (not used for tuning): SC 64% / 13%, agreement 80%; precision (2 laps) 30%; first
    stop median -4 laps; window contains the stop 56% (1 lap before).
  - Left open: early calls are a property of the model (flat timing cost), not of the decision rule;
    better timing needs information the model lacks (why teams extend stints: traffic windows, rivals'
    intentions). Candidate for the RL step or a learned "stop now" hazard from team choices.
  `tests/test_engine.py` Reactions (sc_adapt, box_window); `tests/test_live_eval.py` updated (SC status the
  same for all cars, a mid-lap call).
- Step 20 (RL policy), `pitgenius/live/rl.py`, `rl_eval.py`, commands `train-rl` / `evaluate-rl`.
  - Method: Monte-Carlo control in the multi-car simulator. `racesim.simulate(policy=...)` lets one car
    decide lap by lap (stay out / box for S, M, H); rivals on their recommended plans, reacting to safety
    cars (`sc_adapt`). Q(state, action) = expected finishing position, HistGradientBoosting on 21
    features (lap progress, position, gaps, compound, age, stops made, rule met, SC/VSC status and run,
    pit loss now and under green, Model 2 stint costs). Round 0 explores (random 1-2 stop plans, half
    react to safety cars); rounds 1-2 are epsilon-greedy on the previous Q, refitted on all data.
    Breaking the two-compound rule scores last place. Legal stops: laps 2..n-1, set >= 3 laps old,
    <= 3 stops; on lap n-1 the rule is forced.
  - Training races: the dry simulated races before the test window (race_order 10-24, all 2024).
  - Configuration chosen on 2024 races only: train 10-20 / validate 22-24, then train 10-17 /
    validate 18-24 (6 races). RL minus plan, positions (se): final target, eps 0.05, leaf 40:
    -1.00 (0.22) / -0.73 (0.14); gain target, eps 0.01: -0.25 (0.12) / +0.29 (0.15); gain, leaf 300:
    -0.39 (0.18) / +0.05 (0.13). Chosen: final target, eps 0.05, leaf 40 (`models/rl/policy.pkl`,
    trained on 10-24, 3 rounds x 256 episodes x 10 cars, about 4 min).
  - Test (36 races, run once): in the simulator, paired with the plan (same luck, RL starts on the plan's
    compound): RL +0.07 positions worse (95% CI -0.02..+0.16); 2025 -0.11 (se 0.18, 20 races), 2026
    +0.30 (0.10, 16 races); better when the plan is 2 stops (-0.26), worse when it is 1 stop (+0.34).
    1.4 stops on average, rule never broken. In-sample (training races) it was 1.12 places better.
  - Replay against team decisions (RL / engine v3): BOX share 10% / 16%; team stops with BOX within 2
    laps 35% / 63%; BOX precision (2 laps) 26% / 30%, (5 laps) 43% / 44%; first stop never before the
    team 65%, within 2 laps 12%, median -7 laps; safety cars: BOX 42% when the team stopped, 12% when
    it stayed out, agreement 73% (engine 72% / 12% / 83%).
  - Reading: the policy learns real gains in the 2024 races it is fitted and validated on, but they do
    not carry to 2025-26 (the 2026 regulations especially): what it learns is season-specific, and it
    misses team stops the engine catches. Decision: the search engine (step 17, v3) stays the live
    engine; the RL policy is kept as an experiment (not exported to the website). Not retuned on the test
    races. Results in `outputs/rl_eval/` (sim.csv, calls.csv, summary.json).
  - `tests/test_rl.py` (5 tests: the policy hook reproduces a fixed plan exactly; run cost; compound rule
    on the last chance; no stop on lap 1 or a young set; gap and position features). Full suite 75 tests
    pass.
- Step 21 (frontend), restyle only, no new features. Owner rules: Windows 11 title bar with window
  controls and icon navigation; icons for buttons; no eyebrow text or text explaining UI features; no
  tiles, pills or tablet buttons; simple and elegant; no purple; suggest features before building them.
  Done with the impeccable skill: PRODUCT.md written; direction round (pit-lane floor / timing sheet /
  usual dark) and the owner chose "Timing sheet": white sheet, Arial, ruled classification tables with
  the model next to the grid baseline, navy #1f4e79 for the model, uppercase sheet titles over a 3px
  rule. KPI tiles became measures tables, race cards became ruled tables with clickable rows, sort
  buttons became sortable headers, replay speed and driver became selects, pills became plain text.
  Then, on the owner's request, the palette became dark in black, white and red (team-livery colours,
  not named on the site: paper #0f1012, model red #e6002b) and the header was reverted to the original
  (logo plus text links, no window controls). Finish review: one fix round (7 items), all resolved. Design record:
  DESIGN.md, `.impeccable/` (surface brief, decision sketches, review captures).
- `.gitignore` had `models/`, which also matched `pitgenius/models/`: the model code was missing from
  commits `f735340` and `26a096d`. Now `/models/`.

## 7. Change log

- **2026-12-28**: MIT licence added (`LICENSE`, code only; OpenF1 data stays under its non-commercial terms).
- **2026-12-27**: Pushed to GitHub (`origin` = github.com/ritvikverma8/PitGenius-, main). README rewritten for
  recruiters (results table, how it works, RL negative result, screenshots in `docs/screenshots/`).
- **2026-12-27**: Further-improvements list added under the plan (track map first, choice of method open).

- **2026-12-27**: Step 21 restyle (timing-sheet look) of every website page; PRODUCT.md, DESIGN.md and
  `.impeccable/` added. Not committed.

- **2026-12-27**: Phase 5 step 20 done (RL pit-stop policy; no gain out of sample, see section 6).
  - `racesim.simulate(policy=...)`, `live/rl.py`, `live/rl_eval.py`, `train-rl` / `evaluate-rl`,
    `tests/test_rl.py`; `models/rl/policy.pkl`; 75 tests pass. Not committed.

- **2026-12-27**: Plan: new step 21 "Improve the frontend (website)" added to Phase 6; model cards / README /
  write-up renumbered to step 22.

- **2026-12-27**: Engine v3: safety-car response fixed, early calls partly (see section 6).
  - Base commit `1279f51`.
  - `live/engine.py` (sc_adapt, rivals cover, box_window, can_still_pit, pref_scale), `live/evaluate.py`
    (mid-lap SC/VSC calls, window metric, SC table), `live/export.py` and `website/app.js` (mid-lap calls,
    window), tests; outputs/live_eval re-run (v2 summary kept as summary_cal_v2.json).
  - Claude Code co-author lines turned off (user settings).

- **2026-12-09**: First-stop bias fixed with a learned stop-timing calibration.
  - Commit `07c8271` (step 19).
  - `pitgenius/models/stop_timing.py`, `simulator.fit_count_penalty` and `recommend(stop_cost=, count_penalty=)`,
    backtest/registry/predict/engine wiring, `tests/test_stop_timing.py`; strategy parts of
    `tests/reference/` updated; engine test restated.

- **2026-12-09**: Phase 5 step 19 done (replay evaluation of the live engine).
  - Commit `adaa584` (step 18).
  - `pitgenius/live/evaluate.py`, `evaluate-live` command, `Engine.decide(extra=)`, `tests/test_live_eval.py`.

- **2026-12-09**: Phase 5 step 18 done (live view: replay page).
  - Commit `5673c1d` (step 17).
  - `pitgenius/live/export.py`, `replay --export/--drivers`, `website/build_data.py` replays,
    Replay page and nav link in `website/app.js`/`index.html`/`style.css`, `tests/test_export.py`.

- **2026-12-09**: Phase 5 step 17 done (live strategy engine).
  - Commit `4169133` (step 16).
  - `pitgenius/live/engine.py`; `racesim.simulate(start=, crn=)` and `racesim.Start`; `replay --driver`;
    `tests/test_engine.py`; RaceState per-lap tyres, stop in-laps, status start lap.

- **2026-12-09**: Phase 5 step 16 done (live race state + online safety-car HMM).
  - Commit `1bd4060` (step 15).
  - `pitgenius/live/state.py`, `replay --screen N`, `tests/test_state.py`.

- **2026-12-09**: Phase 5 step 15 done (replay feed).
  - Commit `9acc1c2` (steps 13-14 and the plan update).
  - `pitgenius/live/feed.py`, `replay` command, `tests/test_feed.py`.

- **2026-12-09**: Plan: no OpenF1 paid tier, Phase 5 as replay; RL pit-stop policy added as step 20
  (to be done later); polish renumbered to step 21.

- **2026-12-08**: Phase 4 steps 13 and 14 done (multi-car simulator; replay re-test).
  - Commit `dcf1c89` (step 12).
  - `racesim.py`, drive-through fix, multi-car replay in the backtest and metric history,
    `tests/test_racesim.py` (5 rule tests); reference strategy/replay parts updated (driver predictions
    unchanged); 32 tests pass. Retrained: version `r071-20261208T112949`.

- **2026-12-08**: Phase 4 step 12 done (learned tyre starting ages).
  - Commit `6324f70` (step 11).
  - `simulator.tyre_ages`; recommendations record `tyre_ages`; reference strategy parts updated again
    (driver predictions unchanged). Retrained: version `r071-20261208T105847`. 27 tests pass.

- **2026-12-08**: Phase 4 step 11 done (start-tyre term).
  - Commit `eec651f` (step 8).
  - Start-compound cost in the simulator; reference strategy rows/files updated (driver predictions
    unchanged); `strategy_order` added to the metric history; Method page mentions it.
  - Retrained: version `r071-20261208T100103` (gate passed). Full suite 27 tests pass.

- **2026-12-08**: Phase 2 step 8 done (race-weekend automation).
  - Commit `8463e14` (step 7 + the model code missing from earlier commits).
  - `auto` command, `tests/test_automation.py` (10 planner tests), website "Next race" page,
    `scripts/schedule_windows.ps1` (not registered). Full suite 27 tests pass.
  - Live dry run today: "no upcoming race in the calendar" (2026 season finished).

- **2026-12-08**: Phase 2 step 7 done (retrain, versioned models, metric history).
  - Commit `26a096d` (step 6, local).
  - New `retrain` command, `registry.py`, `history.py`, `predict` uses saved models; `tests/test_registry.py`
    (9 tests); full suite 17 tests pass (about 2.5 min).
  - First retrain on 71 races: gate passed, version `r071-20261208T065534` (predicts race 72, 2 MB).
  - Found and fixed the `.gitignore` pattern that excluded `pitgenius/models/` from git.

- **2026-12-08**: Phase 2 step 6 done (next-race mode).
  - First commit `f735340` (local; coursework/ and the notebook excluded from git at the user's request).
  - Pulled the last three 2026 races (40 calls, 0 failed); re-cleaned (races 1-68 unchanged); 71 races.
  - `last_race` option for load/backtest (`--last-race`); regression test pinned to race 68.
  - `pull-upcoming` and `predict` commands; `tests/test_predict.py` (Austin 2026 replayed as if
    upcoming = identical driver predictions to the backtest; pit window 20-34 vs 19-35 because
    temperature is estimated). Abu Dhabi 2026 checked the same way, also identical.
  - Outputs and website data regenerated for 47 test races.

- **2026-12-06**: Phase 1 steps 2-5 done.
  - Archived coursework into `coursework/` (moved, nothing deleted); `git init` + `.gitignore`; no commit yet.
  - Built the `pitgenius/` package from the notebook's production models; `python -m pitgenius backtest`
    reproduces all 44 prediction files byte-for-byte and every headline number to 9 decimals, in 62 s.
  - Regression test `tests/test_backtest.py` (reference = notebook outputs in `tests/reference/`).
  - Moved puller and cleaner into `pitgenius/ingest/`, absolute default paths, puller delay 2.1 s.
  - Parquet store (`python -m pitgenius store`; `clean` rebuilds it automatically).
  - Website now built from package outputs; `README.md` and `requirements.txt` added.
- **2026-12-06**: Phase 1 started. Context file created. OpenF1 live access checked (section 5).
- **2026-12-06**: Local static website built (`website/`): season, race and method pages;
  reproduces model MAE 2.225 vs grid 2.898 from the JSON outputs.
- **2026-11-18**: Coursework report finalised (captions, list tables, data cross-check).
- **2026-11-18**: Notebook v4: added Huber, CART, SVM, Bayesian logistic (Laplace), circuit
  clustering (PCA/FA/K-means/GMM/Ward) and safety-car HMM; 18 figures in `graphs/`.
