# Model cards

There is one card for each model PitGenius uses, plus the RL policy, which is an experiment and is not
used. Each card gives what the model predicts, how it works, its inputs, how it was tested and what it
gets wrong.

**How every model is tested.** Every model is tested walk-forward. To predict race *r*, a model is
fitted only on races before *r*. Each result is compared with a simple baseline that needs no model.
The test window is 47 races, from 2025 Melbourne to 2026 Abu Dhabi. The training data starts at the
2024 season opener. The data covers 71 races from the public [OpenF1](https://openf1.org) API, and the
random seed is fixed at 42. Confidence intervals come from a race-level bootstrap, which resamples
whole races and not single laps.

The models in this repo reproduce the reference numbers exactly. `tests/test_backtest.py` checks this.

| Card | Predicts | Result | Baseline |
|---|---|---|---|
| [0a Finishing position](#0a-finishing-position) | where each driver finishes | MAE 2.20 places | 2.89 (grid) |
| [0b Race pace](#0b-race-pace) | each driver's race pace vs the field | MAE 0.53% of a lap | 0.63% (qualifying gap) |
| [0c Retirement risk](#0c-retirement-risk) | P(driver does not finish) | Brier skill +0.039 | 0 (season-to-date rate) |
| [1 Lap time](#1-lap-time) | every lap time | MAE 1.74 s | 1.85 s (constant lap) |
| [2 Tyre degradation](#2-tyre-degradation) | lap-time cost of tyre age | lap-shape MAE 0.54 s | 0.83 s (one slope per compound) |
| [4 Pit loss](#4-pit-loss) | time lost by a stop at each circuit | used as an input | – |
| [Stop-timing calibration](#stop-timing-calibration) | the tyre-age cost teams act on | first-stop error 5.6 laps | 6.5 (usual timing at the track) |
| [Overtaking](#overtaking) | P(car passes the car ahead next lap) | PR-AUC 0.52 | 0.24 (gap bins) |
| [Safety-car HMM](#safety-car-hmm) | green / VSC / SC for every lap, from lap times alone | macro F1 0.82 | 0.57 (threshold rule) |
| [Multi-car simulator](#multi-car-race-simulator) | a whole race, car by car | Spearman 0.85 | 0.81 (grid) |
| [Live strategy engine](#live-strategy-engine) | BOX or STAY OUT at the end of each lap | stop lap matched 59% | 5% (pre-race plan) |
| [RL pit policy](#rl-pit-policy-experiment-not-used) | BOX or STAY OUT (learned) | +0.07 places vs plan | not adopted |

---

## 0a Finishing position

- **Predicts.** Each driver's finishing position after qualifying, with an 80% range.
- **Method.** Ridge regression on positions gained (grid minus finish). The prediction is the grid
  position minus the predicted gain. The 80% range comes from the 10th to 90th percentiles of the
  model's earlier errors.
- **Inputs.**
  - Grid and qualifying: position, gap and stage.
  - Practice pace from FP1 and FP2.
  - Recent form of the driver and the team: places gained, finishing position, pace and qualifying.
  - Driver experience.
  - Circuit: how hard it is to overtake, safety-car rate, and whether it is a street circuit.
- **Training.** Finishers only, using every race before the one predicted.
- **Results (47 races).**
  - MAE 2.20 places against 2.89 for "finish where you start".
  - Better than the grid in 40 of 47 races.
  - 84.5% of finishers inside the 80% range.
- **Alternatives tried.** Huber regression, CART, random forest, SVM and a recency-weighted Ridge. None
  did better out of sample.
- **Limits.**
  - Retirements are left out of training, so the model predicts where a driver finishes *if* they
    finish. Retirement risk is a separate model (0c).
  - Before the race the weather is taken as dry, so wet races are its weakest.
  - Grid penalties must be in the official grid, so the grid is fetched again close to the start.

## 0b Race pace

- **Predicts.** Each driver's race pace relative to the field, in % of a lap time. The simulator and
  Model 1 use it.
- **Method.** Ridge regression with recency-weighted samples (half-life 24 races). For the first five
  races the qualifying gap is used instead.
- **Inputs.** Qualifying pace and stage, FP1 and FP2 long-run pace (and whether FP2 happened), and the
  recent pace and qualifying form of the driver and team.
- **Result.** MAE 0.53% of a lap against 0.63% for the qualifying gap.
- **Limits.** It is one number per driver per race. It ignores pace that changes during the race, such
  as fuel saving or damage. The live engine updates it from recent laps (see the engine card).

## 0c Retirement risk

- **Predicts.** The probability that a driver does not finish (DNF).
- **Method.** Logistic regression with recency-weighted samples (half-life 12 races). The short
  half-life is there because reliability changed when the 2026 rules reset the cars. DNS and DSQ are
  excluded.
- **Inputs.**
  - Retirement rates of the driver, the team, the season and the circuit.
  - Grid position.
  - The circuit's safety-car rate, and whether it is a street circuit.
- **Result.** Brier skill +0.039 against the season-to-date retirement rate. That is small but
  positive.
- **Limits.** Retirements are rare and mostly random (crashes, failures). The model ranks risk; it
  cannot see a specific failure coming.

## 1 Lap time

- **Predicts.** Every lap time of a race.
- **Method.** Lap time = pole time × track prior × (1 + race pace / 100) × (1 + shape). The level
  comes from the circuit and Model 0b. XGBoost learns only the shape, meaning how a lap differs from
  the driver's race average. That stops it using temperature as a way to identify the track.
- **Inputs.** Tyre age, compound, lap number, race progress, air and track temperature, and predicted
  pace.
- **Result.** MAE 1.74 s against 1.85 s for a constant lap time.
- **Limits.** It is trained on representative laps. It does not model traffic, safety cars or pit
  laps; the simulator adds those.

## 2 Tyre degradation

- **Predicts.** The time cost of tyre age for each compound, with the fuel effect removed.
- **Method.** A fixed-effects fit in three stages on lap time divided by pole time:
  1. fuel (race progress) and an early-laps traffic term, within each driver's race;
  2. a degree-2 wear curve per compound plus a tyre age × track temperature term, within each stint;
  3. offsets between compounds.

  Per-track wear terms are fitted, and shrunk, so that track differences do not bend the shared curves.
  Predictions use the shared curves only.
- **Result.** Lap-shape MAE 0.54 s against 0.83 s for one linear slope per compound.
- **Alternatives tried.** A sweep of polynomial degrees, Bayesian linear regression, and per-track terms
  in prediction. Degree 2 with the shared curves was best out of sample.
- **Limits.** It only sees tyres that teams kept running. The "cliff" at the end of a stint almost
  never appears in the data because teams stop before it. The stop-timing calibration exists for this
  reason.

## 4 Pit loss

- **Predicts.** The time a pit stop costs at each circuit, under green flag, safety car and VSC.
- **Method.** Pit loss = (in-lap + out-lap) − (the field's median of the same two laps among cars not
  pitting). It is a per-circuit median, shrunk towards the global median with 6 pseudo-stops so that
  circuits with few stops stay sensible.
- **Use.** An input to the strategy simulator and the live engine. Measured: a green-flag stop loses
  about +4 s on the in-lap and +19 s on the out-lap.
- **Limits.** A circuit that is new or rarely used falls back towards the global value.

## Stop-timing calibration

- **Predicts.** The extra cost of tyre age that teams act on but lap times do not show. Examples are
  the risk of the tyre cliff, the undercut and clean air.
- **Why.** With lap times alone, the fastest plan stopped about 8 laps later than teams do. The lap-time
  models were not biased; teams were paying a cost the data cannot show.
- **Method.** Revealed preference. The cost per lap is θ_c × (tyre age / 10)² seconds on compound c.
  The choices it learns from are:
  - drivers who finished in the top 10;
  - races on slick tyres only, with one or two stops, all under green flags;
  - every possible timing of the team's own compound sequence.

  The probability of a timing is proportional to exp(−cost / τ). θ and τ are fitted by maximum
  likelihood on earlier races only. A second learned term, a cost per extra stop, keeps two-stop plans
  from becoming too attractive. Both are used for strategy decisions only, never for lap-time
  predictions.
- **Result (36 simulated test races).** First-stop error 9.0 → 5.6 laps, against 6.5 for the usual
  timing at the track. It beat that baseline for the first time. Stop count was unchanged (67% right
  against 56%).
- **Limits.** It is one curve per compound. It does not know about a specific rival's plan or traffic
  windows.

## Overtaking

- **Predicts.** The probability that a car passes the car ahead on the next lap.
- **Method.** Gradient boosting. Each row is an attacker and the car ahead at the start of a lap: within
  3 s, green flag, slick tyres, neither car pitting. The label is whether the attacker crosses the line
  first on the next lap.
- **Inputs.**
  - The gap (log, and within 1 s).
  - Tyre-age and compound advantage.
  - Last-lap and pace advantage.
  - Race progress, restart laps and position.
  - The circuit's overtaking index, and a flag for the 2026 rules era.
- **Result.** PR-AUC 0.52 against 0.24 for pass rates by gap bin (ROC AUC 0.90).
- **Limits.** It sees timing data, not the car's position on track, so DRS zones and battles between
  timing lines are not visible.

## Safety-car HMM

- **Predicts.** Whether each lap was green, under a virtual safety car or under a safety car, from lap
  times alone. It needs no race-control messages.
- **Method.** A hidden Markov model with three states. Each lap gives two observations from the whole
  field: the field's median lap against the race median, and the spread of lap times. It is trained by
  supervised maximum likelihood and decoded with Viterbi.
- **Result.** Macro F1 0.82 against 0.57 for a threshold rule.
- **Limits.** It needs a lap or two of slow times before it is sure, so online, without hindsight, it
  is weaker (F1 0.69). The replay shows both the official status and this estimate.

## Multi-car race simulator

- **Predicts.** Whole races, lap by lap for every car, across many scenarios at once (vectorised).
- **Method.**
  - Free-air lap time is pole × track prior × (1 + pace / 100), plus tyre cost (Model 2), plus pit
    loss (Model 4), plus noise.
  - A car within 3 s that would catch the car ahead passes with the overtaking model's probability.
    Otherwise it is held 0.2 s behind.
  - Two cars pitting on the same lap queue in the pit lane.
  - Under a safety car, gaps are kept for 2 laps and then close up. Under a VSC the slow laps are equal.
  - Safety cars and VSCs are sampled per circuit from earlier races.
- **Result.** Replaying real races from their actual strategies, its finishing order has a Spearman
  correlation of 0.85 with the real result, against 0.81 for the grid.
- **Use.** Pre-race strategy recommendations, and the engine behind the live strategy calls. Model 0a
  is still the finishing-order prediction, because as a pre-race forecast the simulator adds nothing
  to it.
- **Limits.** It has no damage, team orders or weather changes. It also grades its own strategies, so
  comparisons inside it favour plans it likes. The live engine is therefore also checked against real
  team decisions.

## Live strategy engine

- **Predicts.** For a chosen car, at the end of every lap: box at the end of the next lap (and on which
  tyre), or stay out.
- **Method.**
  - It rebuilds the race state from the timing feed: positions, gaps, tyres, stops and the official
    and estimated race status.
  - It updates each car's pace from its recent usable laps (the last 20, with 5 laps of prior weight).
  - It simulates every option in the multi-car simulator, with every rival on its own best plan.
  - When a safety car is called mid-lap, it makes a new call for cars that can still reach the pit
    entry.
  - Each call returns the decision, the full list of options and a box window.
- **Data.** Replays only. Each call uses only what was known at the end of that lap. Live OpenF1 data is
  a paid tier and is out of scope.
- **Results (36 test races, 9,740 calls, against real team decisions).**
  - On the lap teams really stopped, the engine said BOX 59% of the time. The pre-race plan managed 5%.
  - Under safety cars it said BOX 72% of the time when the team stopped and 12% when the team stayed
    out.
  - On 22 races held out from tuning, those figures were 64% and 13%.
- **Limits.** When it calls the first stop before the team, it is a median 5 laps early. In the model,
  the cost of timing is flat across a window of a few laps. Doing better needs information the data
  doesn't carry, such as rivals' intentions and the traffic a car will rejoin into.

## RL pit policy (experiment, not used)

- **Predicts.** The same decision as the engine, learned instead of searched.
- **Method.** Monte Carlo control in the multi-car simulator. Q(state, action) is the expected finishing
  position, from a histogram gradient-boosting model on 21 features. Three rounds of ε-greedy
  self-play, with 256 episodes × 10 cars per round. It was trained on 2024 races only, and its
  configuration was chosen on 2024 validation races.
- **Result.**
  - On the training races it was 1.12 places better than the pre-race plan.
  - On 36 held-out test races, run once, it was 0.07 places **worse** (95% CI −0.02 to +0.16).
- **Decision.** The search-based engine stays. The policy learned the simulator's 2024 races, not
  strategy in general.
