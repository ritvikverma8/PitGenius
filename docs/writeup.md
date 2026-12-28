# PitGenius: predicting Formula 1 races and pit stops

PitGenius predicts a Formula 1 race after qualifying, recommends a pit strategy, and replays races lap
by lap with a strategy engine that makes the pit call a race engineer would make. This write-up covers
what I built, how I tested it, and what worked and what didn't. The numbers come from
[the model cards](model_cards.md). The code is in [`pitgenius/`](../pitgenius/).

## The problem and the rule I set myself

F1 data is small. Three seasons give about 70 races, or roughly 1,400 driver results. It is easy to fit
that well and predict badly. So I set one rule before building any model: **everything is tested
walk-forward, against a baseline.** To predict race *r*, a model may only use races before *r*. Its
score is shown next to a simple rule that needs no model, such as "everyone finishes where they
started".

That rule decided a lot. A Ridge regression beat random forests, SVMs and CART on finishing position.
A degree-2 tyre curve beat higher degrees. A reinforcement-learning policy that looked good in training
was not adopted, because it did not hold up on races it had not seen.

## Data

All data comes from the free, historical tier of the [OpenF1](https://openf1.org) API, for 2024 to
2026, 71 races. The puller can resume where it stopped and keeps to the free rate limit of 30 requests
per minute, so a full pull takes a while. It is run once, and later races are added one at a time.
The cleaned tables are stored as Parquet. The lap table, for example, went from 28 MB of CSV to 3.5 MB.

## Before the race

Three models run after qualifying:

- **Finishing position** (Ridge on positions gained, with an 80% range from earlier errors). Over 47
  test races its mean error is **2.20 places, against 2.89 for the grid**. It beats the grid in 40 of
  47 races, and 84.5% of finishers land inside the 80% range.
- **Race pace** (Ridge, recency-weighted). Error 0.53% of a lap, against 0.63% for the qualifying gap.
- **Retirement risk** (logistic regression with a short memory, because the 2026 rule reset changed
  reliability). It has a small but positive skill over the season-to-date rate.

## Strategy, and learning what lap times can't show

The strategy simulator combines a tyre-degradation model, a pit-loss model per circuit, and safety
cars sampled from each circuit's history. Two of the most useful fixes came from the same idea.

**Start tyres.** At first the simulator recommended starting on the hard tyre almost every race, while
the top ten nearly always start on mediums. In clean air the two plans were within 0.6 s of each other,
so a small error tipped the choice. I didn't hand-tune a penalty. I learned a start cost per compound
from the choices teams actually made, with a maximum-likelihood choice model over the simulated cost
of each option. Compound order matched teams 33% of the time instead of 6%. Learning tyre ages from
real stints (sets are often scrubbed in practice) raised it to 47%.

**Stop timing.** The simulator then stopped about 8 laps later than teams. I checked the tyre model
first, and it wasn't biased: within a stint it predicts lap times to about ±0.25 s. The reason was in
the data itself. Teams stop *before* the tyre cliff, so the cliff never shows up in lap times. Judged
by lap times alone, the late stop really is fastest. Teams are paying for something else: cliff risk,
the undercut and clean air.

So I learned that cost from the teams' choices. For each top-ten finisher, the choice set was every
possible timing of their own compound sequence. A tyre-age cost per compound was fitted so that the
timings teams chose became the likely ones (revealed preference). The first-stop error fell from 9.0
to 5.6 laps. That is the first time it beat the baseline of the usual timing at the track, 6.5 laps.

## A race simulator with every car

A strategy that ignores traffic can't value an undercut, so I built a multi-car simulator. Every car
runs lap by lap across many scenarios at once, vectorised in NumPy. A gradient-boosting overtaking
model decides passes (PR-AUC 0.52 against 0.24 for a baseline by gap). Cars pitting on the same lap
queue in the pit lane, and gaps close up behind a safety car.

Replaying real races with their real strategies, the simulator's order has a Spearman correlation of
0.85 with the result, against 0.81 for the grid. As a *pre-race* forecast it added nothing to the
finishing-position model, so I kept the simpler model for that job. The simulator is used for what
only it can do: comparing strategies.

## Lap by lap: the live strategy engine

The live engine replays a stored race as a time-ordered feed of messages. At the end of each lap it
rebuilds the race state: running order, gaps, tyres, stops, and the race status. The status comes both
from race control and from a hidden Markov model that detects safety cars from lap times alone (macro
F1 0.82). It then updates each car's pace from its recent laps and simulates every option for the
chosen car: box now on each compound, or stay out. Each call returns the decision, every option with
its expected finishing position, and a box window.

The useful test was against what teams actually did, not against the simulator's own opinion, since a
simulator always likes its own plans. Over 36 test races and 9,740 calls, the engine said BOX on the
lap the team really stopped 59% of the time; the pre-race plan managed 5%.

The safety-car response was the most instructive bug. At first the engine said BOX under safety cars
equally often whether the team stopped or stayed out, 17% each time. The engine's judgement wasn't the
cause; the timing of its calls was. Calls were only made at the timing line, most safety-car stops are
made on the lap the safety car is called, and at the last line crossing the status was still green.
I added mid-lap calls when a safety car is called, for cars that can still reach the pit entry. I also
let rivals' plans react to safety cars in the simulation. The rates became 72% when the team stopped
and 12% when it stayed out. On 22 races held out from the tuning, they were 64% and 13%.

What isn't solved: when the engine calls the first stop before the team, it is a median 5 laps early.
In the model, any stop within a window of a few laps costs almost the same. Telling them apart needs
information the timing data doesn't contain, such as a rival's intentions or the traffic a car will
rejoin into.

## An honest negative result: reinforcement learning

I also trained a pit-stop policy with reinforcement learning in the simulator. It used Monte Carlo
control, with a gradient-boosting Q function on 21 features and three rounds of ε-greedy self-play. I
chose its settings on 2024 races only, then ran the test once. On the training races it beat the
pre-race plan by 1.12 places. On 36 unseen races it was **0.07 places worse** (95% CI −0.02 to +0.16),
so it wasn't adopted. It had learned the simulator's 2024 races, not strategy in general. I report it
because the walk-forward rule exists to catch exactly this.

## Engineering

The project began as a team coursework notebook. I rebuilt it alone as a Python package, and the rebuild
had to reproduce the notebook's outputs exactly: 44 of 44 prediction files came out byte-identical, in
62 seconds instead of 4 to 5 minutes. Since then:

- **Tests.** 75 `unittest` tests. The backtest must reproduce the reference numbers exactly, a
  prediction for the next race must match the backtest for that race, and the simulator, race state,
  engine and evaluation all have their own tests.
- **Retraining with a quality gate.** `retrain` runs the backtest and checks every gated model against
  its baseline and against the last accepted run. Only then does it save a versioned model with a
  manifest of the data, git commit and library versions. Every run is logged to
  `metrics/history.jsonl`.
- **Automation.** An hourly job pulls each new race, retrains, predicts the next race after qualifying
  (and again near the start, for grid penalties) and rebuilds the website.
- **Website.** A static site with no backend and no libraries. It reads the generated JSON and shows
  season accuracy, every race's prediction against the result, the model details, and the lap-by-lap
  replay with the engine's calls.

## What I would do next

- Calls closer to the teams' first stops, perhaps from a learned "stop now" hazard on team choices.
- A track map on the replay page from OpenF1 car positions.
- Live data. The engine already works from a message feed, but OpenF1's live tier is paid, so the
  project stays with replays.

PitGenius is an unofficial fan project, not associated with Formula 1. OpenF1 data is used under its
non-commercial terms.
