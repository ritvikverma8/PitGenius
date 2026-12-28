# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Two audiences, equally weighted (confirmed 2026-12-27):
- People judging the project (coursework assessors, recruiters): they need to see quickly that the
  predictions and the strategy tools work, and how well, measured honestly.
- Formula 1 fans: they come for a race's predictions, pit strategy and lap-by-lap replays.

## Product Purpose

PitGenius predicts, after qualifying, where every Formula 1 driver will finish, how likely each is to
retire, and which pit strategy is fastest; and replays stored races lap by lap with a live strategy
engine's pit calls. Success: the numbers are trustworthy and easy to check race by race.

## Positioning

Every prediction shown was made using only races before it (walk-forward backtest), and each is shown
next to a simple baseline (finish where you start) and the real result. Weak results are shown, not
hidden.

## Operating Context

A static website (website/), published on GitHub Pages and also usable from a local server or the file directly; no backend. Pages:
Season overview, Races list, one page per race (driver predictions with 80% ranges, P(DNF), pit
strategy), Replay list and lap-by-lap replay, Method, Next race. Data comes from the Python package's
outputs via `website/build_data.py`.

## Capabilities and Constraints

- Plain HTML, CSS and JavaScript, no external libraries, works offline.
- Hash routing in `app.js`; data in `data/site_data.js` and `data/replays/*.js`.
- Deployed on GitHub Pages (decided 2026-12-28); `website/data/` is committed for it.
- OpenF1 data, non-commercial use only; unofficial fan project, not associated with Formula 1 or any
  team (this notice stays).
- Step 21 (frontend) restyles existing pages only; new features are suggested before being built.

## Brand Commitments

- Name: PitGenius.
- Owner's binding UI rules (2026-12-27): the original site header (logo plus text links; the Windows
  title bar was tried and reverted); dark scheme in black, white and red, with no team named on the
  site; icons for buttons wherever possible; no eyebrow text and no
  explanatory text about UI features; no information tiles, pills or tablet-style buttons; extremely
  simple but elegant; no purple.

## Evidence on Hand

Real backtest results for 47 races (2025-2026), per-race predictions and results, strategy
recommendations, three exported replays (2025 Imola, 2025 Montreal, 2026 Yas Marina). No testimonials,
users or press: do not invent any.

## Product Principles

- Honest numbers first: every figure is checkable against a baseline and the result.
- The data leads; chrome recedes.
- Only what was asked for.
