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
python -m pitgenius backtest    # walk-forward backtest of every model -> outputs/ (about 1 minute)
python website/build_data.py    # outputs/ -> website/data/
python -m unittest discover -s tests -t . -v    # regression test (must reproduce the reference results)
```

## Layout

| Path | What |
|---|---|
| `pitgenius/` | the package: `dataset.py` (loading, features), `models/` (one module per model), `simulator.py` (strategy + replay), `pipeline.py` (backtest), `outputs.py` (JSON), `ingest/` (pull, clean), `store.py` (Parquet) |
| `tests/` | regression test and the reference outputs it compares against |
| `website/` | static site reading the JSON outputs |
| `coursework/` | the original coursework notebook material, report, figures and old scripts |
| `data/`, `outputs/` | data and generated files (not in git) |
