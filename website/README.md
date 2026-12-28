# PitGenius website

Live at https://ritvikverma8.github.io/PitGenius/ (GitHub Pages, published by
`.github/workflows/pages.yml` on every push to main that changes `website/`). `data/` is committed: after
rebuilding it, commit it to update the live site.

A static site that shows the notebook's backtest results: a season overview, one page per race
(driver predictions, 80% ranges, P(DNF), pit strategy) and a method page. Plain HTML, CSS and
JavaScript, no external libraries, so it works offline.

## Run it

From the project folder:

```
python -m pitgenius backtest                                     # regenerate outputs/ (about 1 minute)
python -m pitgenius replay 2025_montreal --export                # optional: a lap-by-lap replay (about 2 minutes)
python website/build_data.py                                     # refresh the site's data from outputs/
python -m http.server 8000 --directory website --bind 127.0.0.1  # then open http://127.0.0.1:8000
```

Opening `website/index.html` directly in a browser also works, because the data is loaded as a
script (`data/site_data.js`), not fetched.

## Files

| File | What it is |
|---|---|
| `build_data.py` | Reads `outputs/predictions/*.json`, `outputs/results_summary.json` and `data/clean/races.csv`, computes per-race accuracy (model vs grid), writes `data/site_data.js` |
| `index.html` | Page shell: header, footer, script tags |
| `style.css` | Styles: dark timing-sheet look (black, white and red; ruled tables) |
| `app.js` | Hash routing (`#/`, `#/races`, `#/race/<id>`, `#/replay`, `#/replay/<id>[/<lap>]`, `#/method`, `#/next`) and all rendering |
| `data/replays/<id>.js` | One per exported replay (`python -m pitgenius replay <race> --export`), loaded when its Replay page opens |

## Known limits

- The strategy panel shows the recommendation, pit window and safety-car figures, but not the
  cost curve: the notebook does not export it yet.
- Wet, red-flagged and incomplete-data races have no strategy (the simulator does not run there).
- Data covers the 44 test races up to the 2026 Brazilian GP; races after it are not pulled yet.
