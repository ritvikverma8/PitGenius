"""Builds website/data/site_data.js from the notebook outputs.

Reads   outputs/predictions/*.json   (one file per test race, written by the notebook)
        outputs/results_summary.json (all results tables)
        data/clean/races.csv         (race dates and countries)
Writes  website/data/site_data.js    (window.SITE_DATA = {...})

A .js file (not .json) is used so index.html also works when opened straight from disk.
Run from the project folder:  python website/build_data.py
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = ROOT / "outputs" / "predictions"
SUMMARY = ROOT / "outputs" / "results_summary.json"
RACES_CSV = ROOT / "data" / "clean" / "races.csv"
OUT = Path(__file__).resolve().parent / "data" / "site_data.js"


def ranks(values):
    """Average ranks (1 = smallest), ties share the mean rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    r = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb) if va and vb else None


def race_metrics(drivers):
    """Same scoring as the notebook: finishers only (classified, not retired)."""
    fin = [d for d in drivers if d["actual_finish"] is not None and not d["dnf"]]
    actual = [d["actual_finish"] for d in fin]
    pred = [d["pred_finish"] for d in fin]
    grid = [d["grid"] for d in fin]
    n = len(fin)
    return {
        "finishers": n,
        "retirements": sum(1 for d in drivers if d["dnf"]),
        "mae_model": sum(abs(p - a) for p, a in zip(pred, actual)) / n,
        "mae_grid": sum(abs(g - a) for g, a in zip(grid, actual)) / n,
        "spearman_model": spearman(pred, actual),
        "spearman_grid": spearman(grid, actual),
        "range_coverage": sum(d["range"][0] <= d["actual_finish"] <= d["range"][1] for d in fin) / n,
    }


def main():
    race_info = {}
    with open(RACES_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            race_info[int(row["race_order"])] = {
                "date": row["race_date_start"][:10],
                "country": row["country"],
                "any_rain": row["any_rain"] == "True",
                "red_flag": row["red_flag_race"] == "True",
                "n_sc": int(row["n_sc"]),
                "n_vsc": int(row["n_vsc"]),
            }

    races = []
    for path in sorted(PRED_DIR.glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        info = race_info.get(doc["race"]["race_order"], {})
        races.append({
            "id": path.stem,
            **doc["race"],
            **info,
            "metrics": race_metrics(doc["drivers"]),
            "strategy": doc["strategy"],
            "drivers": doc["drivers"],
        })
    races.sort(key=lambda r: r["race_order"])

    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    n = len(races)
    overall = {
        "races": n,
        "mae_model": sum(r["metrics"]["mae_model"] for r in races) / n,
        "mae_grid": sum(r["metrics"]["mae_grid"] for r in races) / n,
        "races_better": sum(r["metrics"]["mae_model"] < r["metrics"]["mae_grid"] for r in races),
        "range_coverage": summary["model0_range_coverage_80"],
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {"overall": overall, "races": races, "summary": summary}
    OUT.write_text("window.SITE_DATA = " + json.dumps(payload, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {n} races; model MAE {overall['mae_model']:.3f} vs grid "
          f"{overall['mae_grid']:.3f}; better than grid in {overall['races_better']} of {n} races")


if __name__ == "__main__":
    main()
