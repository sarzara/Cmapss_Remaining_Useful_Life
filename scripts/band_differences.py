"""Conformal coverage differences between models within each remaining-life band, on validation
engines (development data only). Cited in Section 5.2.
Output: results/development/band_differences.csv."""
import pandas as pd

from src import config, evaluation, report, statistics

preds, _ = report._load("development")
W = statistics.wide(statistics.engine_table(preds, "val"), ["cov_conf", "y"])
bands = evaluation.band(W[("y", "dcnn")].to_numpy())
rows = []
for b in range(len(config.RUL_BANDS) - 1):
    m = bands == b
    for a, c in statistics.PAIRS:
        diff = W[("cov_conf", a)].to_numpy()[m].mean() - W[("cov_conf", c)].to_numpy()[m].mean() if m.any() else float("nan")
        rows.append({"band": b, "n_engines": int(m.sum()), "pair": f"{a}-{c}", "diff": round(diff, 3)})
t = pd.DataFrame(rows)
t.to_csv(config.RESULTS_DIR / "development" / "band_differences.csv", index=False)
print(t.to_string(index=False)); print("max |diff|:", t["diff"].abs().max())
