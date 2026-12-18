"""Absolute Pearson correlation of the kept sensors 6, 10 and 16 with the capped RUL on the
development engines, after per-regime scaling, for each subset and seed. Training data only.
Output: results/development/sensor_correlation.csv (cited in Section 4.4)."""
import numpy as np
import pandas as pd

from src import config, data

rows = []
for s in config.SUBSETS:
    df = data.load_train(s)
    for seed in config.SEEDS:
        roles = data.split_engines(df["unit"].unique(), seed)
        dev = df[df["unit"].isin(roles["dev"])]
        norm = data.fit_normaliser(dev, config.N_REGIMES[s], seed)
        d = data.apply_normaliser(dev, norm)
        y = np.minimum(d["rul"], config.RUL_CAP)
        for c in ["s6", "s10", "s16"]:
            if c in d:
                rows.append({"subset": s, "seed": seed, "sensor": c, "abs_r": abs(np.corrcoef(d[c], y)[0, 1])})
t = pd.DataFrame(rows)
out = t.groupby(["subset", "sensor"])["abs_r"].agg(["min", "max", "mean"]).round(2).reset_index()
out.to_csv(config.RESULTS_DIR / "development" / "sensor_correlation.csv", index=False)
print(out.to_string(index=False))
