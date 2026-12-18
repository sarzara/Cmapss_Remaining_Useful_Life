"""Additional analyses (not pre-specified), computed after the final run from the saved final
predictions with the same two-level bootstrap. They do not change any hypothesis verdict.
Output: results/final/additional_analyses.json and .md"""
import json

import numpy as np
import pandas as pd

from src import config, evaluation, report, statistics

MODELS, PAIRS = statistics.MODELS, statistics.PAIRS
preds, _ = report._load("final")
pool = report._load_pool()
ts = statistics.seed_table(preds, "test", pool=pool)
t = statistics.average(ts)
cols = ["ae", "se", "cov_nat_90", "cov_conf", "cov_mond", "w_conf", "w_mond", "w_nat"]
W = statistics.wide(t, cols)
R = statistics.Resampler(ts, W)
subsets = W.index.get_level_values("subset").to_numpy()
bands = t[["subset", "engine", "band"]].drop_duplicates().set_index(["subset", "engine"])["band"].reindex(W.index).to_numpy()
ci = lambda d, lvl=0.95: [round(x, 3) for x in statistics.interval(d, lvl)]
out = {}


def masked_mean(col, m, mask):
    """Bootstrap draws of the mean of col over the engines in mask (resamples without any are dropped)."""
    x, sel = R(col, m), mask[R.idx]
    n = sel.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (x * sel).sum(1) / n, np.nan)


# 1. native coverage at 90% against 0.90, pooled and per subset (95% intervals)
out["1_native_cov90"] = {m: {"pooled": [round(W[("cov_nat_90", m)].mean(), 3), ci(R("cov_nat_90", m).mean(1))],
                             **{s: [round(W[("cov_nat_90", m)][subsets == s].mean(), 3),
                                    ci(masked_mean("cov_nat_90", m, subsets == s))] for s in config.SUBSETS}}
                         for m in MODELS}
# 2. pairwise differences: native coverage at 90% and split conformal width (Bonferroni over 3 pairs)
lvl3 = 1 - config.FAMILY_ALPHA / 3
out["2_pairs"] = {f"{a}-{b}": {"d_native_cov90": [round(W[("cov_nat_90", a)].mean() - W[("cov_nat_90", b)].mean(), 3),
                                                  ci(R("cov_nat_90", a).mean(1) - R("cov_nat_90", b).mean(1), lvl3)],
                               "d_split_width": [round(W[("w_conf", a)].mean() - W[("w_conf", b)].mean(), 2),
                                                 ci(R("w_conf", a).mean(1) - R("w_conf", b).mean(1), lvl3)]}
                  for a, b in PAIRS}
# 3. split conformal coverage per band against 0.90 (Bonferroni over 4 bands x 3 models)
lvl12 = 1 - config.FAMILY_ALPHA / 12
labels = ["0-24", "25-49", "50-74", "75-125"]
out["3_band_cov"] = {m: {labels[b]: [round(W[("cov_conf", m)][bands == b].mean(), 3),
                                     ci(masked_mean("cov_conf", m, bands == b), lvl12)] for b in range(4)}
                     for m in MODELS}
# 4. width per band, split and Mondrian, FD002 and FD004
out["4_band_width"] = {s: {m: {labels[b]: [round(W[("w_conf", m)][(subsets == s) & (bands == b)].mean(), 1),
                                           round(W[("w_mond", m)][(subsets == s) & (bands == b)].mean(), 1)]
                               for b in range(4)} for m in MODELS} for s in ["FD002", "FD004"]}
# 5. expected coverage k/(n+1) for the calibration size, beside the observed split coverage
cal_n = preds[(preds["set"] == "cal") & (preds["seed"] == 0) & (preds["model"] == "ridge")].groupby("subset").size()
out["5_expected_vs_observed"] = {s: {"n_cal": int(cal_n[s]),
                                     "expected": round(int(np.ceil((cal_n[s] + 1) * 0.9)) / (cal_n[s] + 1), 3),
                                     **{m: round(W[("cov_conf", m)][subsets == s].mean(), 3) for m in MODELS}}
                                 for s in config.SUBSETS}
# 6. share of test engines per band against the simulation assumption
counts = np.bincount(bands, minlength=4)
out["6_band_shares"] = {labels[b]: {"engines": int(counts[b]), "share": round(counts[b] / counts.sum(), 3),
                                    "assumed": [0.129, 0.131, 0.13, 0.61][b]} for b in range(4)}
# 7. DCNN RMSE per subset
out["7_dcnn_rmse"] = {s: round(float(np.sqrt(W[("se", "dcnn")][subsets == s].mean())), 2) for s in config.SUBSETS}

(config.RESULTS_DIR / "final" / "additional_analyses.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

# 8. FD002 and FD004: split and Mondrian coverage per band against 0.90
#    (Bonferroni over 4 bands x 3 models x 2 subsets = 24 comparisons per method)
lvl24 = 1 - config.FAMILY_ALPHA / 24
out["8_band_cov_FD002_FD004"] = {
    s: {m: {labels[b]: {"engines": int(((subsets == s) & (bands == b)).sum()),
                        "split": [round(W[("cov_conf", m)][(subsets == s) & (bands == b)].mean(), 3),
                                  ci(masked_mean("cov_conf", m, (subsets == s) & (bands == b)), lvl24)],
                        "mondrian": [round(W[("cov_mond", m)][(subsets == s) & (bands == b)].mean(), 3),
                                     ci(masked_mean("cov_mond", m, (subsets == s) & (bands == b)), lvl24)]}
            for b in range(4)} for m in MODELS} for s in ["FD002", "FD004"]}
# 9. pooled split coverage re-weighted to the band shares assumed in the simulation (uniform cuts)
assumed = np.array([0.129, 0.131, 0.13, 0.61])
out["9_split_cov_reweighted"] = {m: {"observed": round(W[("cov_conf", m)].mean(), 3),
                                     "reweighted_to_uniform_cut_shares": round(float(sum(
                                         assumed[b] * W[("cov_conf", m)][bands == b].mean() for b in range(4))), 3)}
                                 for m in MODELS}
(config.RESULTS_DIR / "final" / "additional_analyses.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ["8_band_cov_FD002_FD004", "9_split_cov_reweighted"]}))

# 10. pooled native coverage at each level (the points of Figure 5.1)
nat = statistics.wide(t, [f"cov_nat_{int(p*100)}" for p in config.LEVELS])
out["10_native_cov_levels"] = {m: {str(p): round(nat[(f"cov_nat_{int(p*100)}", m)].mean(), 3) for p in config.LEVELS}
                               for m in MODELS}
# 11. per-subset summary (descriptive): accuracy, native coverage, CE, widths, Mondrian own-group share
rows = []
for (s, m), g in t.groupby(["subset", "model"]):
    ce = evaluation.calibration_error({p: g[f"cov_nat_{int(p*100)}"].mean() for p in config.LEVELS})
    rows.append({"subset": s, "model": m, "MAE": g["ae"].mean(), "RMSE": np.sqrt(g["se"].mean()),
                 "nat_cov": g["cov_nat_90"].mean(), "nat_CE": ce, "nat_w": g["w_nat"].mean(),
                 "split_cov": g["cov_conf"].mean(), "split_w": g["w_conf"].mean(),
                 "mond_cov": g["cov_mond"].mean(), "mond_w": g["w_mond"].mean(), "own": g["mond_own"].mean()})
pd.DataFrame(rows).round(3).to_csv(config.RESULTS_DIR / "final" / "per_subset_summary.csv", index=False)
(config.RESULTS_DIR / "final" / "additional_analyses.json").write_text(json.dumps(out, indent=1))
print(out["10_native_cov_levels"])
