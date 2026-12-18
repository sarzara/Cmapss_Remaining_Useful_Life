"""Expected outcomes of the H2 and H3 rules under the final procedure: conformal
intervals averaged over N_CAL_SPLITS repeated calibration sets, two-level bootstrap.

Residuals are simulated as exchangeable engines with a Gaussian copula. Their dependence is
estimated from the validation cuts (development data only):
  engine effect (shared by models, cuts, seeds)          alpha = corr(other model, other cut)
  cut effect (shared by the three models on one cut)     beta  = corr(other model, same cut) - alpha
  engine x model effect                                   gamma = corr(same model, other cut) - alpha
Test engines keep their cut in every seed; pool engines get a cached cut per trial. Band shares of
test engines are taken from the uniform pool cuts. No test data are used.
Output: results/development/power_simulation.txt
"""
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from src import config, report

N_TEST = {"FD001": 100, "FD002": 259, "FD003": 100, "FD004": 248}   # published test-engine counts
P, TOL, MARGIN = config.MAIN_LEVEL, config.H2_TOLERANCE, config.H3_MARGIN
M, S, R, K, B = 3, len(config.SEEDS), config.N_CAL_SPLITS, config.POOL_CUTS_PER_ENGINE, 1000


def dependence():
    p, _ = report._load("development")
    v = p[p["set"] == "val"].copy()
    v["cut"] = v["sample"].str.split("_").str[1]
    v["z"] = v.assign(r=(v["y"] - v["pred"]).abs()).groupby(["subset", "seed", "model"])["r"] \
        .transform(lambda x: norm.ppf((rankdata(x) - 0.5) / len(x)))
    W = v.pivot_table(index=["subset", "seed", "engine"], columns=["model", "cut"], values="z")
    ms, cuts = ["ridge", "gb", "dcnn"], sorted(v["cut"].unique())
    c = lambda a, b: np.corrcoef(W[a], W[b])[0, 1]
    same_model = np.mean([c((m, i), (m, j)) for m in ms for i in cuts for j in cuts if i < j])
    same_cut = np.mean([c((a, i), (b, i)) for a in ms for b in ms if a < b for i in cuts])
    other = np.mean([c((a, i), (b, j)) for a in ms for b in ms if a < b for i in cuts for j in cuts if i != j])
    return other, same_cut - other, same_model - other


def simulate(rng, dep, n_cal, n_pool, shares, shift_band0=0.0, shift_all=0.0):
    """Per-engine coverage (models x seeds x engines) averaged over R calibration sets, and bands."""
    a, b, g = dep
    d = 1 - a - b - g
    cov, bands = [], []
    for s, nt in N_TEST.items():
        k = int(np.ceil((n_cal[s] + 1) * P))
        band = rng.choice(4, size=nt, p=shares)
        zt = (np.sqrt(a) * rng.normal(size=nt) + np.sqrt(b) * rng.normal(size=nt)
              + np.sqrt(g) * rng.normal(size=(M, nt)))[:, None, :] + np.sqrt(d) * rng.normal(size=(M, S, nt))
        zt = zt + shift_all
        zt[0, :, band == 0] += shift_band0                  # model 0 covers less in band 0 (alternative)
        c = np.empty((M, S, nt))
        for sd in range(S):
            Ep, Gp = rng.normal(size=n_pool[s]), rng.normal(size=(M, n_pool[s]))
            Dk, Nk = rng.normal(size=(n_pool[s], K)), rng.normal(size=(M, n_pool[s], K))   # cached cuts
            eng = np.argsort(rng.random((R, n_pool[s])), axis=1)[:, :n_cal[s]]
            cut = rng.integers(0, K, size=eng.shape)
            zc = (np.sqrt(a) * Ep[eng] + np.sqrt(b) * Dk[eng, cut])[None] + np.sqrt(g) * Gp[:, eng] \
                 + np.sqrt(d) * Nk[:, eng, cut]
            q = np.sort(zc, axis=2)[:, :, k - 1]                                            # (M, R)
            c[:, sd, :] = (zt[:, sd, :, None] < q[:, None, :]).mean(2)
        cov.append(c); bands.append(band)
    return cov, bands


def decide(rng, cov, bands):
    w = np.stack([np.bincount(x, minlength=S) for x in rng.integers(0, S, (B, S))]).astype(float)
    w /= w.sum(1, keepdims=True)
    V = np.concatenate([np.einsum("bs,mst->mbt", w, c) for c in cov], axis=2)      # (M, B, engines)
    band = np.concatenate(bands)
    strata = np.concatenate([np.full(c.shape[2], i) for i, c in enumerate(cov)])
    idx = np.concatenate([np.flatnonzero(strata == i)[rng.integers(0, (strata == i).sum(), (B, (strata == i).sum()))]
                          for i in range(len(cov))], axis=1)
    X = np.take_along_axis(V, np.broadcast_to(idx, (M,) + idx.shape), 2)            # resampled engines
    h2 = [(np.quantile(X[m].mean(1), 0.05) >= P - TOL) and (np.quantile(X[m].mean(1), 0.95) <= P + TOL)
          for m in range(M)]
    lvl = 1 - config.FAMILY_ALPHA / 12
    status = []
    for bb in range(4):
        mask = band[idx] == bb
        n = mask.sum(1)
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            dr = np.where(n > 0, ((X[i] - X[j]) * mask).sum(1) / np.maximum(n, 1), np.nan)
            lo, hi = np.nanquantile(dr, [(1 - lvl) / 2, 1 - (1 - lvl) / 2])
            e_lo, e_hi = np.nanquantile(dr, [0.05, 0.95])
            status.append("different" if lo > MARGIN or hi < -MARGIN else
                          "equivalent" if -MARGIN <= e_lo and e_hi <= MARGIN else "unclear")
    h3 = ("supported" if "different" in status else
          "not supported" if all(x == "equivalent" for x in status) else "inconclusive")
    return np.array(h2), h3


def run(label, dep, n_cal, n_pool, shares, reps, seed, **shift):
    rng = np.random.default_rng(seed)
    h2, h3, cov_all, gap0 = [], [], [], []
    for _ in range(reps):
        cov, bands = simulate(rng, dep, n_cal, n_pool, shares, **shift)
        a, b = decide(rng, cov, bands)
        h2.append(a); h3.append(b)
        c = np.concatenate([x.mean(1) for x in cov], axis=1); bd = np.concatenate(bands)
        cov_all.append(c.mean()); gap0.append(c[1, bd == 0].mean() - c[0, bd == 0].mean())
    h2, h3 = np.array(h2), pd.Series(h3).value_counts(normalize=True).round(2).to_dict()
    return (f"{label}: mean coverage {np.mean(cov_all):.3f}, band-0 gap model 2 - model 1 {np.mean(gap0):.3f}; "
            f"H2 supported per model {h2.mean(0).round(2).tolist()}, all three {h2.all(1).mean():.2f}; "
            f"H3 outcomes {h3}")


import sys
RE = int(sys.argv[1]) if len(sys.argv) > 1 else 500
RE3 = int(sys.argv[2]) if len(sys.argv) > 2 else 300

if __name__ == "__main__":
    from src import data
    n_cal, n_pool = {}, {}
    for s in config.SUBSETS:
        roles = data.split_engines(data.load_train(s)["unit"].unique(), 0)
        n_cal[s], n_pool[s] = len(roles["cal"]), len(roles["cal"]) + len(roles["val"])
    pool = report._load_pool()
    y = np.minimum(pool.loc[pool["model"] == "ridge", "y"], config.RUL_CAP)
    shares = np.bincount(np.digitize(y, config.RUL_BANDS[1:-1]), minlength=4) / len(y)
    dep = dependence()
    lines = [f"dependence (engine, cut, engine x model): {np.round(dep, 3).tolist()}",
             f"band shares assumed for test engines: {np.round(shares, 3).tolist()}",
             run("base case", dep, n_cal, n_pool, shares, RE, 1),
             run("stronger engine dependence (0.40, 0.30, 0.20)", (0.40, 0.30, 0.20), n_cal, n_pool, shares, RE, 2),
             run("true coverage about 0.86 (all models)", dep, n_cal, n_pool, shares, RE3, 3, shift_all=0.25),
             run("one model lower in band 0-24 (gap shown)", dep, n_cal, n_pool, shares, RE3, 4, shift_band0=0.75)]
    (config.RESULTS_DIR / "development" / "power_simulation.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
