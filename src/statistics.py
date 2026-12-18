"""Stage 5: per-engine aggregation, repeated calibration splits, two-level bootstrap and the decision
rules of the three hypotheses. Works on saved predictions only."""
import numpy as np
import pandas as pd

from src import config, evaluation, intervals

MODELS = ["ridge", "gb", "dcnn"]
PAIRS = [("ridge", "gb"), ("ridge", "dcnn"), ("gb", "dcnn")]


# Per-engine tables

def calibration_samples(g):
    """Calibration samples of one subset, seed and model: exactly one per engine."""
    cal = g[g["set"] == "cal"]
    assert cal["engine"].is_unique, "one calibration sample per engine"
    return cal


def calibration_trials(pool_samples, n_cal, subset, seed, n_trials=config.N_CAL_SPLITS):
    """Random calibration sets for one subset and seed. Each trial draws n_cal distinct
    pool engines and one of their cuts. The same trials are used for every model, so all models are
    judged on the same calibration engines and cuts. Returns sample ids, shape (n_trials, n_cal)."""
    cuts = pd.Series(pool_samples).str.split("_", expand=True)
    by_engine = {e: np.sort(c.to_numpy()) for e, c in cuts.groupby(0)[1]}
    engines = np.array(sorted(by_engine))
    rng = np.random.default_rng([config.SUBSETS.index(subset), seed, 6])
    out = np.empty((n_trials, n_cal), dtype=object)
    for t in range(n_trials):
        for j, e in enumerate(rng.choice(engines, size=n_cal, replace=False)):
            out[t, j] = f"{e}_{rng.choice(by_engine[e])}"
    return out


def seed_table(preds, target_set="test", pool=None, trial_log=None):
    """One row per (subset, seed, model, target sample) with its errors and interval outcomes.

    Each calibration engine contributes exactly one test-like cut, so n in the conformal rule is the
    number of calibration engines (single subsampling, Dunn, Wasserman and Ramdas, 2023).
    Without a pool, the fixed calibration engines of each seed are used once. With a pool
   , every conformal outcome is the mean over the repeated calibration sets of
    calibration_trials, i.e. an estimate of the method's expected coverage over calibration sets.
    trial_log, if given, collects the split conformal coverage of each single calibration set.
    """
    rows = []
    pool_by = dict(tuple(pool.groupby(["subset", "seed", "model"]))) if pool is not None else {}
    trials_by = {}
    for (s, seed, m), g in preds.groupby(["subset", "seed", "model"]):
        cal, tgt = calibration_samples(g), g[g["set"] == target_set]
        if tgt.empty:
            continue
        y, pred = tgt["y"].to_numpy(), tgt["pred"].to_numpy()
        r = pd.DataFrame({"subset": s, "seed": seed, "model": m, "engine": tgt["engine"].to_numpy(),
                          "y": y, "ae": evaluation.abs_error(y, pred), "se": (y - pred) ** 2})
        for p in config.LEVELS:
            tag = int(p * 100)
            r[f"cov_nat_{tag}"] = evaluation.covered(y, tgt[f"lo_{tag}"].to_numpy(), tgt[f"hi_{tag}"].to_numpy())
        p = config.MAIN_LEVEL
        r["w_nat"] = evaluation.width(tgt["lo_90"].to_numpy(), tgt["hi_90"].to_numpy())
        if pool is None:
            sets = [(cal["y"].to_numpy(), cal["pred"].to_numpy(), cal["engine"].to_numpy())]
        else:
            pg = pool_by[(s, seed, m)].set_index("sample")
            if (s, seed) not in trials_by:
                trials_by[(s, seed)] = calibration_trials(pg.index.to_numpy(), len(cal), s, seed)
            sets = [(pg.loc[ids, "y"].to_numpy(), pg.loc[ids, "pred"].to_numpy(), pg.loc[ids, "engine"].to_numpy())
                    for ids in trials_by[(s, seed)]]
        cov_c, w_c, cov_m, w_m, own = [], [], [], [], []
        for cy, cp, ce in sets:
            lo, hi = intervals.split_conformal(cy, cp, pred, p)
            cov_c.append(evaluation.covered(y, lo, hi)); w_c.append(evaluation.width(lo, hi))
            lo, hi = intervals.mondrian_conformal(cy, cp, ce, pred, p)
            cov_m.append(evaluation.covered(y, lo, hi)); w_m.append(evaluation.width(lo, hi))
            own.append(intervals.mondrian_own_group(cp, ce, pred).astype(float))
        r["cov_conf"], r["w_conf"] = np.mean(cov_c, axis=0), np.mean(w_c, axis=0)
        r["cov_mond"], r["w_mond"] = np.mean(cov_m, axis=0), np.mean(w_m, axis=0)
        r["mond_own"] = np.mean(own, axis=0)
        if trial_log is not None:
            trial_log.extend({"subset": s, "seed": seed, "model": m, "trial": t, "coverage": float(np.mean(c))}
                             for t, c in enumerate(cov_c))
        rows.append(r)
    return pd.concat(rows, ignore_index=True)


def average(ts):
    """One row per (subset, engine, model): the per-seed values averaged over seeds."""
    t = ts.groupby(["subset", "engine", "model"], as_index=False).mean(numeric_only=True).drop(columns="seed")
    t["band"] = evaluation.band(t["y"].to_numpy())
    return t


def engine_table(preds, target_set="test"):
    return average(seed_table(preds, target_set))


def wide(t, cols):
    """Engines as rows, (column, model) as columns, rows ordered by subset."""
    w = t.pivot_table(index=["subset", "engine"], columns="model", values=cols)
    return w.sort_index()


# Bootstrap

def bootstrap_index(subsets, n_boot=config.N_BOOT, seed=12345):
    """Indices for a stratified engine bootstrap: resample engines within each subset."""
    rng = np.random.default_rng(seed)
    subsets = np.asarray(subsets)
    parts = []
    for s in pd.unique(subsets):
        pos = np.flatnonzero(subsets == s)
        parts.append(pos[rng.integers(0, len(pos), size=(n_boot, len(pos)))])
    return np.concatenate(parts, axis=1)


class Resampler:
    """Two-level bootstrap. Each resample draws the seeds with replacement and the
    engines with replacement within each subset. An engine's value in a resample is its mean over
    the drawn seeds, so the variation between calibration sets (seeds) enters every interval.
    R(col, model) returns a (n_boot, n_engines) array in the row order of W."""

    def __init__(self, ts, W, n_boot=config.N_BOOT, seed=12345):
        self.ts, self.index = ts, W.index
        self.idx = bootstrap_index(W.index.get_level_values("subset"), n_boot, seed)
        self.seeds = np.sort(ts["seed"].unique())
        rng = np.random.default_rng([seed, 1])
        drawn = rng.integers(0, len(self.seeds), size=(n_boot, len(self.seeds)))
        self.counts = np.stack([np.bincount(d, minlength=len(self.seeds)) for d in drawn]).astype(float)

    def __call__(self, col, model):
        x = (self.ts[self.ts["model"] == model]
             .pivot_table(index=["subset", "engine"], columns="seed", values=col)
             .reindex(index=self.index, columns=self.seeds).to_numpy().T)          # seeds x engines
        present = ~np.isnan(x)
        num, den = self.counts @ np.where(present, x, 0.0), self.counts @ present
        with np.errstate(invalid="ignore", divide="ignore"):
            v = np.where(den > 0, num / den, np.nanmean(x, axis=0))   # no drawn seed holds the engine
        return np.take_along_axis(v, self.idx, axis=1)


def interval(draws, level):
    a = (1 - level) / 2
    return float(np.nanquantile(draws, a)), float(np.nanquantile(draws, 1 - a))


def ce_draws(R, model):
    """Bootstrap draws of the native calibration error of one model."""
    devs = [np.abs(R(f"cov_nat_{int(p*100)}", model).mean(axis=1) - p) for p in config.LEVELS]
    return np.mean(devs, axis=0)


# Decision rules

def decide_h1(W, R):
    level = 1 - config.FAMILY_ALPHA / len(PAIRS)
    out, verdicts = [], []
    for a, b in PAIRS:
        d_mae = R("ae", a).mean(1) - R("ae", b).mean(1)
        d_ce = ce_draws(R, a) - ce_draws(R, b)
        mae_ci, ce_ci = interval(d_mae, level), interval(d_ce, level)
        separated = mae_ci[0] > 0 or mae_ci[1] < 0
        ce_sig = ce_ci[0] > 0 or ce_ci[1] < 0
        same_sign = np.sign(np.mean(mae_ci)) == np.sign(np.mean(ce_ci))
        status = ("not separated" if not separated else
                  "concordant" if ce_sig and same_sign else
                  "discordant" if ce_sig else "unclear")
        out.append({"pair": f"{a}-{b}", "dMAE_ci": mae_ci, "dCE_ci": ce_ci, "status": status})
        verdicts.append(status)
    sep = [v for v in verdicts if v != "not separated"]
    if any(v == "discordant" for v in sep):
        verdict = "not supported"
    elif sep and all(v == "concordant" for v in sep):
        verdict = "supported"
    else:
        verdict = "inconclusive"
    return verdict, out


def decide_h2(W, R, col="cov_conf"):
    """Per model: supported if the 90% CI lies inside 0.90 +/- 0.03, not supported if the 95% CI lies
    entirely outside it, otherwise inconclusive. Overall: supported if all three models are supported,
    not supported if any model is not supported, otherwise inconclusive."""
    lo_b, hi_b = config.MAIN_LEVEL - config.H2_TOLERANCE, config.MAIN_LEVEL + config.H2_TOLERANCE
    out, verdicts = [], []
    for m in MODELS:
        draws = R(col, m).mean(1)
        ci90, ci95 = interval(draws, 0.90), interval(draws, 0.95)
        if lo_b <= ci90[0] and ci90[1] <= hi_b:
            v = "supported"
        elif ci95[1] < lo_b or ci95[0] > hi_b:
            v = "not supported"
        else:
            v = "inconclusive"
        out.append({"model": m, "coverage": float(W[(col, m)].mean()), "ci90": ci90, "ci95": ci95, "verdict": v})
        verdicts.append(v)
    verdict = ("supported" if all(v == "supported" for v in verdicts) else
               "not supported" if any(v == "not supported" for v in verdicts) else "inconclusive")
    return verdict, out


def decide_h3(W, R, bands, col="cov_conf"):
    """Coverage difference per band and pair. A resample in which no engine of the band was drawn
    carries no information on that band and is left out (it is not counted as a zero difference)."""
    n_cmp = len(PAIRS) * (len(config.RUL_BANDS) - 1)
    level_diff = 1 - config.FAMILY_ALPHA / n_cmp
    m_ = config.H3_MARGIN
    out = []
    for b in range(len(config.RUL_BANDS) - 1):
        in_b = (bands == b)
        mask = in_b[R.idx]
        n_drawn = mask.sum(1)
        for a, c in PAIRS:
            d = R(col, a) - R(col, c)
            with np.errstate(invalid="ignore", divide="ignore"):
                draws = np.where(n_drawn > 0, (d * mask).sum(1) / n_drawn, np.nan)
            if not in_b.any():
                status, ci_diff, ci_eq = "no engines", (np.nan, np.nan), (np.nan, np.nan)
            else:
                ci_diff, ci_eq = interval(draws, level_diff), interval(draws, 0.90)
                status = ("different" if ci_diff[0] > m_ or ci_diff[1] < -m_ else
                          "equivalent" if -m_ <= ci_eq[0] and ci_eq[1] <= m_ else "unclear")
            diff = W[(col, a)].to_numpy()[in_b].mean() - W[(col, c)].to_numpy()[in_b].mean() if in_b.any() else np.nan
            out.append({"band": b, "pair": f"{a}-{c}", "diff": float(diff), "ci_diff": ci_diff, "ci90": ci_eq,
                        "n_engines": int(in_b.sum()), "resamples_used": int((n_drawn > 0).sum()), "status": status})
    statuses = [o["status"] for o in out]
    verdict = ("supported" if "different" in statuses else
               "not supported" if all(s == "equivalent" for s in statuses) else "inconclusive")
    return verdict, out
