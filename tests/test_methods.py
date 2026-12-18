"""Sanity tests for intervals, statistics and models on synthetic data."""
import numpy as np
import pandas as pd
import pytest

from src import config, intervals, models, statistics


def test_split_conformal_covers_on_exchangeable_data():
    # Average coverage over many trials must lie between p and p + 1/(n+1) (Lei et al., 2018).
    rng = np.random.default_rng(0)
    n, p, hits = 200, 0.9, []
    for _ in range(2000):
        y = rng.normal(size=n + 1)
        lo, hi = intervals.split_conformal(y[:n], np.zeros(n), np.zeros(1), p)
        hits.append(lo[0] <= y[n] <= hi[0])
    cov = np.mean(hits)
    assert p - 0.015 <= cov <= p + 1 / (n + 1) + 0.015


def test_conformal_threshold_is_infinite_when_calibration_too_small():
    assert intervals.conformal_threshold(np.ones(5), 0.9) == np.inf


def test_mondrian_covers_within_groups():
    rng = np.random.default_rng(1)
    n, p = 3000, 0.9
    pred = rng.uniform(0, 125, size=2 * n)
    noise = np.where(pred < 50, 2.0, 15.0)         # heteroscedastic: errors larger for high RUL
    y = pred + rng.normal(size=2 * n) * noise
    eng = np.arange(2 * n)
    lo, hi = intervals.mondrian_conformal(y[:n], pred[:n], eng[:n], pred[n:], p)
    covered = (y[n:] >= lo) & (y[n:] <= hi)
    groups = intervals.mondrian_groups(pred[n:])
    for g in np.unique(groups):
        assert abs(covered[groups == g].mean() - p) < 0.03


def test_bootstrap_is_stratified():
    subsets = np.array(["A"] * 10 + ["B"] * 30)
    idx = statistics.bootstrap_index(subsets, n_boot=50)
    assert idx.shape == (50, 40)
    assert (idx[:, :10] < 10).all() and (idx[:, 10:] >= 10).all()


def _tables(cov_by_model, ae_by_model, n=600, subsets=("FD001", "FD002"), seeds=(0, 1, 2)):
    """Synthetic per-seed table ts, its seed average W and the two-level resampler."""
    rng = np.random.default_rng(2)
    rows = []
    for seed in seeds:
        for m in statistics.MODELS:
            for i in range(n):
                r = {"subset": subsets[i % len(subsets)], "seed": seed, "engine": str(i), "model": m,
                     "y": float(i % 126), "ae": ae_by_model[m] + rng.normal(),
                     "cov_conf": float(rng.random() < cov_by_model[m])}
                for p in config.LEVELS:
                    r[f"cov_nat_{int(p*100)}"] = float(rng.random() < p)
                rows.append(r)
    ts = pd.DataFrame(rows)
    W = statistics.wide(statistics.average(ts), ["ae", "cov_conf"] + [f"cov_nat_{int(p*100)}" for p in config.LEVELS])
    return ts, W


def test_h2_supported_when_coverage_is_on_target():
    ts, W = _tables({"ridge": 0.9, "gb": 0.9, "dcnn": 0.9}, {"ridge": 15, "gb": 14, "dcnn": 13}, n=3000)
    verdict, _ = statistics.decide_h2(W, statistics.Resampler(ts, W, n_boot=300))
    assert verdict == "supported"


def test_h2_not_supported_when_coverage_is_far_off():
    ts, W = _tables({"ridge": 0.75, "gb": 0.9, "dcnn": 0.9}, {"ridge": 15, "gb": 14, "dcnn": 13}, n=3000)
    verdict, _ = statistics.decide_h2(W, statistics.Resampler(ts, W, n_boot=300))
    assert verdict == "not supported"


def test_h1_inconclusive_when_errors_are_equal():
    ts, W = _tables({m: 0.9 for m in statistics.MODELS}, {m: 15 for m in statistics.MODELS})
    verdict, _ = statistics.decide_h1(W, statistics.Resampler(ts, W, n_boot=300))
    assert verdict == "inconclusive"


def test_two_level_bootstrap_carries_seed_variation():
    """Coverage that changes only between seeds (calibration sets) must widen the interval."""
    ts, W = _tables({m: 0.9 for m in statistics.MODELS}, {m: 15 for m in statistics.MODELS},
                    n=400, seeds=(0, 1, 2, 3, 4))
    ts["cov_conf"] = (ts["seed"] % 2 == 0).astype(float)        # all engines covered in seeds 0, 2, 4 only
    W = statistics.wide(statistics.average(ts), ["cov_conf"])
    draws = statistics.Resampler(ts, W, n_boot=500)("cov_conf", "ridge").mean(1)
    lo, hi = statistics.interval(draws, 0.95)
    assert hi - lo > 0.3                                         # engine-only bootstrap would give width 0


def test_h3_does_not_count_missing_bands_as_zero():
    """A small band with a constant difference of 0.5 must stay 'different'; an empty band gets no verdict."""
    ts, W = _tables({m: 0.9 for m in statistics.MODELS}, {m: 15 for m in statistics.MODELS}, n=200)
    ts.loc[ts["model"] == "ridge", "cov_conf"] = 1.0
    ts.loc[ts["model"] != "ridge", "cov_conf"] = 0.5
    W = statistics.wide(statistics.average(ts), ["cov_conf"])
    bands = np.full(len(W), 3)
    bands[:2] = 1                                                # band 1: two engines, band 0: none
    verdict, rows = statistics.decide_h3(W, statistics.Resampler(ts, W, n_boot=400), bands)
    band1 = [r for r in rows if r["band"] == 1 and r["pair"] == "ridge-gb"][0]
    assert band1["status"] == "different" and band1["ci_diff"][0] > 0.4
    assert all(r["status"] == "no engines" for r in rows if r["band"] == 0)
    assert verdict == "supported"


def test_mondrian_own_group_flags_small_groups():
    pred_cal = np.r_[np.full(12, 20.0), np.full(3, 120.0)]      # group <50 has 12 engines, group >=100 has 3
    own = intervals.mondrian_own_group(pred_cal, np.arange(15), np.array([10.0, 130.0, 70.0]))
    assert own.tolist() == [True, False, False]


def test_model_shapes():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(64, 15, 14)).astype(np.float32)
    y = rng.uniform(0, 125, size=64).astype(np.float32)
    fit = models.fit_dcnn(X, y, seed=0, X_stop=X[:16], y_stop=y[:16], epochs=3, batch=32)
    assert 1 <= fit["params"]["best_epoch"] <= 3
    point, sd = models.predict(fit, X)
    assert point.shape == (64,) and sd.shape == (64,) and (sd > 0).all()
    lo, hi = models.native_interval(fit, X, 0.9)
    assert (lo <= point).all() and (point <= hi).all()
    groups = np.repeat(np.arange(8), 8)
    folds = models.engine_folds(groups, lambda tr, va: (X[np.isin(groups, tr)], y[np.isin(groups, tr)],
                                                        X[np.isin(groups, va)], y[np.isin(groups, va)]))
    gb = models.fit_gb(X, y, seed=0, folds=folds)
    assert gb["params"]["max_iter"] in models.GB_ITERS
    lo, hi = models.native_interval(gb, X, 0.9)
    assert (lo <= hi).all()


def test_one_calibration_sample_per_engine():
    assert config.CAL_CUTS_PER_ENGINE == 1
    ok = pd.DataFrame({"set": "cal", "engine": ["1", "2"], "y": 1.0, "pred": 0.0})
    assert len(statistics.calibration_samples(ok)) == 2
    bad = pd.DataFrame({"set": "cal", "engine": ["1", "1"], "y": 1.0, "pred": 0.0})
    with pytest.raises(AssertionError):
        statistics.calibration_samples(bad)


def test_engine_level_conformal_covers_new_engines():
    # Engines differ (random effect), cuts within an engine are correlated. With one cut per
    # calibration engine, coverage of a new engine's cut must reach p (exchangeable engines).
    rng = np.random.default_rng(4)
    n_eng, p, hits = 20, 0.9, []
    for _ in range(3000):
        effect = rng.normal(size=n_eng + 1) * 3          # engine-specific bias of the model
        scores_cal = np.abs(effect[:n_eng] + rng.normal(size=n_eng))
        q = intervals.conformal_threshold(scores_cal, p)
        hits.append(abs(effect[n_eng] + rng.normal()) <= q)
    assert np.mean(hits) >= p - 0.012


def test_calibration_trials_are_reproducible_and_one_cut_per_engine():
    samples = np.array([f"{e}_{c}" for e in range(40) for c in range(20)])
    a = statistics.calibration_trials(samples, 20, "FD001", 0, n_trials=50)
    b = statistics.calibration_trials(samples, 20, "FD001", 0, n_trials=50)
    assert a.shape == (50, 20) and (a == b).all()
    engines = np.vectorize(lambda x: x.split("_")[0])(a)
    assert all(len(set(row)) == 20 for row in engines)            # distinct engines within a trial
    assert len({tuple(sorted(row)) for row in engines}) > 1        # calibration sets differ


def _synthetic_preds_and_pool(rng, n_cal=20, n_pool=40, n_cuts=20, n_test=3000):
    """Exchangeable engines: every residual is standard normal, one model, one seed."""
    base = {"subset": "FD001", "seed": 0, "model": "ridge"}
    def frame(set_name, ids):
        y = rng.uniform(0, 125, len(ids)); pred = y + rng.normal(size=len(ids))
        f = pd.DataFrame({**base, "set": set_name, "sample": ids, "engine": [i.split("_")[0] for i in ids],
                          "y": y, "pred": pred})
        for p in config.LEVELS:
            f[f"lo_{int(p*100)}"], f[f"hi_{int(p*100)}"] = pred - 2, pred + 2
        return f
    preds = pd.concat([frame("cal", [f"{e}_0" for e in range(n_cal)]),
                       frame("test", [f"t{e}" for e in range(n_test)])], ignore_index=True)
    pool = frame("pool", [f"{e}_{c}" for e in range(n_pool) for c in range(n_cuts)])
    return preds, pool[["subset", "seed", "model", "set", "sample", "engine", "y", "pred"]]


def test_repeated_splits_estimate_expected_coverage():
    """Averaged over 100 calibration sets of 20 engines, coverage is close to its expectation
    k/(n+1) = 19/21, and the single-set coverages spread widely around it."""
    preds, pool = _synthetic_preds_and_pool(np.random.default_rng(4))
    log = []
    ts = statistics.seed_table(preds, "test", pool=pool, trial_log=log)
    assert abs(ts["cov_conf"].mean() - 19 / 21) < 0.02
    single = np.array([r["coverage"] for r in log])
    assert len(single) == config.N_CAL_SPLITS and single.std() > 0.02
