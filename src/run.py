"""Train, save and apply the three models.

    python -m src.run            train all models (about 12 hours on a 2-core CPU) and predict
                                 calibration and validation cuts
    python -m src.run --pool     predict the calibration pool with the saved models (about 1 minute)
    python -m src.run --final    predict the official test engines with the saved models
Options: --subsets FD001 ... --seeds 0 ... --models ridge gb dcnn
Finished files are skipped, so an interrupted run can simply be started again.
"""
import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd

from src import config, data, models


def _rows(fit, X, y, ids, name, subset, seed, set_name):
    """Predictions and native intervals of one model on one set, as a table."""
    point, sd = models.predict(fit, X)
    out = pd.DataFrame({"subset": subset, "seed": seed, "model": name, "set": set_name,
                        "sample": ids, "engine": [str(i).split("_")[0] for i in ids],
                        "y": y, "pred": point})
    for p in config.LEVELS:
        lo, hi = models.native_interval(fit, X, p, point, sd)
        out[f"lo_{int(p*100)}"], out[f"hi_{int(p*100)}"] = lo, hi
    return out


def _model_file(subset, seed, name):
    """Path of a saved model."""
    return config.RESULTS_DIR / "development" / "models" / f"{subset}_seed{seed}_{name}.joblib"


def load_model(subset, seed, name, n_steps, n_sensors):
    """Reload a model saved in development."""
    saved = joblib.load(_model_file(subset, seed, name))
    fit = saved["fit"]
    if name == "dcnn":
        net = models.DCNN(n_steps, n_sensors)
        net.load_state_dict(fit.pop("state"))
        net.eval()
        fit["model"] = net
    return fit, saved["log"]


def run_pool(subset, seed, which=("ridge", "gb", "dcnn")):
    """Point predictions of the saved models on the calibration pool: every calibration and
    validation engine, cut POOL_CUTS_PER_ENGINE times like a test engine."""
    w, k = config.WINDOWS[subset], config.N_REGIMES[subset]
    df = data.load_train(subset)
    roles = data.split_engines(df["unit"].unique(), seed)
    norm = data.fit_normaliser(df[df["unit"].isin(roles["dev"])], k, seed)
    units = np.concatenate([roles["cal"], roles["val"]])
    pool = data.truncate_like_test(df, units, seed + 4000, config.POOL_CUTS_PER_ENGINE, w)
    X, y, ids = data.make_windows(data.apply_normaliser(pool, norm), w, id_col="sample", last_only=True)
    frames = []
    for name in which:
        fit, _ = load_model(subset, seed, name, X.shape[1], X.shape[2])
        frames.append(pd.DataFrame({"subset": subset, "seed": seed, "model": name, "set": "pool",
                                    "sample": ids, "engine": [str(i).split("_")[0] for i in ids],
                                    "y": y, "pred": models.predict(fit, X)[0]}))
    return pd.concat(frames, ignore_index=True)


def run_one(subset, seed, final=False, which=("ridge", "gb", "dcnn")):
    """One subset and seed: split the engines, fit the preprocessing, train (or reload) the models
    and predict calibration and validation cuts; with final=True also the official test engines."""
    w, k = config.WINDOWS[subset], config.N_REGIMES[subset]
    df = data.load_train(subset)
    roles = data.split_engines(df["unit"].unique(), seed)
    dev = df[df["unit"].isin(roles["dev"])]

    norm = data.fit_normaliser(dev, k, seed)
    X_dev, y_dev, g_dev = data.make_windows(data.apply_normaliser(dev, norm), w)

    cal = data.truncate_like_test(df, roles["cal"], seed + 1000, config.CAL_CUTS_PER_ENGINE, w)
    val = data.truncate_like_test(df, roles["val"], seed + 2000, config.VAL_CUTS_PER_ENGINE, w)
    sets = {"cal": data.make_windows(data.apply_normaliser(cal, norm), w, id_col="sample", last_only=True),
            "val": data.make_windows(data.apply_normaliser(val, norm), w, id_col="sample", last_only=True)}
    if final:
        test_df, test_rul = data.load_test(subset)
        assert test_df["unit"].nunique() == len(test_rul)
        log_short = int((test_df.groupby("unit").size() < w).sum())   # padded (rule in data.make_windows)
        test_df = test_df.copy()
        test_df["rul"] = 0  # placeholder; true RUL attached below
        Xt, _, ids_t = data.make_windows(data.apply_normaliser(test_df, norm), w, id_col="unit", last_only=True)
        yt = np.minimum(test_rul[ids_t - 1], config.RUL_CAP).astype(np.float32)
        sets["test"] = (Xt, yt, ids_t)
        sets["test_uncapped"] = (Xt, test_rul[ids_t - 1].astype(np.float32), ids_t)

    def fold_data(tr_units, va_units):
        # normaliser refitted on the fold's training engines only
        tr, va = dev[dev["unit"].isin(tr_units)], dev[dev["unit"].isin(va_units)]
        nm = data.fit_normaliser(tr, k, seed)
        Xtr, ytr, _ = data.make_windows(data.apply_normaliser(tr, nm), w)
        Xva, yva, _ = data.make_windows(data.apply_normaliser(va, nm), w)
        return Xtr, ytr, Xva, yva

    model_dir = config.RESULTS_DIR / "development" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_file = lambda name: _model_file(subset, seed, name)
    load = lambda name: load_model(subset, seed, name, X_dev.shape[1], X_dev.shape[2])

    def save(name, fit, entry):
        store = {k: v for k, v in fit.items() if k != "model"}
        if name == "dcnn":
            store["state"] = fit["model"].state_dict()
        else:
            store["model"] = fit["model"]
        joblib.dump({"fit": store, "log": entry}, model_file(name))

    if final:
        # the final run only predicts with the models saved in development
        fits, log = {}, {"subset": subset, "seed": seed, "n_dev_windows": int(len(X_dev))}
        for name in which:
            fits[name], log[name] = load(name)
    else:
        fits, log = {}, {"subset": subset, "seed": seed, "n_dev_windows": int(len(X_dev))}
        folds = models.engine_folds(g_dev, fold_data) if {"ridge", "gb"} & set(which) and not final else None
        for name in which:
            if model_file(name).exists():          # resume after an interruption
                fits[name], log[name] = load(name)
                continue
            t = time.time()
            if name == "ridge":
                fits[name] = models.fit_ridge(X_dev, y_dev, folds)
            elif name == "gb":
                fits[name] = models.fit_gb(X_dev, y_dev, seed, folds)
            else:
                # early stopping on 20% of development engines, held out by engine
                stop_units = np.random.default_rng(seed + 3000).choice(
                    roles["dev"], size=int(round(0.2 * len(roles["dev"]))), replace=False)
                in_stop = np.isin(g_dev, stop_units)
                curve = []
                fits[name] = models.fit_dcnn(X_dev[~in_stop], y_dev[~in_stop], seed,
                                             X_dev[in_stop], y_dev[in_stop], log=curve,
                                             ckpt=model_dir / f"{subset}_seed{seed}_dcnn_training.pt")
                log["dcnn_curve"] = [[round(a, 4), round(b, 4)] for a, b in curve]
                fits[name]["train_mask"] = ~in_stop
            log[name] = {"params": fits[name]["params"], "cv_mae": fits[name].get("cv_mae"),
                         "seconds": round(time.time() - t)}
            if name == "dcnn":
                log[name]["curve"] = log.pop("dcnn_curve")
            save(name, fits[name], log[name])
            print(f"  {subset} seed {seed} {name}: {log[name]['seconds']} s {log[name]['params']}", flush=True)

    # all full windows of the validation engines: same kind of samples as the training windows,
    # so train MAE vs this MAE is a like-for-like over-/under-fitting check
    val_full = df[df["unit"].isin(roles["val"])]
    X_vf, y_vf, _ = data.make_windows(data.apply_normaliser(val_full, norm), w)

    if final:
        log["test_engines_padded"] = log_short
    frames = []
    for name, fit in fits.items():
        mask = fit.get("train_mask", np.ones(len(X_dev), dtype=bool))  # windows the weights were fitted on
        pt, _ = models.predict(fit, X_dev[mask])
        log[name]["train_mae"] = float(np.abs(y_dev[mask] - pt).mean())
        log[name]["val_windows_mae"] = float(np.abs(y_vf - models.predict(fit, X_vf)[0]).mean())
        for set_name, (X, y, ids) in sets.items():
            frames.append(_rows(fit, X, y, ids, name, subset, seed, set_name))
    return pd.concat(frames, ignore_index=True), log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--pool", action="store_true")
    ap.add_argument("--subsets", nargs="+", default=config.SUBSETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=config.SEEDS)
    ap.add_argument("--models", nargs="+", default=["ridge", "gb", "dcnn"])
    args = ap.parse_args()
    if args.pool:
        out = config.RESULTS_DIR / "development" / "pool"
        out.mkdir(parents=True, exist_ok=True)
        for seed in args.seeds:
            for s in args.subsets:
                f = out / f"{s}_seed{seed}.csv.gz"
                if not f.exists():
                    run_pool(s, seed, args.models).to_csv(f, index=False)
                    print("pool", s, seed, flush=True)
        return
    out = config.RESULTS_DIR / ("final" if args.final else "development") / "predictions"
    out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for s in args.subsets:
            tag = "" if len(args.models) == 3 else "_" + "-".join(args.models)
            if (out / f"{s}_seed{seed}{tag}.csv.gz").exists():
                continue                                   # already finished
            preds, log = run_one(s, seed, final=args.final, which=args.models)
            preds.to_csv(out / f"{s}_seed{seed}{tag}.csv.gz", index=False)
            (out / f"{s}_seed{seed}{tag}_log.json").write_text(json.dumps(log, indent=2))
            print(s, seed, json.dumps({m: [log[m]["train_mae"], log[m]["val_windows_mae"], log[m]["params"]]
                                       for m in args.models}), flush=True)


if __name__ == "__main__":
    main()
