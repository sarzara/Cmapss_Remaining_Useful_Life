"""Build every table, figure and verdict from saved predictions. No number is typed by hand.

    python -m src.report final       Chapter 5 tables, figures and verdicts, appendix tables A1 and A4
    python -m src.report data        Table 4.1
    python -m src.report settings    Tables A2 and A3 (A3 needs the saved models)
"""
import json
import sys

import numpy as np
import pandas as pd

from src import config, data, evaluation, statistics


def _load(kind):
    """All saved predictions and training logs of one run ('development' or 'final')."""
    d = config.RESULTS_DIR / kind / "predictions"
    preds = pd.concat([pd.read_csv(f, dtype={"engine": str, "sample": str}) for f in sorted(d.glob("*.csv.gz"))],
                      ignore_index=True)
    logs = [json.loads(f.read_text()) for f in sorted(d.glob("*_log.json"))]
    return preds, logs


def _load_pool():
    """Pool predictions of the saved models (python -m src.run --pool)."""
    d = config.RESULTS_DIR / "development" / "pool"
    files = sorted(d.glob("*.csv.gz"))
    assert files, "pool predictions missing: run python -m src.run --pool"
    return pd.concat([pd.read_csv(f, dtype={"engine": str, "sample": str}) for f in files], ignore_index=True)


def data_table():
    """Table 4.1 from the training files. Test-engine counts are the published ones
    (Saxena et al., 2008; Javanmardi & Hüllermeier, 2023)."""
    checks = {s: data.data_summary(s) for s in config.SUBSETS}
    published_test = {"FD001": 100, "FD002": 259, "FD003": 100, "FD004": 248}
    faults = {"FD001": 1, "FD002": 1, "FD003": 2, "FD004": 2}
    rows = [{"Subset": s, "Train engines": c["engines"], "Test engines": published_test[s],
             "Conditions": config.N_REGIMES[s], "Fault modes": faults[s],
             "Train rows": f"{c['rows']:,}",
             "Length min / median / max": f"{c['length_min']} / {c['length_median']:.0f} / {c['length_max']}",
             "Window": config.WINDOWS[s]} for s, c in checks.items()]
    out = config.RESULTS_DIR / "tables"
    out.mkdir(exist_ok=True)
    t = pd.DataFrame(rows)
    (out / "table_4_1_data.md").write_text(_md_table(t, [8, 8, 8, 12, 8, 8, 17, 9]))
    return t


def _md_table(df, dashes):
    """Pipe table whose dash counts set relative column widths in the Word output."""
    lines = ["| " + " | ".join(df.columns) + " |",
             "|" + "|".join("-" * d for d in dashes) + "|"]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


# Chapter 5: tables, figures and verdicts

MODEL_NAMES = {"ridge": "Ridge", "gb": "GB", "dcnn": "DCNN"}
COLORS = {"ridge": "#257de0", "gb": "#f47230", "dcnn": "#00b894"}   # validated slots 1-3
MARKERS = {"ridge": "o", "gb": "s", "dcnn": "^"}


def _ci(draws, level=0.95):
    """Percentile interval of bootstrap draws."""
    return statistics.interval(draws, level)


def _fmt(est, ci, d=3):
    """Estimate with its interval as text, e.g. 0.917 [0.899, 0.935]."""
    return f"{est:.{d}f} [{ci[0]:.{d}f}, {ci[1]:.{d}f}]"


def results(kind="final", target="test"):
    """All Chapter 5 tables, figures and hypothesis verdicts from saved predictions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    preds, _ = _load(kind)
    out = config.RESULTS_DIR / kind / "tables"
    out.mkdir(parents=True, exist_ok=True)
    # conformal results are averaged over the repeated calibration sets drawn from the pool
    pool = _load_pool()
    trial_log = []
    ts = statistics.seed_table(preds, target_set=target, pool=pool, trial_log=trial_log)
    t = statistics.average(ts)
    cols = ["ae", "se", "cov_conf", "cov_mond", "w_nat", "w_conf", "w_mond", "mond_own"] + \
           [f"cov_nat_{int(p*100)}" for p in config.LEVELS]
    W = statistics.wide(t, cols)
    R = statistics.Resampler(ts, W)
    mean = lambda c, m: R(c, m).mean(1)
    models = statistics.MODELS

    # Table 5.1 accuracy
    rows = []
    for m in models:
        rmse_draws = np.sqrt(mean("se", m))
        rows.append({"Model": MODEL_NAMES[m], "MAE [95% CI]": _fmt(W[("ae", m)].mean(), _ci(mean("ae", m)), 2),
                     "RMSE [95% CI]": _fmt(float(np.sqrt(W[("se", m)].mean())), _ci(rmse_draws), 2)})
    t51 = pd.DataFrame(rows)
    (out / "table_5_1_accuracy.md").write_text(_md_table(t51, [8, 24, 24]))

    # Table 5.2 intervals at 90%
    rows = []
    for m in models:
        ce = statistics.ce_draws(R, m)
        ce_est = evaluation.calibration_error({p: W[(f"cov_nat_{int(p*100)}", m)].mean() for p in config.LEVELS})
        for name, cov, wid in [("Native", "cov_nat_90", "w_nat"), ("Split conformal", "cov_conf", "w_conf"),
                               ("Mondrian conformal", "cov_mond", "w_mond")]:
            rows.append({"Model": MODEL_NAMES[m], "Interval": name,
                         "Coverage at 90% [95% CI]": _fmt(W[(cov, m)].mean(), _ci(mean(cov, m))),
                         "Mean width (cycles)": f"{W[(wid, m)].mean():.1f}",
                         "Calibration error [95% CI]": _fmt(ce_est, _ci(ce)) if name == "Native" else "–"})
    t52 = pd.DataFrame(rows)
    (out / "table_5_2_intervals.md").write_text(_md_table(t52, [7, 14, 20, 10, 20]))

    # Table 5.3 coverage by remaining-life band (conformal)
    band_of = t[["subset", "engine", "band"]].drop_duplicates().set_index(["subset", "engine"])["band"]
    bands = band_of.reindex(W.index).to_numpy()   # same row order as W
    labels = ["0–24", "25–49", "50–74", "75–125"]
    rows = []
    for b, lab in enumerate(labels):
        r = {"RUL band (cycles)": lab, "Engines": int((bands == b).sum())}
        for m in models:
            r[f"{MODEL_NAMES[m]} split"] = f"{W[('cov_conf', m)].to_numpy()[bands == b].mean():.3f}"
            r[f"{MODEL_NAMES[m]} Mondrian"] = f"{W[('cov_mond', m)].to_numpy()[bands == b].mean():.3f}"
        rows.append(r)
    t53 = pd.DataFrame(rows)
    (out / "table_5_3_bands.md").write_text(_md_table(t53, [10, 7] + [8] * 6))

    # Table 5.4 verdicts
    v1, d1 = statistics.decide_h1(W, R)
    v2, d2 = statistics.decide_h2(W, R)
    v3, d3 = statistics.decide_h3(W, R, bands)
    t54 = pd.DataFrame([{"Hypothesis": "H1 native calibration follows accuracy", "Verdict": v1},
                        {"Hypothesis": "H2 split conformal reaches 90% ± 3 points", "Verdict": v2},
                        {"Hypothesis": "H3 conformal coverage differs between models in a life band", "Verdict": v3}])
    (out / "table_5_4_verdicts.md").write_text(_md_table(t54, [40, 14]))
    detail = {"H1": d1, "H2": d2, "H3": d3, "n_engines": int(len(W)), "n_boot": int(R.idx.shape[0]), "n_seeds": int(len(R.seeds))}
    (out / "hypothesis_details.json").write_text(json.dumps(detail, indent=2, default=float))

    # Figure 5.1 native coverage against nominal level
    fig, ax = plt.subplots(figsize=(5.2, 4.2), dpi=200)
    ax.plot([0.7, 0.95], [0.7, 0.95], color="#9c9c9c", lw=1, ls="--", zorder=1)
    ax.text(0.935, 0.948, "ideal", color="#666666", fontsize=8, ha="right")
    for m in models:
        y = [W[(f"cov_nat_{int(p*100)}", m)].mean() for p in config.LEVELS]
        ax.plot(config.LEVELS, y, color=COLORS[m], lw=2, marker=MARKERS[m], ms=7,
                markeredgecolor="white", markeredgewidth=1.5, label=MODEL_NAMES[m], zorder=3)
    ax.set_xlabel("Nominal coverage", color="#191919")
    ax.set_ylabel("Observed coverage", color="#191919")
    ax.set_xlim(0.72, 0.93)
    lo = min(0.6, min(W[(f"cov_nat_{int(p*100)}", m)].mean() for m in models for p in config.LEVELS) - 0.03)
    ax.set_ylim(lo, 1.0)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#9c9c9c"); ax.spines["bottom"].set_color("#9c9c9c")
    ax.tick_params(colors="#666666", labelsize=8)
    ax.grid(axis="y", color="#efefef", lw=0.8)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "figure_5_1_native_calibration.png")
    plt.close(fig)

    # Figure 5.2 conformal coverage by band (split and Mondrian side by side)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), dpi=200, sharey=True)
    xs = np.arange(len(labels))
    width = 0.26
    for ax, col, title in [(axes[0], "cov_conf", "Split conformal"), (axes[1], "cov_mond", "Mondrian conformal")]:
        for i, m in enumerate(models):
            vals = [W[(col, m)].to_numpy()[bands == b].mean() for b in range(len(labels))]
            ax.bar(xs + (i - 1) * width, vals, width=width - 0.03, color=COLORS[m], label=MODEL_NAMES[m],
                   edgecolor="white", linewidth=1, hatch=[None, "//", ".."][i], zorder=2)
        ax.axhline(config.MAIN_LEVEL, color="#666666", lw=1, ls="--", zorder=3)
        ax.set_xticks(xs, labels, fontsize=8, color="#666666")
        ax.set_title(title, fontsize=9, color="#191919")
        ax.set_xlabel("True RUL band (cycles)", fontsize=8, color="#191919")
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        ax.spines["left"].set_color("#9c9c9c"); ax.spines["bottom"].set_color("#9c9c9c")
        ax.tick_params(colors="#666666", labelsize=8)
        ax.grid(axis="y", color="#efefef", lw=0.8, zorder=0)
    axes[0].set_ylabel("Coverage at 90%", fontsize=8, color="#191919")
    axes[0].set_ylim(0, 1.05)
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, frameon=False, fontsize=8, loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out / "figure_5_2_band_coverage.png")
    plt.close(fig)

    # Appendix: per-subset accuracy and coverage
    rows = []
    for (sbs, m), g in t.groupby(["subset", "model"]):
        rows.append({"Subset": sbs, "Model": MODEL_NAMES[m], "Engines": len(g), "MAE": f"{g['ae'].mean():.2f}",
                     "RMSE": f"{np.sqrt(g['se'].mean()):.2f}", "Native cov.": f"{g['cov_nat_90'].mean():.3f}",
                     "Split cov.": f"{g['cov_conf'].mean():.3f}", "Mondrian cov.": f"{g['cov_mond'].mean():.3f}",
                     "Mondrian own group": f"{g['mond_own'].mean():.2f}"})
    (out / "table_A1_per_subset.md").write_text(_md_table(pd.DataFrame(rows), [7, 7, 7, 6, 6, 8, 8, 9, 9]))

    # Table A4: what a single calibration set gives (split conformal coverage at 90% per calibration set)
    tl = pd.DataFrame(trial_log)
    rows = []
    for (sbs, m), g in tl.groupby(["subset", "model"]):
        c = g["coverage"].to_numpy()
        rows.append({"Subset": sbs, "Model": MODEL_NAMES[m], "Calibration sets": len(c),
                     "Mean": f"{c.mean():.3f}", "5th percentile": f"{np.quantile(c, 0.05):.3f}",
                     "95th percentile": f"{np.quantile(c, 0.95):.3f}"})
    (out / "table_A4_calibration_spread.md").write_text(_md_table(pd.DataFrame(rows), [7, 7, 11, 6, 10, 10]))
    return t51, t52, t53, t54, detail


def tuning_table():
    """Appendix table: selected settings per subset and seed, and how flat the GB CV surface is."""
    import joblib
    from src import models
    rows = []
    for f in sorted((config.RESULTS_DIR / "development" / "models").glob("*_gb.joblib")):
        sub, seed = f.stem.split("_")[0], int(f.stem.split("_")[1][4:])
        fit = joblib.load(f)["fit"]
        grid = {tuple(int(v) for v in k.strip("()").split(",")): v for k, v in fit["cv_grid"].items()}
        best = min(grid.values())
        b = min(grid, key=grid.get)
        steps = [models.GB_GRID["max_leaf_nodes"], models.GB_GRID["min_samples_leaf"], models.GB_ITERS]
        edge_gain = 0.0   # CV gain of the last grid step, for each setting chosen at the top of its range
        for i, values in enumerate(steps):
            if b[i] == max(values):
                prev = list(b); prev[i] = sorted(values)[-2]
                edge_gain = max(edge_gain, 100 * (grid[tuple(prev)] - best) / grid[tuple(prev)])
        ridge = joblib.load(f.with_name(f.name.replace("_gb", "_ridge")))["fit"]
        dcnn_f = f.with_name(f.name.replace("_gb", "_dcnn"))
        dcnn = joblib.load(dcnn_f)["fit"]["params"]["best_epoch"] if dcnn_f.exists() else None
        df = data.load_train(sub)
        dev = df[df["unit"].isin(data.split_engines(df["unit"].unique(), seed)["dev"])]
        n_sens = len(data.fit_normaliser(dev, config.N_REGIMES[sub], seed)["sensors"])
        rows.append({"Subset": sub, "Seed": seed, "Sensors": n_sens, "Ridge alpha": ridge["params"]["alpha"],
                     "GB leaves / min leaf / trees": "{max_leaf_nodes} / {min_samples_leaf} / {max_iter}".format(**fit["params"]),
                     "GB CV MAE": f"{best:.2f}",
                     "GB settings within 1% of best": sum(v <= 1.01 * best for v in grid.values()),
                     "GB gain of last grid step (%)": f"{edge_gain:.2f}",
                     "DCNN best epoch": dcnn})
    t = pd.DataFrame(rows)
    out = config.RESULTS_DIR / "tables"
    out.mkdir(exist_ok=True)
    (out / "table_A3_tuning.md").write_text(_md_table(t, [7, 5, 6, 7, 14, 8, 10, 10, 8]))
    return t


def settings_table():
    """Appendix table A2: every setting, read from the code itself."""
    from src import models
    rows = [
        ("Data", "Subsets", ", ".join(config.SUBSETS)),
        ("Data", "Seeds", ", ".join(map(str, config.SEEDS))),
        ("Data", "Engine roles (dev / cal / val)", " / ".join(f"{v:.0%}" for v in config.SPLIT_FRACTIONS.values())),
        ("Data", "Cuts per calibration / validation engine", f"{config.CAL_CUTS_PER_ENGINE} / {config.VAL_CUTS_PER_ENGINE}"),
        ("Conformal", "Calibration sets per subset and seed (final run)",
         f"{config.N_CAL_SPLITS}, drawn from the pool of calibration and validation engines, "
         f"{config.POOL_CUTS_PER_ENGINE} cuts per pool engine, one cut per drawn engine"),
        ("Data", "Target", f"min(RUL, {config.RUL_CAP})"),
        ("Data", "Windows FD001–FD004", ", ".join(str(config.WINDOWS[s_]) for s_ in config.SUBSETS)),
        ("Data", "Sensors", "all 21, minus those constant within every regime on development engines"),
        ("Data", "Regimes (k-means clusters) FD001–FD004", ", ".join(str(config.N_REGIMES[s_]) for s_ in config.SUBSETS)),
        ("Ridge", "Penalty grid (5-fold engine CV, MAE)", ", ".join(map(str, models.RIDGE_ALPHAS))),
        ("GB", "Max leaf nodes", ", ".join(map(str, models.GB_GRID["max_leaf_nodes"]))),
        ("GB", "Min samples per leaf", ", ".join(map(str, models.GB_GRID["min_samples_leaf"]))),
        ("GB", "Number of trees", ", ".join(map(str, models.GB_ITERS))),
        ("GB", "Built-in early stopping", "off"),
        ("DCNN", "Architecture", "4 × conv (10 filters, 10×1), conv (1 filter, 3×1), dropout 0.5, dense 100, tanh; outputs mean and log-variance"),
        ("DCNN", "Training", "Adam, lr 1e-3 then 1e-4 after epoch 200, batch 512, ≤ 250 epochs"),
        ("DCNN", "Early stopping", f"20% of development engines held out by engine; patience {models.DCNN_PATIENCE} epochs"),
        ("Intervals", "Nominal levels", ", ".join(f"{p:.2f}" for p in config.LEVELS)),
        ("Intervals", "Mondrian groups (predicted RUL)", "< 50, 50–100, ≥ 100; fallback below " + str(config.MONDRIAN_MIN_ENGINES) + " engines"),
        ("Statistics", "Bootstrap resamples", str(config.N_BOOT)),
        ("Statistics", "H2 tolerance / H3 margin", f"±{config.H2_TOLERANCE:.2f} / ±{config.H3_MARGIN:.2f}"),
        ("Statistics", "Remaining-life bands", "0–24, 25–49, 50–74, 75–125"),
    ]
    t = pd.DataFrame(rows, columns=["Stage", "Setting", "Value"])
    out = config.RESULTS_DIR / "tables"
    out.mkdir(exist_ok=True)
    (out / "table_A2_settings.md").write_text(_md_table(t, [8, 22, 40]))
    return t


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "final"
    if kind == "data":
        print(data_table().to_string(index=False))
    if kind == "settings":
        print(settings_table().to_string(index=False))
        print(tuning_table().to_string(index=False))
    if kind == "final":
        for x in results("final", "test")[:4]:
            print(x.to_string(index=False))
