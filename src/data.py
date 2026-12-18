"""Data loading, engine split, test-like cuts, regime normalisation and input windows."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from src import config


# Loading

def _read(path):
    """Read one C-MAPSS text file into a table with named columns."""
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.iloc[:, :len(config.COLUMNS)]  # files end with trailing spaces -> empty columns
    df.columns = config.COLUMNS
    return df


def load_train(subset):
    """Training trajectories (run to failure) with the true RUL of every row."""
    df = _read(config.RAW_DIR / f"train_{subset}.txt")
    last = df.groupby("unit")["cycle"].transform("max")
    df["rul"] = last - df["cycle"]
    return df


def load_test(subset):
    """Official test trajectories and the true RUL at their last cycle."""
    df = _read(config.RAW_DIR / f"test_{subset}.txt")
    rul = pd.read_csv(config.RAW_DIR / f"RUL_{subset}.txt", header=None).iloc[:, 0].to_numpy()
    return df, rul


# Data summary

def data_summary(subset):
    """Size of the training file of one subset (used for Table 4.1)."""
    df = load_train(subset)
    assert df.isna().sum().sum() == 0, "missing values in the training file"
    # every engine starts at cycle 1 and moves forward by one cycle per row
    steps = df.groupby("unit")["cycle"].agg(lambda c: c.iloc[0] == 1 and (c.diff().dropna() == 1).all())
    assert steps.all(), "cycles do not start at 1 or do not increase by one"
    lengths = df.groupby("unit")["cycle"].max()
    return {"rows": len(df), "engines": df["unit"].nunique(),
            "length_min": int(lengths.min()), "length_median": float(lengths.median()),
            "length_max": int(lengths.max())}


# Engine split

def split_engines(units, seed):
    """Assign each training engine to exactly one role: dev, cal or val."""
    rng = np.random.default_rng(seed)
    units = rng.permutation(np.asarray(units))
    n = len(units)
    n_dev = int(round(config.SPLIT_FRACTIONS["dev"] * n))
    n_cal = int(round(config.SPLIT_FRACTIONS["cal"] * n))
    return {"dev": np.sort(units[:n_dev]),
            "cal": np.sort(units[n_dev:n_dev + n_cal]),
            "val": np.sort(units[n_dev + n_cal:])}


def truncate_like_test(df, units, seed, n_cuts, window):
    """Cut each engine at random cycles, as in the test set, and keep its history up to each cut.

    The cut is drawn uniformly so that at least one full window is kept and at least one cycle
    of life remains (RUL >= 1), mirroring test engines that stop before failure.
    Returns the truncated histories with a new id 'sample' (one per engine and cut).
    """
    rng = np.random.default_rng(seed)
    parts = []
    for u in units:
        eng = df[df["unit"] == u]
        hi = int(eng["cycle"].max()) - 1  # keep RUL >= 1
        lo = min(window, hi)
        for k in range(n_cuts):
            cut = int(rng.integers(lo, hi + 1))
            h = eng[eng["cycle"] <= cut].copy()
            h["sample"] = f"{u}_{k}"
            parts.append(h)
    return pd.concat(parts, ignore_index=True)


# Preprocessing (fit on development engines only)

ALL_SENSORS = [f"s{i}" for i in range(1, 22)]


def fit_normaliser(dev_df, n_regimes, seed=0):
    """Fit operating regimes, select sensors and store per-regime sensor min and max.

    Regimes: KMeans on the three operating settings (6 clusters for FD002/FD004), then a separate
    min-max scaler per regime (Javanmardi & Hüllermeier, 2023).
    Sensors: a sensor is dropped if it is constant within every regime on the development engines,
    since it then carries no information on wear. This applies the criterion of Li et al. (2018)
    to each subset's own data instead of copying their FD001 list.
    """
    ops = dev_df[["op1", "op2", "op3"]].to_numpy()
    km = KMeans(n_clusters=n_regimes, n_init=10, random_state=seed).fit(ops) if n_regimes > 1 else None
    regime = km.predict(ops) if km is not None else np.zeros(len(dev_df), dtype=int)
    sensors = [c for c in ALL_SENSORS
               if max(dev_df.loc[regime == r, c].nunique() for r in range(n_regimes)) > 1]
    stats = {}
    for r in range(n_regimes):
        x = dev_df.loc[regime == r, sensors]
        stats[r] = (x.min().to_numpy(), x.max().to_numpy())
    return {"km": km, "stats": stats, "sensors": sensors}


def apply_normaliser(df, norm, eps=1e-6):
    """Keep the selected sensors and scale each to [-1, 1] within its regime, using development
    statistics only. A sensor constant within one regime is mapped to 0 there."""
    ops = df[["op1", "op2", "op3"]].to_numpy()
    regime = norm["km"].predict(ops) if norm["km"] is not None else np.zeros(len(df), dtype=int)
    out = df.drop(columns=[c for c in ALL_SENSORS if c not in norm["sensors"]])
    out["regime"] = regime
    x = df[norm["sensors"]].to_numpy(dtype=float)
    for r, (lo, hi) in norm["stats"].items():
        m = regime == r
        span = np.where(hi - lo < eps, 1.0, hi - lo)
        centre = np.where(hi - lo < eps, lo, (hi + lo) / 2)
        x[m] = (x[m] - centre) / (span / 2)
    out[norm["sensors"]] = x
    return out


def make_windows(df, window, id_col="unit", last_only=False):
    """Turn normalised trajectories into (window x sensors) inputs and capped RUL targets.

    Training uses full windows only (Li et al., 2018). With last_only=True, each trajectory gives
    its last window only, as for test engines; a trajectory shorter than the window is padded at
    the start by repeating its first cycle.
    """
    X, y, ids = [], [], []
    sensors = [c for c in df.columns if c in ALL_SENSORS]
    for key, g in df.groupby(id_col, sort=True):
        v = g[sensors].to_numpy(dtype=np.float32)
        r = np.minimum(g["rul"].to_numpy(), config.RUL_CAP).astype(np.float32) if "rul" in g else None
        if last_only and len(g) < window:
            v = np.vstack([np.repeat(v[:1], window - len(g), axis=0), v])
            if r is not None:
                r = np.concatenate([np.repeat(r[:1], window - len(g)), r])
        ends = [len(v)] if last_only else range(window, len(v) + 1)
        for e in ends:
            X.append(v[e - window:e])
            y.append(r[e - 1] if r is not None else np.nan)
            ids.append(key)
    return np.stack(X), np.asarray(y, dtype=np.float32), np.asarray(ids)
