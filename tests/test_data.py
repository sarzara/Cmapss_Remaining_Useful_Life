"""Data tests: file integrity, engine roles, truncation, normalisation and windows."""
import hashlib

import numpy as np
import pytest

from src import config, data


def test_raw_files_match_checksums():
    """The 13 data files are byte-identical to the copies used in the thesis."""
    lines = (config.RAW_DIR / "SHA256SUMS.txt").read_text().split("\n")
    expected = dict(reversed(l.split()) for l in lines if l.strip())
    assert len(expected) == 13
    for name, digest in expected.items():
        assert hashlib.sha256((config.RAW_DIR / name).read_bytes()).hexdigest() == digest, name


@pytest.mark.parametrize("subset", config.SUBSETS)
def test_training_data_are_complete(subset):
    """No missing values; cycles start at 1 and increase by one (checked inside data_summary)."""
    data.data_summary(subset)


@pytest.mark.parametrize("subset", config.SUBSETS)
@pytest.mark.parametrize("seed", config.SEEDS)
def test_each_engine_has_exactly_one_role(subset, seed):
    units = data.load_train(subset)["unit"].unique()
    roles = data.split_engines(units, seed)
    allocated = np.concatenate(list(roles.values()))
    assert len(allocated) == len(set(allocated)) == len(units)
    assert set(roles["dev"]).isdisjoint(roles["cal"])
    assert set(roles["dev"]).isdisjoint(roles["val"])
    assert set(roles["cal"]).isdisjoint(roles["val"])


def test_split_is_reproducible():
    units = data.load_train("FD001")["unit"].unique()
    a, b = data.split_engines(units, 3), data.split_engines(units, 3)
    assert all((a[k] == b[k]).all() for k in a)


def test_truncation_looks_like_test_engines():
    df = data.load_train("FD001")
    roles = data.split_engines(df["unit"].unique(), 0)
    w = config.WINDOWS["FD001"]
    val = data.truncate_like_test(df, roles["val"], 0, config.VAL_CUTS_PER_ENGINE, w)
    per_sample = val.groupby("sample")
    assert per_sample["rul"].min().min() >= 1          # stops before failure
    assert per_sample["cycle"].max().min() >= w        # one full window available
    assert val["sample"].nunique() == len(roles["val"]) * config.VAL_CUTS_PER_ENGINE


def test_normaliser_uses_development_statistics_only():
    df = data.load_train("FD002")
    roles = data.split_engines(df["unit"].unique(), 0)
    dev = df[df["unit"].isin(roles["dev"])]
    norm = data.fit_normaliser(dev, n_regimes=6)
    z = data.apply_normaliser(dev, norm)
    assert z["regime"].nunique() == 6
    sens = norm["sensors"]
    assert z[sens].to_numpy().min() >= -1 - 1e-9
    assert z[sens].to_numpy().max() <= 1 + 1e-9
    other = df[df["unit"].isin(roles["cal"])]
    zo = data.apply_normaliser(other, norm)         # other engines may fall outside [-1, 1]
    assert zo[sens].notna().all().all() and list(zo.filter(regex=r"^s\d+$").columns) == sens
    # constant sensors are dropped, informative ones kept (development engines of FD002, seed 0)
    assert {"s1", "s5", "s18", "s19"}.isdisjoint(sens) and {"s6", "s10", "s16"} <= set(sens)


def test_windows_shapes_and_capped_target():
    df = data.load_train("FD001")
    w = config.WINDOWS["FD001"]
    X, y, ids = data.make_windows(df[df["unit"] <= 3], w)
    lengths = df[df["unit"] <= 3].groupby("unit").size()
    assert X.shape == ((lengths - w + 1).sum(), w, 21)
    assert y.max() <= config.RUL_CAP and y.min() == 0
    Xl, yl, _ = data.make_windows(df[df["unit"] <= 3], w, last_only=True)
    assert Xl.shape == (3, w, 21) and (yl == 0).all()


def test_short_trajectory_is_padded_with_its_first_cycle():
    df = data.load_train("FD001")
    short = df[(df["unit"] == 1) & (df["cycle"] <= 10)]
    X, y, _ = data.make_windows(short, 30, last_only=True)
    assert X.shape == (1, 30, 21)
    assert (X[0, :20] == X[0, 20]).all()       # padding repeats the first cycle
    assert np.allclose(X[0, 20:], short.filter(regex=r"^s\d+$").to_numpy())
