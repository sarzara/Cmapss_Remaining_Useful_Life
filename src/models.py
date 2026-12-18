"""The three RUL models and their native intervals.

Every model returns, for windows X, a point prediction and a function giving native interval
bounds at a nominal level p. Settings are listed in Section 4.5 of the thesis.
"""
import numpy as np
import torch
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from src import config

RIDGE_ALPHAS = [0.1, 1, 10, 100, 1000]


def _flat(X):
    """Flatten each window (cycles x sensors) into one row for Ridge and GB."""
    return X.reshape(len(X), -1)


# Ridge with a Gaussian interval

def engine_folds(groups, fold_data, n_splits=5):
    """Engine-level folds, built once and shared by all tuned models.

    fold_data(train_units, valid_units) -> (Xtr, ytr, Xva, yva) rebuilds windows with a
    normaliser fitted on the fold's training engines only, so no preprocessing leaks across folds.
    """
    units = np.unique(groups)
    return [fold_data(units[tr], units[va]) for tr, va in GroupKFold(n_splits=n_splits).split(units, groups=units)]


def fit_ridge(X, y, folds):
    """Pick alpha by engine-level 5-fold CV (MAE); sigma = std of out-of-fold residuals."""
    cv_mae, oof = {}, {}
    for a in RIDGE_ALPHAS:
        res = np.concatenate([yva - Ridge(alpha=a).fit(_flat(Xtr), ytr).predict(_flat(Xva))
                              for Xtr, ytr, Xva, yva in folds])
        cv_mae[a], oof[a] = float(np.abs(res).mean()), res
    best = min(cv_mae, key=cv_mae.get)
    model = Ridge(alpha=best).fit(_flat(X), y)
    sigma = oof[best].std()
    return {"kind": "ridge", "model": model, "sigma": sigma, "params": {"alpha": best},
            "cv_mae": cv_mae[best]}


# Gradient boosting with quantile intervals

def _quantiles():
    """Quantile levels needed for the native GB intervals at all nominal levels."""
    qs = {0.5}
    for p in config.LEVELS:
        qs |= {round((1 - p) / 2, 4), round((1 + p) / 2, 4)}
    return sorted(qs)


GB_GRID = {"max_leaf_nodes": [7, 15, 31, 63], "min_samples_leaf": [20, 100, 300]}
GB_ITERS = [100, 200, 300, 500]


def _gb(params, seed, **kw):
    # early_stopping=False: the library default splits off random rows, which mixes windows of
    # the same engine between its training and validation parts (leakage, late stopping)
    return HistGradientBoostingRegressor(early_stopping=False, random_state=seed, **params, **kw)


def fit_gb(X, y, seed, folds):
    """Grid over tree size, leaf size and number of trees, chosen by engine-level 5-fold CV (MAE).
    The quantile models for the native interval reuse the selected settings."""
    scores = {}
    for leaves in GB_GRID["max_leaf_nodes"]:
        for msl in GB_GRID["min_samples_leaf"]:
            err = {it: [] for it in GB_ITERS}
            for Xtr, ytr, Xva, yva in folds:
                m = _gb({"max_leaf_nodes": leaves, "min_samples_leaf": msl}, seed,
                        max_iter=max(GB_ITERS)).fit(_flat(Xtr), ytr)
                for it, pred in enumerate(m.staged_predict(_flat(Xva)), start=1):
                    if it in err:
                        err[it].append(np.abs(yva - pred))
            for it in GB_ITERS:
                scores[(leaves, msl, it)] = float(np.concatenate(err[it]).mean())
    leaves, msl, it = min(scores, key=scores.get)
    params = {"max_leaf_nodes": leaves, "min_samples_leaf": msl, "max_iter": it}
    fit = _fit_gb_settings(X, y, seed, params)
    fit["cv_mae"], fit["cv_grid"] = scores[(leaves, msl, it)], {str(k): v for k, v in scores.items()}
    return fit


def _fit_gb_settings(X, y, seed, params):
    """GB point and quantile models with given settings."""
    Xf = _flat(X)
    point = _gb(params, seed).fit(Xf, y)
    qmodels = {q: _gb(params, seed, loss="quantile", quantile=q).fit(Xf, y)
               for q in _quantiles() if q != 0.5}
    return {"kind": "gb", "model": point, "qmodels": qmodels, "params": params, "cv_mae": None}


# DCNN (Li et al., 2018) with a mean-variance output

class DCNN(torch.nn.Module):
    """Network of Li, Ding and Sun (2018): 4 conv layers (10 filters, 10x1, zero padding), a conv layer
    with 1 filter (3x1), flatten, dropout 0.5, dense 100, tanh, Xavier normal initialisation.
    The last layer has two outputs (mean and log-variance) instead of one."""

    def __init__(self, window, n_sensors):
        super().__init__()
        layers, c_in = [], 1
        for _ in range(4):
            # zero padding keeps the window length unchanged (explicit, since the kernel length is even)
            layers += [torch.nn.ZeroPad2d((0, 0, 4, 5)), torch.nn.Conv2d(c_in, 10, (10, 1)), torch.nn.Tanh()]
            c_in = 10
        layers += [torch.nn.Conv2d(10, 1, (3, 1), padding="same"), torch.nn.Tanh(), torch.nn.Flatten(),
                   torch.nn.Dropout(0.5), torch.nn.Linear(window * n_sensors, 100), torch.nn.Tanh(),
                   torch.nn.Linear(100, 2)]
        self.net = torch.nn.Sequential(*layers)
        for m in self.net:                      # Xavier normal initialisation (Li et al., 2018, p. 7)
            if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
                torch.nn.init.xavier_normal_(m.weight)
                torch.nn.init.zeros_(m.bias)

    def forward(self, x):
        out = self.net(x.unsqueeze(1))
        return out[:, 0], out[:, 1].clamp(-10, 10)  # mean, log-variance (clamped for stability)


def _nll(net, X, y):
    """Gaussian negative log-likelihood of the network on held-out windows."""
    with torch.no_grad():
        mu, logvar = net(X)
        return torch.nn.functional.gaussian_nll_loss(mu, y, logvar.exp(), full=False).item()


DCNN_PATIENCE = 30   # stop when the held-out NLL has not improved for this many epochs


def fit_dcnn(X, y, seed, X_stop=None, y_stop=None, epochs=250, batch=512, log=None, ckpt=None):
    """Gaussian negative log-likelihood; Adam, lr 1e-3 then 1e-4 after epoch 200 (Li et al., 2018).

    Early stopping: if held-out development engines (X_stop, y_stop) are given, the weights of the
    epoch with the lowest held-out NLL are kept. Targets are divided by RUL_CAP inside training only.
    ckpt: optional file path; training state (including random-number states) is saved every
    10 epochs, so an interrupted fit resumes exactly where it stopped.
    """
    import copy
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = DCNN(X.shape[1], X.shape[2])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y / config.RUL_CAP)
    if X_stop is not None:
        Xs, ys = torch.from_numpy(X_stop), torch.from_numpy(y_stop / config.RUL_CAP)
    best, best_state, best_epoch, start = np.inf, None, epochs, 0
    if ckpt is not None and ckpt.exists():
        st = torch.load(ckpt, weights_only=False)
        net.load_state_dict(st["net"])
        opt.load_state_dict(st["opt"])
        best, best_state, best_epoch, start = st["best"], st["best_state"], st["best_epoch"], st["epoch"]
        rng.bit_generator.state = st["np_rng"]
        torch.set_rng_state(st["torch_rng"])
        if log is not None:
            log.extend(st["log"])
    for ep in range(start, epochs):
        if X_stop is not None and ep - best_epoch >= DCNN_PATIENCE and best_epoch < epochs:
            break                     # patience exhausted: later epochs cannot change the kept weights
        if ep == 200:
            for g in opt.param_groups:
                g["lr"] = 1e-4
        net.train()
        order = rng.permutation(len(X))
        total = 0.0
        for i in range(0, len(X), batch):
            idx = torch.from_numpy(order[i:i + batch])
            mu, logvar = net(Xt[idx])
            loss = torch.nn.functional.gaussian_nll_loss(mu, yt[idx], logvar.exp(), full=False)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        net.eval()
        stop_loss = _nll(net, Xs, ys) if X_stop is not None else np.nan
        if log is not None:
            log.append((total / len(X), stop_loss))
        if X_stop is not None and stop_loss < best:
            best, best_state, best_epoch = stop_loss, copy.deepcopy(net.state_dict()), ep + 1
        if ckpt is not None and (ep + 1) % 10 == 0 and ep + 1 < epochs:
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "best": best,
                        "best_state": best_state, "best_epoch": best_epoch, "epoch": ep + 1,
                        "np_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                        "log": list(log) if log is not None else []}, ckpt)
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    if ckpt is not None and ckpt.exists():
        ckpt.unlink()
    return {"kind": "dcnn", "model": net, "params": {"best_epoch": best_epoch}}


# Common interface

def predict(fit, X):
    """Point prediction and native standard deviation (None for GB, which uses quantiles)."""
    if fit["kind"] == "ridge":
        return fit["model"].predict(_flat(X)), np.full(len(X), fit["sigma"])
    if fit["kind"] == "gb":
        return fit["model"].predict(_flat(X)), None
    with torch.no_grad():
        mu, logvar = fit["model"](torch.from_numpy(X))
    return mu.numpy() * config.RUL_CAP, np.exp(0.5 * logvar.numpy()) * config.RUL_CAP


def native_interval(fit, X, p, point=None, sd=None):
    """Native interval at nominal level p."""
    if point is None:
        point, sd = predict(fit, X)
    if fit["kind"] == "gb":
        lo_q, hi_q = round((1 - p) / 2, 4), round((1 + p) / 2, 4)
        q = np.sort(np.stack([fit["qmodels"][lo_q].predict(_flat(X)),
                              fit["qmodels"][hi_q].predict(_flat(X))]), axis=0)  # crossing quantiles sorted
        return q[0], q[1]
    z = norm.ppf((1 + p) / 2)
    return point - z * sd, point + z * sd
