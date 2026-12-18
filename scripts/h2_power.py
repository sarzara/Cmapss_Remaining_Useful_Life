"""Expected outcome of the H2 rule for one model under ideal exchangeability.
Each seed's conformal threshold has conditional coverage Beta(k, n+1-k) with n calibration engines
(Vovk et al., 2005); test engines are covered with that probability. The two-level bootstrap of
src/statistics.py is applied and the share of runs judged 'supported' is reported. Two cases bound
the truth: engine outcomes independent across seeds, and shared engine difficulty across seeds.
Uses no data. Output: results/development/h2_power.txt."""
import numpy as np

from src import config

N_TEST = {"FD001": 100, "FD002": 259, "FD003": 100, "FD004": 248}   # published test-engine counts
N_CAL = {"FD001": 20, "FD002": 52, "FD003": 20, "FD004": 50}       # calibration engines (20% of training)


def share_supported(shared, reps=300, n_boot=1000, seed=7):
    rng = np.random.default_rng(seed)
    p, n_seeds = config.MAIN_LEVEL, len(config.SEEDS)
    lo_b, hi_b = p - config.H2_TOLERANCE, p + config.H2_TOLERANCE
    hits = 0
    for _ in range(reps):
        X, strata = [], []
        for j, (s, n) in enumerate(N_TEST.items()):
            nc = N_CAL[s]
            k = int(np.ceil((nc + 1) * p))
            c = rng.beta(k, nc + 1 - k, size=n_seeds)
            u = rng.random(n)[:, None] if shared else rng.random((n, n_seeds))
            X.append((u < c).astype(float))
            strata.append(np.full(n, j))
        X, strata = np.vstack(X), np.concatenate(strata)
        counts = np.stack([np.bincount(d, minlength=n_seeds) for d in rng.integers(0, n_seeds, (n_boot, n_seeds))])
        V = (counts @ X.T) / counts.sum(1, keepdims=True)
        draws = np.zeros(n_boot)
        for j in range(len(N_TEST)):
            pos = np.flatnonzero(strata == j)
            draws += np.take_along_axis(V, pos[rng.integers(0, len(pos), (n_boot, len(pos)))], 1).sum(1)
        lo, hi = np.quantile(draws / len(strata), [0.05, 0.95])
        hits += lo_b <= lo and hi <= hi_b
    return hits / reps


if __name__ == "__main__":
    lines = [f"independent across seeds: {share_supported(False):.2f}",
             f"shared engine difficulty: {share_supported(True):.2f}"]
    (config.RESULTS_DIR / "development" / "h2_power.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
