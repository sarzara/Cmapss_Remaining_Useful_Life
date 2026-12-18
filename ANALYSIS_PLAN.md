# Analysis plan

Written on 14 December 2026, before any model was trained. Amended six times on 15 December 2026, before the test data were opened (listed at the end). This file shows the plan as it stood when the test data were opened. The test data were used once, in the final run.

## Question and hypotheses

**Research question.** Do RUL models with a lower point-prediction error also give better prediction intervals?

Models: Ridge, gradient boosting (GB) and the DCNN of Li et al. (2018). All hypotheses are tested on the official test engines of FD001–FD004 pooled (one prediction per engine, averaged over 5 seeds).

| | Hypothesis | Intervals |
|---|---|---|
| H1 | A model with lower MAE also has lower calibration error | native |
| H2 | Split conformal reaches 90% coverage within ±3 percentage points | conformal |
| H3 | Coverage differs between models by more than 10 points within at least one remaining-life band | conformal |

## Decision rules

All intervals come from a two-level bootstrap: seeds first, then test engines within each subset (2,000 resamples, paired differences).

**H1** (3 model pairs, Bonferroni intervals at 1 − 0.05/3 for ΔMAE and ΔCE).
- A pair is *separated* if the ΔMAE interval excludes 0; a separated pair is *concordant* if the ΔCE interval excludes 0 with the same sign, *discordant* if with the opposite sign.
- Supported: at least one separated pair, and all separated pairs concordant. Not supported: at least one discordant pair. Otherwise inconclusive.

**H2** (per model; expected coverage over calibration sets).
- Supported: the 90% interval lies inside [0.87, 0.93]. Not supported: the 95% interval lies entirely outside. Otherwise inconclusive.
- Overall: supported if all three models are supported; not supported if any model is not supported; otherwise inconclusive.

**H3** (3 pairs × 4 bands = 12 coverage differences).
- *Different*: the Bonferroni interval (1 − 0.05/12) lies entirely outside [−0.10, 0.10]. *Equivalent*: the 90% interval lies entirely inside.
- Supported: at least one comparison is different. Not supported: all 12 are equivalent. Otherwise inconclusive.
- A resample that draws no engine of a band is left out for that band.

## Data and models

- Target: min(RUL, 125). Windows: 30, 20, 30, 15 cycles (FD001–FD004).
- Engines per seed: 60% development, 20% calibration, 20% validation. Calibration and validation engines are cut like test engines (uniform cut, RUL ≥ 1).
- Preprocessing fitted on development engines only: a sensor is removed if it is constant within every operating regime; FD002/FD004 use KMeans (6 regimes) and min-max scaling per regime.
- Ridge: Gaussian interval from out-of-fold residuals; alpha by engine-level 5-fold CV.
- GB: quantile models for the interval; leaves, samples per leaf and trees chosen by the same CV; built-in early stopping off.
- DCNN: mean and log-variance outputs, Gaussian negative log-likelihood; epochs (≤ 250) by early stopping on 20% of development engines.
- Models are trained once and saved; the final run only predicts on the test engines.

## Conformal intervals

- Score |y − ŷ|. Threshold: the ⌈(n + 1)p⌉-th smallest residual, n = number of calibration engines, one cut per engine.
- All conformal results are the mean over 100 calibration sets per subset and seed, drawn from a pool of calibration and validation engines (20 cuts each). The same sets are used for all models.
- Mondrian: the same procedure within predicted-RUL groups (< 50, 50–100, ≥ 100); a group with fewer than 10 engines uses the pooled threshold.

## Metrics

MAE and RMSE; coverage and mean width at 90%; calibration error = mean |coverage − nominal| over 0.75, 0.80, 0.85, 0.90. Remaining-life bands (true capped RUL): 0–24, 25–49, 50–74, 75–125. All verdicts are reported, including inconclusive ones.

## Expected outcomes (stated before the test data were opened)

From `scripts/power_simulation.py` (`results/development/power_simulation.txt`):
- H2: all three models supported in 0.90 of simulated runs if conformal works; 0.69 with stronger engine dependence; 0.00 if true coverage is 0.86.
- H3: with no true difference, "not supported" in 1.00 of runs; with one model 0.18 lower in one band, "supported" in 0.67.
- On validation engines, coverage differences between models within a band were at most 0.026 (`scripts/band_differences.py`).

## Amendments (all on 15 December 2026, before the test data were opened)

1. Data handling and DCNN aligned with the anchor study (Javanmardi & Hüllermeier, 2023); Bonferroni used only for "at least one difference" claims.
2. Every model tuned on development engines, after a check showed that unequal tuning would make H1 unfair.
3. Conformal threshold computed from one cut per calibration engine (n counts engines, not cuts).
4. Sensors removed by a rule (constant within every regime) instead of a fixed list (`scripts/sensor_correlation.py`).
5. Two-level bootstrap; H3 rule for bands without engines; H2 overall rule completed; expected outcomes recorded.
6. All conformal results averaged over 100 calibration sets; H2 defined as expected coverage (Angelopoulos & Bates, 2023).
