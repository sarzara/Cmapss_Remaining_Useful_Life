# Accurate but Overconfident? Point Accuracy and Interval Calibration of RUL Models on NASA C-MAPSS

Code for the MSc thesis of Sahar Zare (GISMA University of Applied Sciences, M598).

**Research question:** do remaining-useful-life (RUL) models with a lower point-prediction error also give better prediction intervals?

Three models (ridge regression, gradient boosting, a deep convolutional neural network) are compared on the four NASA C-MAPSS subsets, each with its own native interval and with split conformal intervals.

## Quick start

```bash
pip install -r requirements.txt
python -m src.report final              # all tables, figures and hypothesis verdicts of Chapter 5
python -m scripts.additional_analyses   # additional analyses of Section 5.8
python -m scripts.h2_sensitivity        # Table A5, sensitivity of H2 to the tolerance
```

Results are written to `results/final/`. They are built from the saved predictions, so no training is needed.

## Google Colab

Open `CMAPSS_thesis.ipynb` in Colab and run the cells from top to bottom.

## Retrain from scratch (optional, about 12 hours on CPU)

```bash
python -m src.run            # train all models
python -m src.run --pool     # predict the calibration pool
python -m src.run --final    # predict the test engines
python -m src.report final
```

## Tests

```bash
python -m pytest -q
```

## Folders

| Folder | Content |
|---|---|
| `src/` | data handling, models, conformal intervals, statistics, reports |
| `scripts/` | power simulation, sensor correlations, additional analyses |
| `tests/` | automated tests |
| `data/raw/` | NASA C-MAPSS data (Saxena et al., 2008) |
| `results/` | saved predictions, tables and figures |

The hypotheses, decision rules and their amendments, fixed before the test data were opened, are in `ANALYSIS_PLAN.md`.

## Data

Saxena, A., Goebel, K., Simon, D. and Eklund, N. 2008. Damage propagation modeling for aircraft engine run-to-failure simulation. *Proceedings of the 1st International Conference on Prognostics and Health Management (PHM08)*. Denver, CO.
