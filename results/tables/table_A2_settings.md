| Stage | Setting | Value |
|--------|----------------------|----------------------------------------|
| Data | Subsets | FD001, FD002, FD003, FD004 |
| Data | Seeds | 0, 1, 2, 3, 4 |
| Data | Engine roles (dev / cal / val) | 60% / 20% / 20% |
| Data | Cuts per calibration / validation engine | 1 / 5 |
| Conformal | Calibration sets per subset and seed (final run) | 100, drawn from the pool of calibration and validation engines, 20 cuts per pool engine, one cut per drawn engine |
| Data | Target | min(RUL, 125) |
| Data | Windows FD001–FD004 | 30, 20, 30, 15 |
| Data | Sensors | all 21, minus those constant within every regime on development engines |
| Data | Regimes (k-means clusters) FD001–FD004 | 1, 6, 1, 6 |
| Ridge | Penalty grid (5-fold engine CV, MAE) | 0.1, 1, 10, 100, 1000 |
| GB | Max leaf nodes | 7, 15, 31, 63 |
| GB | Min samples per leaf | 20, 100, 300 |
| GB | Number of trees | 100, 200, 300, 500 |
| GB | Built-in early stopping | off |
| DCNN | Architecture | 4 × conv (10 filters, 10×1), conv (1 filter, 3×1), dropout 0.5, dense 100, tanh; outputs mean and log-variance |
| DCNN | Training | Adam, lr 1e-3 then 1e-4 after epoch 200, batch 512, ≤ 250 epochs |
| DCNN | Early stopping | 20% of development engines held out by engine; patience 30 epochs |
| Intervals | Nominal levels | 0.75, 0.80, 0.85, 0.90 |
| Intervals | Mondrian groups (predicted RUL) | < 50, 50–100, ≥ 100; fallback below 10 engines |
| Statistics | Bootstrap resamples | 2000 |
| Statistics | H2 tolerance / H3 margin | ±0.03 / ±0.10 |
| Statistics | Remaining-life bands | 0–24, 25–49, 50–74, 75–125 |
