"""All settings of the study in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"

SUBSETS = ["FD001", "FD002", "FD003", "FD004"]

# Seeds: each seed draws a new engine split and a new model initialisation.
SEEDS = [0, 1, 2, 3, 4]

# Share of training engines per role. Validation engines are truncated like test engines.
SPLIT_FRACTIONS = {"dev": 0.6, "cal": 0.2, "val": 0.2}

# Test-like truncation points per engine. A calibration engine gives exactly one cut, like a test
# engine, so n in the conformal rule counts engines. Validation results are averaged per engine.
VAL_CUTS_PER_ENGINE = 5
CAL_CUTS_PER_ENGINE = 1

# Repeated calibration sets: calibration and validation engines form one pool per subset and seed.
# Each pool engine is cut POOL_CUTS_PER_ENGINE times; every conformal result is the mean over
# N_CAL_SPLITS random calibration sets of the calibration size, one cut per drawn engine
# (Angelopoulos and Bates, 2023).
POOL_CUTS_PER_ENGINE = 20
N_CAL_SPLITS = 100

# Analysis settings
# Choices below follow Javanmardi & Hüllermeier (2023), who reuse Li et al. (2018).
RUL_CAP = 125                      # target = min(RUL, RUL_CAP)
WINDOWS = {"FD001": 30, "FD002": 20, "FD003": 30, "FD004": 15}   # input window (cycles)
N_REGIMES = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}     # KMeans clusters on operating settings
LEVELS = [0.75, 0.80, 0.85, 0.90]  # nominal coverage levels for calibration error
MAIN_LEVEL = 0.90                  # level for coverage, width and hypotheses
RUL_BANDS = [0, 25, 50, 75, RUL_CAP + 1]   # true (capped) RUL bands: [0,25) [25,50) [50,75) [75,125]
MONDRIAN_LIMITS = [0, 50, 100, float("inf")]  # groups by predicted RUL: <50, 50-100, >=100
MONDRIAN_MIN_ENGINES = 10          # smaller groups fall back to the pooled conformal threshold
N_BOOT = 2000
FAMILY_ALPHA = 0.05                # Bonferroni-corrected within each hypothesis
H2_TOLERANCE = 0.03
H3_MARGIN = 0.10

COLUMNS = (["unit", "cycle", "op1", "op2", "op3"]
           + [f"s{i}" for i in range(1, 22)])
