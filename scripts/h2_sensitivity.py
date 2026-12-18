"""Table A5: sensitivity of the H2 verdict to the tolerance (not pre-specified).

Uses the saved H2 intervals of the final run; nothing is retrained.
Run: python -m scripts.h2_sensitivity
"""
import json
from pathlib import Path

DETAILS = Path("results/final/tables/hypothesis_details.json")
OUT = Path("results/final/tables/table_A5_h2_sensitivity.md")
NOMINAL = 0.90


def verdict(ci90, ci95, low, high):
    """Same rule as H2: supported if the 90% CI lies inside [low, high],
    not supported if the 95% CI lies entirely outside, otherwise inconclusive."""
    if low <= ci90[0] and ci90[1] <= high:
        return "supported"
    if ci95[1] < low or ci95[0] > high:
        return "not supported"
    return "inconclusive"


def main():
    h2 = json.loads(DETAILS.read_text())["H2"]
    rows = [("±2 points", 0.02), ("±3 points (pre-specified)", 0.03), ("±3.5 points", 0.035),
            ("±4 points", 0.04), ("±5 points", 0.05)]
    lines = ["| Tolerance | " + " | ".join(d["model"].upper() if d["model"] != "ridge" else "Ridge" for d in h2) + " |",
             "|---|" + "---|" * len(h2)]
    for name, tol in rows:
        cells = [verdict(d["ci90"], d["ci95"], NOMINAL - tol, NOMINAL + tol) for d in h2]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    # lower bound only: no upper limit
    cells = [verdict(d["ci90"], d["ci95"], NOMINAL - 0.03, 1.0) for d in h2]
    lines.append("| Lower bound only (≥ 0.87) | " + " | ".join(cells) + " |")
    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
