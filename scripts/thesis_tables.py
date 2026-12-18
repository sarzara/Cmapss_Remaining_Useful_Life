"""Tables 5.4 and 5.5 of the thesis, built from the saved JSON results (no hand-typed numbers):
Table 5.4 (hypothesis verdicts with intervals) and Table 5.5 (additional pairwise differences)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / "results" / "final"
NAMES = {"ridge": "Ridge", "gb": "GB", "dcnn": "DCNN"}
h = json.loads((F / "tables" / "hypothesis_details.json").read_text())
a = json.loads((F / "additional_analyses.json").read_text())
pair = lambda p: " − ".join(NAMES[x] for x in p.split("-"))
iv = lambda c, d=3: f"[{c[0]:.{d}f}, {c[1]:.{d}f}]"

rows = ["| Hypothesis | Comparison | Estimate and interval | Outcome |", "|---|---|---|---|"]
for r in h["H1"]:
    rows.append(f"| H1 | {pair(r['pair'])} | ΔMAE {iv(r['dMAE_ci'], 2)}; ΔCE {iv(r['dCE_ci'])} | {r['status']} |")
for r in h["H2"]:
    rows.append(f"| H2 | {NAMES[r['model']]} | {r['coverage']:.3f}; 90% CI {iv(r['ci90'])}; 95% CI {iv(r['ci95'])} | {r['verdict']} |")
eq = sum(r["status"] == "equivalent" for r in h["H3"])
widest = max(h["H3"], key=lambda r: r["ci_diff"][1] - r["ci_diff"][0])
rows.append(f"| H3 | 12 band × pair comparisons | {eq} of 12 equivalent; widest Bonferroni interval {iv(widest['ci_diff'])} | not supported |")
(F / "tables" / "table_5_4_verdict_details.md").write_text("\n".join(rows) + "\n")

rows = ["| Pair | Δ native coverage at 90% | Δ split conformal width (cycles) |", "|---|---|---|"]
for p, r in a["2_pairs"].items():
    d, w = r["d_native_cov90"], r["d_split_width"]
    rows.append(f"| {pair(p)} | {d[0]:+.3f} {iv(d[1])} | {w[0]:+.2f} {iv(w[1], 2)} |")
(F / "tables" / "table_5_5_pairs.md").write_text("\n".join(rows) + "\n")
print((F / "tables" / "table_5_4_verdict_details.md").read_text()); print((F / "tables" / "table_5_5_pairs.md").read_text())
