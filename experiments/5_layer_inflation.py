"""Layer-inflation analysis on WorkspaceBench (post section: "Reading place").

Quantifies how much Oracle Lens's published any-of-11-layers scoring (L20..L60, step 4)
inflates scores relative to:
  - Oracle Lens's post-hoc best single layer per family
  - Oracle Lens's best single fixed layer across all families (L52)
  - Oracle Lens at L40 & L44 (bracketing NLA's single read layer, L42)
  - NLA at L42 (1 sample, 1 layer)

Reads judged WorkspaceBench results ({olens,nla}/<family>/results.json) or prints the
summary table directly from the bundled results/layer_inflation.json.

Example:
    python experiments/5_layer_inflation.py --summary results/layer_inflation.json
    python experiments/5_layer_inflation.py --judged-dir /path/to/wsbench_repro/judged --out results/layer_inflation.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REGEX_FAMILIES = [
    "basic_readout_mt",
    "multihop_mt",
    "multilingual_mt",
    "multilingual_multihop",
    "multilingual_typo",
    "typo_mt",
]
LAYERS = [20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60]


def compute_from_judged(judged_dir: Path) -> dict:
    families = []
    for fam in REGEX_FAMILIES:
        o_rows = json.loads((judged_dir / "olens" / fam / "results.json").read_text())["rows"]
        n_rows = json.loads((judged_dir / "nla" / fam / "results.json").read_text())["rows"]
        assert len(o_rows) == len(n_rows), f"Item count mismatch in {fam}"
        n = len(o_rows)
        any11 = sum(1 for r in o_rows if r["pass"]) / n
        nla42 = sum(1 for r in n_rows if r["pass"]) / n
        by_layer = {str(L): round(sum(1 for r in o_rows if L in r["passing_layers"]) / n, 4) for L in LAYERS}
        best_l = max(LAYERS, key=lambda L: by_layer[str(L)])
        families.append({
            "family": fam,
            "n_items": n,
            "olens_any11": round(any11, 4),
            "olens_best1": by_layer[str(best_l)],
            "olens_best_layer": best_l,
            "olens_l40": by_layer["40"],
            "olens_l44": by_layer["44"],
            "olens_by_layer": by_layer,
            "nla_l42": round(nla42, 4),
        })
    return {"layers": LAYERS, "families": families}


def print_table(data: dict) -> None:
    rows = data["families"]
    print(f"{'family':22s} {'n':>4s} | {'any11':>6s} {'best1':>6s} {'(L)':>4s} | {'L40':>6s} {'L44':>6s} | {'NLA42':>6s}")
    print("-" * 74)
    for r in rows:
        print(
            f"{r['family']:22s} {r['n_items']:4d} | "
            f"{r['olens_any11']:6.3f} {r['olens_best1']:6.3f} L{r['olens_best_layer']:<3d} | "
            f"{r['olens_l40']:6.3f} {r['olens_l44']:6.3f} | {r['nla_l42']:6.3f}"
        )
    print("-" * 74)
    avg = lambda key: sum(r[key] for r in rows) / len(rows)
    any11, best1, l40, l44, nla = avg("olens_any11"), avg("olens_best1"), avg("olens_l40"), avg("olens_l44"), avg("nla_l42")
    print(f"{'MACRO AVG':22s} {sum(r['n_items'] for r in rows):4d} | {any11:6.3f} {best1:6.3f} {'-':>4s} | {l40:6.3f} {l44:6.3f} | {nla:6.3f}")
    best_fixed_l = max(data["layers"], key=lambda L: sum(r["olens_by_layer"][str(L)] for r in rows) / len(rows))
    best_fixed = sum(r["olens_by_layer"][str(best_fixed_l)] for r in rows) / len(rows)
    print(f"\nBest single fixed layer across all 6 families: L{best_fixed_l} ({best_fixed:.3f})")
    print(f"Published gap (any-of-11 vs NLA L42): {any11:.3f} vs {nla:.3f} ({any11 - nla:+.3f})")
    print(f"Inflation over best single layer/fam: {any11 - best1:+.3f}")
    print(f"Matched-depth gap (avg L40/L44 vs NLA L42): {0.5 * (l40 + l44):.3f} vs {nla:.3f} ({0.5 * (l40 + l44) - nla:+.3f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--judged-dir", default=None, help="Directory with olens/<fam>/results.json and nla/<fam>/results.json")
    ap.add_argument("--summary", default="results/layer_inflation.json", help="Precomputed summary JSON (used if --judged-dir unset)")
    ap.add_argument("--out", default=None, help="Optional output JSON path when reading from --judged-dir")
    args = ap.parse_args()

    if args.judged_dir:
        data = compute_from_judged(Path(args.judged_dir))
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(data, indent=2) + "\n")
    else:
        data = json.loads(Path(args.summary).read_text())

    print_table(data)


if __name__ == "__main__":
    main()
