#!/usr/bin/env python
"""Aggregate the §4.3 CLIP-semantic lift across seeds, per level s.

Reads ``eval.json`` from several run directories (each produced by
``scripts/evaluate.py``) and reports, for every level s (height above the leaf),
the mean +/- 95% CI of the sibling-vs-random lift over seeds -- for both the
mean-centered and the raw variant, ReLU and signed centroids.

Use it to obtain the s=4 point (and re-confirm s=0..3) for the paper's
sibling-structure figure with a proper multi-seed error estimate.

Usage:
    python scripts/aggregate_clip_levels.py \
        --runs runs/haarsae_reverse_s1,runs/haarsae_reverse_s2,runs/haarsae_reverse_s3 \
        --out runs/clip_levels_aggregate

Writes ``<out>.csv`` and ``<out>.md`` and prints the centered ReLU table.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

# two-sided 95% t critical values by degrees of freedom (n-1); fallback 1.96.
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def _mean_ci(xs: list[float]) -> tuple[float, float, int]:
    """Return (mean, 95%-CI-half-width, n) for a list of floats (NaNs dropped)."""
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan"), 0
    m = sum(xs) / n
    if n == 1:
        return m, float("nan"), 1
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    sd = math.sqrt(var)
    t = _T95.get(n - 1, 1.96)
    return m, t * sd / math.sqrt(n), n


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True,
                   help="comma-separated run dirs, each containing eval.json")
    p.add_argument("--out", default="clip_levels_aggregate",
                   help="output path prefix (writes .csv and .md)")
    args = p.parse_args()

    run_dirs = [Path(r) for r in args.runs.split(",") if r.strip()]
    reports = []
    for rd in run_dirs:
        fp = rd / "eval.json"
        if not fp.exists():
            raise SystemExit(f"missing {fp} -- run scripts/evaluate.py on {rd} first")
        reports.append((rd.name, json.loads(fp.read_text())))
    print(f"[agg] {len(reports)} runs: {', '.join(n for n, _ in reports)}")

    # union of levels present across runs (keys are strings in the JSON)
    levels: set[int] = set()
    for _, rep in reports:
        for key in ("clip_lift_centered", "clip_lift"):
            levels.update(int(k) for k in rep.get(key, {}))
    levels = sorted(levels)

    variants = [("clip_lift_centered", "relu_lift", "centered ReLU"),
                ("clip_lift_centered", "signed_lift", "centered signed"),
                ("clip_lift", "relu_lift", "raw ReLU"),
                ("clip_lift", "signed_lift", "raw signed")]

    rows = []  # (level, label, mean, ci, n)
    for s in levels:
        for key, field, label in variants:
            vals = [rep.get(key, {}).get(str(s), {}).get(field) for _, rep in reports]
            m, ci, n = _mean_ci(vals)
            rows.append((s, label, m, ci, n))

    # CSV
    out = Path(args.out)
    csv_lines = ["level_s,variant,mean,ci95_halfwidth,n_seeds"]
    csv_lines += [f"{s},{lab},{m:.6f},{ci:.6f},{n}" for s, lab, m, ci, n in rows]
    out.with_suffix(".csv").write_text("\n".join(csv_lines) + "\n")

    # Markdown (centered ReLU + signed, the figure's variant)
    md = ["# CLIP-semantic lift by level, aggregated over seeds\n",
          f"runs: {', '.join(n for n, _ in reports)}\n",
          "| s | centered ReLU (mean +/- 95% CI) | centered signed | n |",
          "|---|---|---|---|"]
    by = {(s, lab): (m, ci, n) for s, lab, m, ci, n in rows}
    for s in levels:
        mr, cr, nr = by[(s, "centered ReLU")]
        ms, cs, _ = by[(s, "centered signed")]
        cr_s = "n/a" if math.isnan(cr) else f"{cr:.3f}"
        cs_s = "n/a" if math.isnan(cs) else f"{cs:.3f}"
        md.append(f"| {s} | {mr:+.3f} +/- {cr_s} | {ms:+.3f} +/- {cs_s} | {nr} |")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")

    print("\n".join(md))
    print(f"\n[agg] wrote {out.with_suffix('.csv')} and {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
