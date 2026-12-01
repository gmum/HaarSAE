#!/usr/bin/env python
"""Aggregate decisive-control results across seeds into mean +/- 95% CI.

Run the decisive control for several seeds and combine the results here:

  * every scalar metric in every arm -> mean and 95% CI (t-distribution, small n);
  * for the discriminating tests (sibling correlation, CLIP lift, stability
    Jaccard-lift, causal ablation ratio) a PAIRED delta `haar_fixed -
    flat_clustered` per seed, reported as mean +/- 95% CI. A CI that excludes 0 is
    the significance statement: HaarSAE's training adds structure beyond what
    post-hoc clustering of a flat SAE recovers, robustly across seeds.

Input: one `decisive_control.json` per seed (as written by
`scripts/decisive_control.py`). Output: `decisive_control_multiseed.{json,md}`.

Example:
    python scripts/aggregate_seeds.py \
        runs/haarsae_reverse_s*/decisive_control.json \
        --out runs/multiseed
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

# Two-sided 95% Student-t critical values by degrees of freedom (n-1).
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160,
        14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
        20: 2.086}


def _t95(df: int) -> float:
    if df <= 0:
        return float("nan")
    if df in _T95:
        return _T95[df]
    return 1.96  # large-sample normal approximation


def mean_ci(values: list[float]) -> dict:
    """Mean and half-width of the 95% CI (t-based) for a list of samples."""
    vals = [v for v in values if v is not None and not math.isnan(v)]
    n = len(vals)
    if n == 0:
        return {"mean": float("nan"), "ci": float("nan"), "n": 0, "std": float("nan")}
    mean = sum(vals) / n
    if n == 1:
        return {"mean": mean, "ci": float("nan"), "n": 1, "std": 0.0}
    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
    std = math.sqrt(var)
    ci = _t95(n - 1) * std / math.sqrt(n)
    return {"mean": mean, "ci": ci, "n": n, "std": std}


def flatten(d: dict, prefix: str = "") -> dict[str, float]:
    """Flatten a nested dict to dotted paths -> numeric leaves only."""
    out: dict[str, float] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten(v, key))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key] = float(v)
    return out


def get_path(arm: dict, path: str):
    cur = arm
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur if isinstance(cur, (int, float)) and not isinstance(cur, bool) else None


def fmt(stat: dict, sign: bool = False, prec: int = 3) -> str:
    if stat is None or stat.get("n", 0) == 0:
        return "-"
    m = stat["mean"]
    ms = f"{m:+.{prec}f}" if sign else f"{m:.{prec}f}"
    if stat["n"] == 1 or math.isnan(stat.get("ci", float("nan"))):
        return f"{ms} (n={stat['n']})"
    return f"{ms} +/-{stat['ci']:.{prec}f}"


ARM_ORDER = ["haar_fixed", "flat_clustered", "flat_identity", "haar_random", "haar_clustered",
             "matr_identity", "matr_clustered", "flat_clustered_target",
             "flat_clustered_decoder"]

# Paired deltas reported by default (minuend:subtrahend). The second isolates the
# training: both arms get the identical post-hoc clustering.
DEFAULT_PAIRS = ["haar_fixed:flat_clustered", "haar_clustered:flat_clustered"]

# Metric families written by scripts/paired_eval.py, added to the headline
# table whenever present.
_EXTRA = re.compile(r"^((downstream|erasure|cub|merge|prop|absorb|meta)\.[a-z0-9_]+\.\d+|clip\.[a-z_]+\.[0-3]|clip\.\w+_zero_atoms|probe\.(dense|sparse)\.\d+|"
                    r"ablation\.levels\.\d+\.(ratio\w*|drop_\w+|capped_frac_\w+))$")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("jsons", nargs="+", help="decisive_control.json files (one per seed)")
    p.add_argument("--out", default=None, help="output dir (default: cwd)")
    p.add_argument("--pairs", nargs="+", default=DEFAULT_PAIRS,
                   help="paired deltas as minuend:subtrahend arm names")
    args = p.parse_args()

    runs = []
    for path in args.jsons:
        with open(path) as fh:
            runs.append(json.load(fh))
    n_seeds = len(runs)
    if n_seeds < 2:
        print(f"[aggregate] WARNING: only {n_seeds} seed(s); CIs need >=2.")

    # Union over runs: optional arms (Matryoshka) may exist in one run only.
    arms_present = [a for a in ARM_ORDER if any(a in r.get("arms", {}) for r in runs)]

    # ---- aggregate every scalar leaf, per arm ------------------------------
    agg: dict[str, dict[str, dict]] = {}  # arm -> path -> {mean,ci,n,std}
    for arm in arms_present:
        # union of all metric paths seen across seeds
        paths: set[str] = set()
        for r in runs:
            paths |= set(flatten(r["arms"].get(arm, {})).keys())
        agg[arm] = {}
        for path in sorted(paths):
            vals = [get_path(r["arms"].get(arm), path) for r in runs]
            agg[arm][path] = mean_ci(vals)

    # ---- discover available levels for stability / ablation ----------------
    hf = runs[0]["arms"].get("haar_fixed", runs[0]["arms"][arms_present[0]])
    stab_levels = sorted((int(h) for h in hf.get("stability", {})), reverse=True)
    abl_levels = sorted(int(h) for h in hf.get("ablation", {}).get("levels", {}))

    # ---- headline metric paths --------------------------------------------
    headline = [("FVU (lower=better)", "fvu", False)]
    if "sibling_relu_top" in agg[arms_present[0]]:
        headline.append(("sibling ReLU corr @ siblings", "sibling_relu_top", True))
    if "clip_relu_lift_leaf" in agg[arms_present[0]]:
        headline.append(("CLIP ReLU lift @ leaf (centered)", "clip_relu_lift_leaf", True))
    if "clip_relu_lift_leaf_raw" in agg[arms_present[0]]:
        headline.append(("CLIP ReLU lift @ leaf (RAW/uncentered)", "clip_relu_lift_leaf_raw", True))
    for h in stab_levels:
        headline.append((f"stability Jaccard-lift @ h={h}",
                         f"stability.{h}.jaccard_lift", True))
    for h in abl_levels:
        headline.append((f"causal ablation ratio @ h={h}",
                         f"ablation.levels.{h}.ratio", False))

    known = {pth for (_, pth, _) in headline}
    headline += [(k, k, k.startswith("clip.")) for k in sorted(flatten(hf))
                 if _EXTRA.match(k) and k not in known]

    # ---- paired deltas, one block per minuend:subtrahend pair --------------
    deltas: dict[str, dict[str, dict]] = {}
    for pair in args.pairs:
        a_arm, b_arm = pair.split(":")
        if a_arm not in arms_present or b_arm not in arms_present:
            continue
        block = {}
        for _, pth, _ in headline:
            if pth == "fvu":
                continue
            per_seed = []
            for r in runs:
                a = get_path(r["arms"].get(a_arm), pth)
                b = get_path(r["arms"].get(b_arm), pth)
                if a is not None and b is not None and math.isfinite(a - b):
                    per_seed.append(a - b)
            block[pth] = mean_ci(per_seed)
        deltas[f"{a_arm}-{b_arm}"] = block

    # ---- render markdown ---------------------------------------------------
    head = "| metric | " + " | ".join(f"`{a}`" for a in arms_present) + " |"
    sep = "| --- " * (len(arms_present) + 1) + "|"
    L = [f"# Decisive control across {n_seeds} seeds (mean +/- 95% CI)\n",
         f"Seeds aggregated: {n_seeds}. Inputs: " +
         ", ".join(f"`{Path(j).parent.name}`" for j in args.jsons) + "\n",
         "## Headline cells (per arm)\n", head, sep]
    for label, pth, sign in headline:
        cells = [fmt(agg[a].get(pth), sign=sign) for a in arms_present]
        L.append("| " + label + " | " + " | ".join(cells) + " |")

    label_by_path = {pth: lab for (lab, pth, _) in headline}
    for key, block in deltas.items():
        a_arm, b_arm = key.split("-")
        L += [f"\n## Paired advantage: `{a_arm}` minus `{b_arm}` "
              "(per seed; CI excluding 0 = significant)\n",
              "| metric | delta (mean +/- 95% CI) | significant |",
              "| --- | --- | --- |"]
        for pth, st in block.items():
            sig = "-"
            if st["n"] >= 2 and not math.isnan(st.get("ci", float("nan"))):
                lo, hi = st["mean"] - st["ci"], st["mean"] + st["ci"]
                sig = "yes" if (lo > 0 or hi < 0) else "no"
            L.append(f"| {label_by_path.get(pth, pth)} | "
                     f"{fmt(st, sign=True)} | {sig} |")

    L += ["\n## How to read it\n",
          "- The paired-advantage table is the strengthened claim: where the delta "
          "CI excludes 0, HaarSAE beats the best post-hoc-clustered flat SAE "
          "robustly across seeds (training adds structure clustering cannot "
          "recover). Where it does not, the gap is within "
          "noise.\n",
          "- Stability is reported as Jaccard-LIFT (same-class minus cross-class) "
          "to remove the coarsening artifact; raw Jaccard is in the per-seed "
          "`decisive_control.md` files.\n"]

    out_dir = Path(args.out) if args.out else Path(".")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "decisive_control_multiseed.json").write_text(json.dumps(
        {"n_seeds": n_seeds, "inputs": args.jsons, "arms": agg, "paired_delta": deltas},
        indent=2))
    md = "\n".join(L) + "\n"
    (out_dir / "decisive_control_multiseed.md").write_text(md)
    print(md)
    print(f"[aggregate] wrote {out_dir/'decisive_control_multiseed.json'} and .md")


if __name__ == "__main__":
    main()
