#!/usr/bin/env python
"""Compare HaarSAE vs a Matryoshka SAE (and flat-clustered).

Common ground (the §4.2/§4.3 binary-tree metrics do not apply to Matryoshka,
whose hierarchy is prefix-nesting):
  * full-dictionary FVU (matched size);
  * multi-scale classification accuracy by granularity (§4.5 compressibility),
    at MATCHED feature count 2**h: HaarSAE/flat-clustered use level-h subtree-sum
    features; Matryoshka uses its first 2**h atoms (prefix) features.

Example:
    python scripts/compare_matryoshka.py \
        --haar runs/haarsae_reverse_final/last.pt \
        --matryoshka runs/matryoshka/last.pt \
        --flat runs/flat_baseline/last.pt \
        --activations-dir $ACT_DIR --device cuda
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from haarsae.cluster import cluster_flat_sae
from haarsae.data import ActivationStore, load_split
from haarsae.sae import TopKSAE
from haarsae.utils import load_checkpoint, get_device
from haarsae.metrics import compute_fvu
from haarsae.metrics.level_probe import (
    fit_and_eval_probe, raw_feature_fn, sae_level_feature_fn,
    matryoshka_prefix_feature_fn,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--haar", required=True)
    p.add_argument("--matryoshka", required=True)
    p.add_argument("--flat", default=None, help="flat lambda=0 ckpt (adds flat-clustered arm)")
    p.add_argument("--activations-dir", required=True)
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--probe-epochs", type=int, default=12)
    p.add_argument("--levels", default=None,
                   help="comma-separated h levels (default a spread up to d)")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    device = get_device(args.device)
    haar_ckpt = load_checkpoint(args.haar)
    haar = TopKSAE.from_checkpoint(haar_ckpt, device)
    matr = TopKSAE.from_checkpoint(load_checkpoint(args.matryoshka), device)
    d = haar.d
    scale = haar_ckpt.get("norm_scale", 1.0)
    normalize = haar_ckpt["config"]["data"]["normalize_norm"]

    tr_acts, tr_labels = load_split(args.activations_dir, "train")
    va_acts, va_labels = load_split(args.activations_dir, "val")
    tr = ActivationStore(tr_acts, tr_labels, scale=scale if normalize else None)
    va = ActivationStore(va_acts, va_labels, scale=scale if normalize else None)
    num_classes = int(torch.cat([tr_labels, va_labels]).max().item()) + 1

    flat_clustered = None
    if args.flat:
        flat = TopKSAE.from_checkpoint(load_checkpoint(args.flat), device)
        flat_clustered, _ = cluster_flat_sae(flat, va, device=device, batch_size=args.batch_size)

    if args.levels:
        levels = [int(x) for x in args.levels.split(",")]
    else:
        levels = sorted({h for h in (4, 6, 8, 10, 12, d) if 1 <= h <= d})

    report: dict = {"d": d, "levels": levels, "fvu": {}, "probe": {}}

    # ---- full-size FVU -----------------------------------------------------
    report["fvu"]["haar"] = compute_fvu(haar, va, device=device, batch_size=args.batch_size)["fvu"]
    report["fvu"]["matryoshka"] = compute_fvu(matr, va, device=device, batch_size=args.batch_size)["fvu"]
    if flat_clustered is not None:
        report["fvu"]["flat_clustered"] = compute_fvu(
            flat_clustered, va, device=device, batch_size=args.batch_size)["fvu"]

    # ---- raw [CLS] probe (reference) --------------------------------------
    raw = fit_and_eval_probe(tr, va, num_classes, raw_feature_fn(),
                             device=device, epochs=args.probe_epochs, batch_size=args.batch_size)
    report["probe"]["raw_cls"] = raw

    # ---- multi-scale probe by granularity (matched feature count 2**h) -----
    def run(name, feat_builder):
        report["probe"].setdefault(name, {})
        for h in levels:
            res = fit_and_eval_probe(tr, va, num_classes, feat_builder(h),
                                     device=device, epochs=args.probe_epochs,
                                     batch_size=args.batch_size)
            report["probe"][name][str(h)] = res
            print(f"  {name} h={h}: {res['n_features']} feats -> acc {res['val_acc']:.3f}")

    print("[compare] HaarSAE level features")
    run("haar", lambda h: sae_level_feature_fn(haar, h))
    print("[compare] Matryoshka prefix features (m = 2**h)")
    run("matryoshka", lambda h: matryoshka_prefix_feature_fn(matr, 1 << h))
    if flat_clustered is not None:
        print("[compare] flat-clustered level features")
        run("flat_clustered", lambda h: sae_level_feature_fn(flat_clustered, h))

    # ---- markdown ----------------------------------------------------------
    arms = [a for a in ("haar", "matryoshka", "flat_clustered") if a in report["probe"]]
    L = ["# HaarSAE vs Matryoshka SAE\n",
         "## Full-dictionary FVU (matched size, lower=better)\n",
         "| model | FVU |", "| --- | --- |"]
    for k, v in report["fvu"].items():
        L.append(f"| {k} | {v:.4f} |")
    L += [f"\n## Multi-scale classification accuracy by granularity "
          f"(raw [CLS] = {raw['val_acc']:.3f}, {raw['n_features']} feats)\n",
          "Matched feature count 2**h per row (HaarSAE/flat = level-h subtree sums; "
          "Matryoshka = first 2**h atoms).\n",
          "| h | feats | " + " | ".join(f"`{a}` acc" for a in arms) + " |",
          "| --- | --- | " + " | ".join("---" for _ in arms) + " |"]
    for h in levels:
        feats = 1 << h
        cells = [f"{report['probe'][a][str(h)]['val_acc']:.3f}" for a in arms]
        L.append(f"| {h} | {feats} | " + " | ".join(cells) + " |")
    L += ["\n## How to read it\n",
          "- FVU at full size: does Matryoshka reconstruct as well as HaarSAE at "
          "matched dictionary size?\n",
          "- The granularity curve is the multi-scale comparison: at each matched "
          "feature count, which representation classifies best? HaarSAE's tree "
          "levels vs Matryoshka's prefixes vs a flat SAE clustered into the same "
          "tree. The binary-tree metrics (§4.2/§4.3) are intentionally omitted "
          "(they do not apply to Matryoshka).\n"]

    out_dir = Path(args.out) if args.out else Path(args.haar).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "matryoshka_compare.json").write_text(json.dumps(report, indent=2))
    md = "\n".join(L) + "\n"
    (out_dir / "matryoshka_compare.md").write_text(md)
    print("\n" + md)
    print(f"[compare] wrote {out_dir/'matryoshka_compare.json'} and .md")


if __name__ == "__main__":
    main()
