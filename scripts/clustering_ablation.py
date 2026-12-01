#!/usr/bin/env python
"""Clustering-strength ablation.

The decisive control's pro-HaarSAE conclusion (HaarSAE beats the clustered flat
SAE on CLIP semantic lift) is only safe if it survives (a) the raw vs centered
CLIP normalization and (b) a *stronger* clustering than the default greedy one.
This script builds `flat_clustered` under several clustering configurations of
increasing strength and reports the discriminating metrics for each, with
`haar_fixed` as the fixed reference. If HaarSAE's CLIP advantage shrinks toward 0
as the clustering strengthens, the claim is fragile; if it holds, it is robust.

Configs swept (weak -> strong):
  * activation / greedy / 4k samples   (the original control)
  * activation / sorted / 8k samples   (stronger matching + better estimate)
  * decoder    / sorted                (different, geometric feature)

Both raw and mean-centered CLIP lift are reported for every arm.

Example:
    python scripts/clustering_ablation.py \
        --haar runs/haarsae_reverse_final/last.pt --flat runs/flat_baseline/last.pt \
        --activations-dir $ACT_DIR --clip $ACT_DIR/clip_text.pt --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from decisive_control import run_battery  # noqa: E402  (sibling script)

from haarsae.cluster import cluster_flat_sae
from haarsae.data import ActivationStore, load_split
from haarsae.sae import TopKSAE
from haarsae.utils import load_checkpoint, get_device
from haarsae.metrics import fit_linear_probe

CONFIGS = [
    {"label": "activation/greedy/4k", "features": "activation", "matching": "greedy", "n_samples": 4096},
    {"label": "activation/sorted/8k", "features": "activation", "matching": "sorted", "n_samples": 8192},
    {"label": "decoder/sorted", "features": "decoder", "matching": "sorted", "n_samples": 4096},
]


def cell(res: dict, path: str):
    cur = res
    for part in path.split("."):
        if not isinstance(cur, dict):
            return None
        if part in cur:                       # string key
            cur = cur[part]
        elif part.isdigit() and int(part) in cur:  # int key (e.g. ablation levels)
            cur = cur[int(part)]
        else:
            return None
    return cur


def fmt(x, sign=False, prec=3, suffix=""):
    if x is None:
        return "-"
    return (f"{x:+.{prec}f}" if sign else f"{x:.{prec}f}") + suffix


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--haar", required=True)
    p.add_argument("--flat", required=True)
    p.add_argument("--activations-dir", required=True)
    p.add_argument("--clip", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--probe-epochs", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    device = get_device(args.device)
    haar_ckpt = load_checkpoint(args.haar)
    haar = TopKSAE.from_checkpoint(haar_ckpt, device)
    flat = TopKSAE.from_checkpoint(load_checkpoint(args.flat), device)
    scale = haar_ckpt.get("norm_scale", 1.0)
    normalize = haar_ckpt["config"]["data"]["normalize_norm"]

    va_acts, va_labels = load_split(args.activations_dir, "val")
    val_store = ActivationStore(va_acts, va_labels, scale=scale if normalize else None)

    clip_emb = None
    clip_path = args.clip or str(Path(args.activations_dir) / "clip_text.pt")
    if Path(clip_path).exists():
        clip_emb = torch.load(clip_path, map_location="cpu", weights_only=False)["emb"]

    probe = None
    if va_labels is not None:
        tr_acts, tr_labels = load_split(args.activations_dir, "train")
        tr_store = ActivationStore(tr_acts, tr_labels, scale=scale if normalize else None)
        num_classes = int(torch.cat([tr_labels, va_labels]).max().item()) + 1
        print(f"[ablation] fitting probe ({num_classes} classes) ...")
        probe = fit_linear_probe(tr_store, num_classes, device=device,
                                 epochs=args.probe_epochs, batch_size=args.batch_size,
                                 seed=args.seed)

    def battery(model):
        return run_battery(model, val_store, clip_emb=clip_emb, probe=probe,
                           device=device, batch_size=args.batch_size)

    print("[ablation] haar_fixed reference ...")
    results = {"haar_fixed": battery(haar)}
    for cfg in CONFIGS:
        print(f"[ablation] flat_clustered [{cfg['label']}] ...")
        fc, _ = cluster_flat_sae(flat, val_store, features=cfg["features"],
                                 matching=cfg["matching"], n_samples=cfg["n_samples"],
                                 device=device, batch_size=args.batch_size, seed=args.seed)
        results[cfg["label"]] = battery(fc)

    # discriminating metrics
    metrics = [
        ("CLIP lift @ leaf (centered)", "clip_relu_lift_leaf", True, ""),
        ("CLIP lift @ leaf (RAW)", "clip_relu_lift_leaf_raw", True, ""),
        ("sibling ReLU corr", "sibling_relu_top", True, ""),
    ]
    # add causal ratio + stability lift at representative levels if present
    abl = results["haar_fixed"].get("ablation", {}).get("levels", {})
    for h in sorted(abl):
        metrics.append((f"causal ratio @ h={h}", f"ablation.levels.{h}.ratio", False, "x"))
    stab = results["haar_fixed"].get("stability", {})
    for h in sorted((int(x) for x in stab), reverse=True)[:3]:
        metrics.append((f"stability lift @ h={h}", f"stability.{h}.jaccard_lift", True, ""))

    arms = ["haar_fixed"] + [c["label"] for c in CONFIGS]
    head = "| metric | " + " | ".join(f"`{a}`" for a in arms) + " |"
    sep = "| --- " * (len(arms) + 1) + "|"
    L = ["# Clustering-strength ablation (CLIP advantage robustness)\n",
         "Does HaarSAE's advantage over the clustered flat SAE survive a stronger "
         "clustering and the raw (uncentered) CLIP lift? `haar_fixed` is fixed; the "
         "other columns are `flat_clustered` under increasingly strong clusterings.\n",
         head, sep]
    for label, path, sign, suf in metrics:
        cells = [fmt(cell(results[a], path), sign=sign, suffix=suf) for a in arms]
        L.append("| " + label + " | " + " | ".join(cells) + " |")
    L += ["\n## How to read it\n",
          "- For the CLIP rows: if the strongest `flat_clustered` column stays "
          "clearly below `haar_fixed`, HaarSAE's semantic advantage is robust to "
          "clustering strength and to the centering choice. If it closes the gap, "
          "the advantage was an artifact of a weak control.\n",
          "- For causal ratio / coarse stability: `flat_clustered` matching or "
          "exceeding `haar_fixed` (expected to strengthen with better clustering) "
          "confirms those claims are recoverable by clustering.\n"]

    out_dir = Path(args.out) if args.out else Path(args.haar).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "clustering_ablation.json").write_text(json.dumps(results, indent=2))
    md = "\n".join(L) + "\n"
    (out_dir / "clustering_ablation.md").write_text(md)
    print("\n" + md)
    print(f"[ablation] wrote {out_dir/'clustering_ablation.json'} and .md")


if __name__ == "__main__":
    main()
