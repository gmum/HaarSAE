#!/usr/bin/env python
"""Reverse-anneal trajectory (§4.4).

Because the reverse-anneal run visits every value of lambda between 4 and 0, its
periodic checkpoints expose the reconstruction/structure trade-off in a single
run. This script evaluates every ``epoch*.pt`` checkpoint in a run directory and
records (lambda_at_checkpoint, FVU, sibling post-ReLU Pearson, CLIP lift h=0),
writing a CSV and -- if matplotlib is available -- a plot.

Example:
    python scripts/lambda_sweep.py --run runs/haarsae_reverse \
        --activations-dir data/imagenet_vit_s
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from haarsae.data import ActivationStore, load_split
from haarsae.sae import TopKSAE
from haarsae.schedule import LambdaSchedule
from haarsae.utils import load_checkpoint, get_device
from haarsae.metrics import (
    compute_fvu,
    sibling_correlation_by_lca,
    compute_class_means,
    clip_semantic_lift,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, help="run dir containing epoch*.pt")
    p.add_argument("--activations-dir", required=True)
    p.add_argument("--clip", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--skip-clip", action="store_true")
    args = p.parse_args()

    device = get_device(args.device)
    run = Path(args.run)
    ckpts = sorted(run.glob("epoch*.pt"))
    if not ckpts:
        raise SystemExit(f"no epoch*.pt checkpoints in {run}")

    acts, labels = load_split(args.activations_dir, "val")
    clip_emb = None
    if not args.skip_clip and labels is not None:
        clip_path = args.clip or str(Path(args.activations_dir) / "clip_text.pt")
        if Path(clip_path).exists():
            clip_emb = torch.load(clip_path, map_location="cpu", weights_only=False)["emb"]

    rows = []
    for cp in ckpts:
        ckpt = load_checkpoint(cp)
        model = TopKSAE.from_checkpoint(ckpt, device)
        cfg = ckpt["config"]
        scale = ckpt.get("norm_scale", 1.0)
        depth = cfg["model"]["d"]
        store = ActivationStore(acts, labels, scale=scale if cfg["data"]["normalize_norm"] else None)

        sched = LambdaSchedule(
            mode=cfg["lam"]["mode"], lambda_0=cfg["lam"]["lambda_0"],
            lambda_T=cfg["lam"]["lambda_T"], total_steps=ckpt.get("total_steps", 1),
        )
        lam = sched.value(ckpt.get("step", 1) - 1)

        fvu = compute_fvu(model, store, device=device, batch_size=args.batch_size)["fvu"]
        sib = sibling_correlation_by_lca(
            model, store, device=device, batch_size=args.batch_size, depths=[depth - 1]
        )[depth - 1]
        clip_h0 = float("nan")
        if clip_emb is not None:
            M_relu, M_signed = compute_class_means(
                model, store, clip_emb.shape[0], device=device, batch_size=args.batch_size
            )
            clip_h0 = clip_semantic_lift(M_relu, M_signed, clip_emb, depth, levels_from_leaf=[0])[0]["relu_lift"]

        row = {"epoch": ckpt.get("epoch"), "lambda": lam, "fvu": fvu,
               "sib_relu": sib["relu"], "sib_signed": sib["signed"], "clip_lift_h0": clip_h0}
        rows.append(row)
        print(f"[sweep] ep {row['epoch']:>4}  lambda {lam:5.2f}  FVU {fvu:.4f}  "
              f"sibReLU {sib['relu']:+.3f}  CLIP h0 {clip_h0:+.3f}")

    csv_path = run / "lambda_sweep.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[sweep] wrote {csv_path}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[sweep] matplotlib not installed; skipping figure")
        return

    rows_sorted = sorted(rows, key=lambda r: r["lambda"], reverse=True)  # right-to-left in lambda
    lam = [r["lambda"] for r in rows_sorted]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(lam, [r["fvu"] for r in rows_sorted], "-o", label="FVU (lower better)", color="red")
    ax.plot(lam, [r["sib_relu"] for r in rows_sorted], "-s", label="sib Pearson (ReLU)")
    ax.plot(lam, [r["sib_signed"] for r in rows_sorted], "-^", label="sib Pearson (signed)")
    if clip_emb is not None:
        ax.plot(lam, [r["clip_lift_h0"] for r in rows_sorted], "-d", label="CLIP lift h=0")
    ax.invert_xaxis()  # right-to-left in epoch order
    ax.set_xlabel(r"$\lambda_t$ (reverse-anneal value at checkpoint)")
    ax.set_ylabel("metric value")
    ax.set_title("Reverse-anneal trajectory")
    ax.legend()
    fig.tight_layout()
    fig.savefig(run / "lambda_sweep.png", dpi=150)
    print(f"[sweep] wrote {run/'lambda_sweep.png'}")


if __name__ == "__main__":
    main()
