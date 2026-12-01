#!/usr/bin/env python
"""Dead / underused atom fraction for a trained checkpoint. An atom is:

  dead (top-k) : never appears in the hard top-k active set with a positive
                 value over the whole split (the operational definition -- a
                 dead atom never contributes to any reconstruction);
  dead (ReLU)  : post-ReLU pre-top-k activation is exactly zero on every
                 sample (a stricter encoder-level definition).

Also reports the per-atom top-k firing-frequency quantiles, so "underused"
can be judged at any threshold without rerunning.

Example:
    python scripts/dead_atoms.py --ckpt runs/haarsae_reverse_final/last.pt \
        --activations-dir data/imagenet_vit_s
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from haarsae.data import ActivationStore, load_split
from haarsae.sae import TopKSAE
from haarsae.utils import load_checkpoint, get_device


@torch.no_grad()
def dead_atom_stats(model: TopKSAE, store: ActivationStore, *, device, batch_size: int) -> dict:
    n_leaf = model.W_dec.shape[1]
    fire_topk = torch.zeros(n_leaf, dtype=torch.long, device=device)
    fire_relu = torch.zeros(n_leaf, dtype=torch.long, device=device)
    n = 0
    for batch in store.iter_batches(batch_size, shuffle=False, device=device):
        out = model(batch)
        fire_topk += (out.latents > 0).sum(dim=0)   # in top-k AND positive
        fire_relu += (out.act > 0).sum(dim=0)       # pre-top-k ReLU fires
        n += batch.shape[0]
    assert int(fire_topk.sum()) <= n * model.k, "top-k count exceeds sample budget"

    freq = (fire_topk.float() / n).cpu()
    qs = [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]
    return {
        "n_samples": n,
        "n_leaf": int(n_leaf),
        "k": int(model.k),
        "dead_topk": int((fire_topk == 0).sum()),
        "dead_topk_frac": float((fire_topk == 0).float().mean()),
        "dead_relu": int((fire_relu == 0).sum()),
        "dead_relu_frac": float((fire_relu == 0).float().mean()),
        "topk_freq_quantiles": {str(q): float(torch.quantile(freq, q)) for q in qs},
        "mean_active_per_sample": float(fire_topk.sum() / n),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--activations-dir", required=True)
    p.add_argument("--split", default="val", choices=["val", "train"])
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--out", default=None, help="output dir (default: alongside ckpt)")
    args = p.parse_args()

    device = get_device(args.device)
    ckpt = load_checkpoint(args.ckpt)
    model = TopKSAE.from_checkpoint(ckpt, device)
    cfg = ckpt["config"]
    scale = ckpt.get("norm_scale", 1.0)

    acts, labels = load_split(args.activations_dir, args.split)
    store = ActivationStore(acts, labels, scale=scale if cfg["data"]["normalize_norm"] else None)

    stats = dead_atom_stats(model, store, device=device, batch_size=args.batch_size)
    report = {"ckpt": args.ckpt, "epoch": ckpt.get("epoch"), "split": args.split, **stats}

    out_dir = Path(args.out) if args.out else Path(args.ckpt).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"dead_atoms_{args.split}.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[dead-atoms] split={args.split} n={stats['n_samples']}  "
          f"dead(top-k) {stats['dead_topk']}/{stats['n_leaf']} "
          f"({stats['dead_topk_frac']:.4f})  "
          f"dead(ReLU) {stats['dead_relu']}/{stats['n_leaf']} "
          f"({stats['dead_relu_frac']:.4f})")
    print(f"[dead-atoms] wrote {out_path}")


if __name__ == "__main__":
    main()
