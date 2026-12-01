#!/usr/bin/env python
"""Multi-scale (matched feature budget 2^h) linear-probe accuracy for an external
MSAE checkpoint -- the Matryoshka column of Table tab:matr-granularity, so that
table uses the same external MSAE as the FVU and CLIP-lift tables instead of the
native reimplementation.

Reuses the EXACT probe recipe of scripts/compare_matryoshka.py
(matryoshka_prefix_feature_fn + fit_and_eval_probe, 12 epochs, AdamW) so the
regenerated Matryoshka numbers stay comparable to the HaarSAE / flat-clustered
columns already in the table. The MSAE is wrapped in the same shim used by
score_msae_binary_tree.py (load already cosine-validated for ViT-S).

Example:
    python scripts/score_msae_granularity.py \
        --pth "$MSAE_DIR/8192_384_TopKReLU_32_RW_False_False_0.0_imagenet_ViT-S~16_train_image_1281167_384.pth" \
        --activations-dir "$DATA_ROOT/imagenet_vit_s" --k 32 --out "$RUNS_DIR/msae_ext_vits"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_msae_binary_tree import MSAEShim  # noqa: E402

from haarsae.data import ActivationStore, load_split
from haarsae.utils import get_device
from haarsae.metrics import fit_and_eval_probe, matryoshka_prefix_feature_fn


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pth", required=True)
    p.add_argument("--activations-dir", required=True)
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--levels", default=None, help="comma-separated h (default 4,6,8,10,12,d)")
    p.add_argument("--probe-epochs", type=int, default=12)
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    device = get_device(args.device)
    ckpt = torch.load(args.pth, map_location="cpu", weights_only=False)
    shim = MSAEShim(ckpt, device, args.k)
    if not shim.is_power_of_two:
        raise SystemExit(f"[abort] L={shim.n_leaf} not 2^d; prefix budgets 2^h undefined.")
    d = shim.d
    print(f"[msae-gran] {Path(args.pth).name}  L={shim.n_leaf} d={d}")

    tr_acts, tr_labels = load_split(args.activations_dir, "train")
    va_acts, va_labels = load_split(args.activations_dir, "val")
    # raw acts (scale=None): the shim applies MSAE's own normalization internally
    tr = ActivationStore(tr_acts, tr_labels, scale=None)
    va = ActivationStore(va_acts, va_labels, scale=None)
    num_classes = int(torch.cat([tr_labels, va_labels]).max().item()) + 1

    if args.levels:
        levels = [int(x) for x in args.levels.split(",")]
    else:
        levels = sorted({h for h in (4, 6, 8, 10, 12, d) if 1 <= h <= d})

    out = {"pth": args.pth, "d": d, "levels": levels, "probe_epochs": args.probe_epochs,
           "matryoshka": {}}
    for h in levels:
        res = fit_and_eval_probe(tr, va, num_classes,
                                 matryoshka_prefix_feature_fn(shim, 1 << h),
                                 device=device, epochs=args.probe_epochs,
                                 batch_size=args.batch_size)
        out["matryoshka"][str(h)] = res
        print(f"  matryoshka h={h}: {res['n_features']} feats -> acc {res['val_acc']:.3f}")

    out_dir = Path(args.out) if args.out else Path(args.pth).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "msae_granularity.json").write_text(json.dumps(out, indent=2))
    print(f"[msae-gran] wrote {out_dir / 'msae_granularity.json'}")


if __name__ == "__main__":
    main()
