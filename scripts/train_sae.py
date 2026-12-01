#!/usr/bin/env python
"""Train a (Haar)SAE from a YAML config, with a few ergonomic CLI overrides.

Examples:
    python scripts/train_sae.py --config configs/smoke.yaml --activations-dir data/synth
    python scripts/train_sae.py --config configs/default.yaml --device cuda --seed 1
    python scripts/train_sae.py --config configs/default.yaml --lambda-mode fixed --lambda0 3
"""

from __future__ import annotations

import argparse

from haarsae.config import load_config
from haarsae.train import train


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--device", default=None)
    # common nested overrides
    p.add_argument("--out-dir", default=None)
    p.add_argument("--activations-dir", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lambda-mode", default=None, choices=["reverse", "forward", "fixed"])
    p.add_argument("--lambda0", type=float, default=None)
    p.add_argument("--lambdaT", type=float, default=None)
    p.add_argument("--auxk", action="store_true", help="enable AuxK dead-latent loss")
    p.add_argument("--init-ckpt", default=None,
                   help="start from this checkpoint's weights (fresh optimizer)")
    p.add_argument("--checkpoint-every", type=int, default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.out_dir is not None:
        cfg.out_dir = args.out_dir
    if args.activations_dir is not None:
        cfg.data.activations_dir = args.activations_dir
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.seed is not None:
        cfg.train.seed = args.seed
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.lambda_mode is not None:
        cfg.lam.mode = args.lambda_mode
    if args.lambda0 is not None:
        cfg.lam.lambda_0 = args.lambda0
    if args.lambdaT is not None:
        cfg.lam.lambda_T = args.lambdaT
    if args.auxk:
        cfg.train.auxk_enabled = True
    if args.init_ckpt is not None:
        cfg.train.init_ckpt = args.init_ckpt
    if args.checkpoint_every is not None:
        cfg.train.checkpoint_every = args.checkpoint_every

    train(cfg, device=args.device)


if __name__ == "__main__":
    main()
