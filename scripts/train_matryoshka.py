#!/usr/bin/env python
"""Train a Matryoshka SAE baseline (nested-prefix reconstruction).

Matched to the HaarSAE setup: same activation cache, d=13 (n_leaf=8192), k=32,
800 epochs, AdamW lr 1e-3, batch 4096, unit-norm decoder columns with
decoder-parallel-gradient removal -- only the loss differs (sum of per-prefix
reconstruction MSE instead of recon + lambda*Haar). The checkpoint uses the
standard schema so `evaluate.py` / `decisive_control.py` / `compare_matryoshka.py`
load it as a normal `TopKSAE`.

Example:
    python scripts/train_matryoshka.py --config configs/matryoshka.yaml \
        --activations-dir $ACT_DIR --out-dir runs/matryoshka --device cuda
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from haarsae.config import load_config
from haarsae.train import build_store
from haarsae.matryoshka import MatryoshkaSAE, default_prefixes
from haarsae.utils import set_seed, get_device, save_checkpoint


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/matryoshka.yaml")
    p.add_argument("--activations-dir", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--n-levels", type=int, default=5,
                   help="number of nested prefixes (coarse..full)")
    p.add_argument("--prefixes", default=None,
                   help="comma-separated prefix sizes; overrides --n-levels")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.activations_dir:
        cfg.data.activations_dir = args.activations_dir
    if args.out_dir:
        cfg.out_dir = args.out_dir
    if args.seed is not None:
        cfg.train.seed = args.seed
    if args.epochs is not None:
        cfg.train.epochs = args.epochs

    device = get_device(args.device)
    set_seed(cfg.train.seed)

    train_store, scale = build_store(cfg, "train", scale=None)
    n_leaf = 1 << cfg.model.d

    if args.prefixes:
        prefixes = [int(x) for x in args.prefixes.split(",")]
        ks = [max(1, min(m, round(cfg.model.k * m / n_leaf))) for m in prefixes]
    else:
        prefixes, ks = default_prefixes(n_leaf, cfg.model.k, n_levels=args.n_levels)
    print(f"[matryoshka] prefixes={prefixes} prefix_ks={ks}")

    model = MatryoshkaSAE(
        d=cfg.model.d, k=cfg.model.k, input_dim=cfg.model.input_dim,
        normalize_decoder=cfg.model.normalize_decoder,
        decoder_parallel_grad_removal=cfg.model.decoder_parallel_grad_removal,
        tie_init=cfg.model.tie_init,
        prefixes=prefixes, prefix_ks=ks,
    ).to(device)
    model.init_b_pre(train_store.mean().to(device))

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                            weight_decay=cfg.train.weight_decay)
    gen = torch.Generator().manual_seed(cfg.train.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    step, t0 = 0, time.time()
    for epoch in range(cfg.train.epochs):
        model.train()
        for batch in train_store.iter_batches(cfg.train.batch_size, shuffle=True,
                                               device=device, drop_last=True, generator=gen):
            loss = model.matryoshka_loss(batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if model.decoder_parallel_grad_removal:
                model.remove_decoder_parallel_grad()
            opt.step()
            model.normalize_decoder_()
            step += 1
        if (epoch + 1) % cfg.train.log_every == 0 or (epoch + 1) == cfg.train.epochs:
            print(f"[matryoshka] epoch {epoch+1}/{cfg.train.epochs} loss={loss.item():.4f}")

    payload = {
        "model_state": model.state_dict(),
        "config": cfg.to_dict(),
        "norm_scale": scale,
        "epoch": cfg.train.epochs,
        "step": step,
        "total_steps": step,
        "matryoshka": {"prefixes": prefixes, "prefix_ks": ks},
    }
    save_checkpoint(out_dir / "last.pt", payload)
    print(f"[matryoshka] done in {time.time()-t0:.1f}s, {step} steps -> {out_dir}")


if __name__ == "__main__":
    main()
