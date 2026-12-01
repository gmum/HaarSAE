#!/usr/bin/env python
"""How much smaller is the alpha-weighted Haar loss than eq. 6?

At equal total pair weight, ``haar_energy(t, alpha)`` shrinks as alpha grows
(coarse-level differences are differences of means), so ``lambda_0 = 4`` pulls
less hard. This measures ``r(alpha) = E[L_alpha] / E[L_0]`` on training batches,
at the initialisation train.py uses for a fresh run (same seed, same b_pre
init), and optionally on trained checkpoints. A matched run then uses
``lambda_0 = 4 / r(alpha)`` so lambda * L_Haar starts at the paper's value.

Example:
    python scripts/haar_alpha_scale.py --config configs/default.yaml \
        --activations-dir $ACT_DIR --seed 1990 --alphas 0.5 1.0 \
        --ckpts $RUNS_DIR/haarsae_reverse_s1990/epoch0040.pt $RUNS_DIR/haarsae_reverse_s1990/last.pt \
        --out $RUNS_DIR/alpha_scale/alpha_scale.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from haarsae.config import load_config
from haarsae.haar import haar_energy
from haarsae.sae import TopKSAE
from haarsae.train import build_store
from haarsae.utils import get_device, load_checkpoint, set_seed


@torch.no_grad()
def ratios(model, store, alphas, n_batches, batch_size, device, seed) -> dict:
    gen = torch.Generator().manual_seed(seed)
    tot = {a: 0.0 for a in [0.0, *alphas]}
    for i, batch in enumerate(store.iter_batches(batch_size, shuffle=True, device=device,
                                                 drop_last=True, generator=gen)):
        if i == n_batches:
            break
        act = model(batch).act
        for a in tot:
            tot[a] += float(haar_energy(act, a))
    return {"L0": tot[0.0] / n_batches,
            **{str(a): tot[a] / tot[0.0] for a in alphas}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--activations-dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--alphas", type=float, nargs="+", default=[0.5, 1.0])
    p.add_argument("--ckpts", nargs="*", default=[], help="trained eq.-6 checkpoints to also measure")
    p.add_argument("--n-batches", type=int, default=16)
    p.add_argument("--device", default=None)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    cfg = load_config(args.config)
    cfg.data.activations_dir = args.activations_dir
    cfg.train.seed = args.seed
    device = get_device(args.device)
    set_seed(args.seed)
    store, _ = build_store(cfg, "train", scale=None)

    # fresh model exactly as train.py builds it for this seed
    model = TopKSAE(d=cfg.model.d, k=cfg.model.k, input_dim=cfg.model.input_dim,
                    normalize_decoder=cfg.model.normalize_decoder,
                    decoder_parallel_grad_removal=cfg.model.decoder_parallel_grad_removal,
                    tie_init=cfg.model.tie_init).to(device)
    model.init_b_pre(store.mean().to(device))
    res = {"init": ratios(model, store, args.alphas, args.n_batches, cfg.train.batch_size, device, args.seed)}
    for c in args.ckpts:
        m = TopKSAE.from_checkpoint(load_checkpoint(c), device)
        res[c] = ratios(m, store, args.alphas, args.n_batches, cfg.train.batch_size, device, args.seed)

    lam0 = cfg.lam.lambda_0
    res["matched_lambda0"] = {str(a): lam0 / res["init"][str(a)] for a in args.alphas}
    for k, v in res.items():
        print(f"[alpha-scale] {k}: " + ", ".join(f"{a}={x:.4g}" for a, x in v.items()))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"[alpha-scale] wrote {out}")


if __name__ == "__main__":
    main()
