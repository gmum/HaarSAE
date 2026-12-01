#!/usr/bin/env python
"""Sibling-merge compression of the dictionary.

Collapse every level-h subtree into ONE atom: the node code is the sum of its
atoms' sparse codes (encoder unchanged) and the node direction is either
  avg    the activation-weighted mean of its decoder atoms (no fitting), or
  refit  the least-squares decoder for the node codes (fit on ImageNet train).
A tree whose subtrees hold redundant atoms (similar directions, co-firing)
loses little when merged. Scored on ImageNet val:
  merge.fvu_avg.h / merge.fvu_refit.h   population FVU of the merged decoder
  merge.acc_avg.h / merge.acc_refit.h   top-1 of a frozen [CLS] head on it
h = 13 is the unmerged SAE (refit = decoder refit only, the fair baseline).

Arms: haar_fixed, haar_random, and both dictionaries clustered on a TRAIN subset
(flat_clustered, haar_clustered) -- a tree fixed before seeing the val images.
Writes sibling_merge.json in the {"arms": ...} layout for aggregate_seeds.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from haarsae import tree
from haarsae.cluster import cluster_flat_sae, permute_atoms, random_permutation
from haarsae.data import ActivationStore, load_split
from haarsae.metrics import fit_linear_probe
from haarsae.sae import TopKSAE
from haarsae.utils import get_device, load_checkpoint


@torch.no_grad()
def merged_decoders(model, fit: torch.Tensor, h: int, batch_size: int):
    """(avg, refit) node decoders (2**h, D) from the fit activations."""
    d, W = model.d, model.W_dec.t()  # (n_leaf, D)
    M = 1 << h
    w = torch.zeros(model.n_leaf, device=fit.device)
    G = torch.zeros(M, M, device=fit.device)
    R = torch.zeros(M, W.shape[1], device=fit.device)
    for s in range(0, len(fit), batch_size):
        x = fit[s:s + batch_size]
        z = model(x).latents
        c = tree.aggregate_to_level(z, d, h, reduce="sum")
        w += z.sum(0)
        G += c.t() @ c
        R += c.t() @ (x - model.b_pre)
    wn = w.reshape(M, -1) + 1e-12
    avg = (wn[..., None] * W.reshape(M, -1, W.shape[1])).sum(1) / wn.sum(1, keepdim=True)
    ridge = 1e-4 * G.diagonal().mean().clamp(min=1e-12)
    refit = torch.linalg.solve(G + ridge * torch.eye(M, device=G.device), R)
    return avg, refit


@torch.no_grad()
def score(model, val: torch.Tensor, labels, Dm, h: int, head, batch_size: int):
    Wh, bh = head
    vbar = val.mean(0)
    err = var = correct = 0.0
    for s in range(0, len(val), batch_size):
        x = val[s:s + batch_size]
        c = tree.aggregate_to_level(model(x).latents, model.d, h, reduce="sum")
        rec = model.b_pre + c @ Dm
        err += float(((x - rec) ** 2).sum())
        var += float(((x - vbar) ** 2).sum())
        correct += float(((rec @ Wh.t() + bh).argmax(1) == labels[s:s + batch_size]).sum())
    return err / var, correct / len(val)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--haar", required=True)
    p.add_argument("--flat", required=True)
    p.add_argument("--activations-dir", required=True)
    p.add_argument("--levels", type=int, nargs="+", default=[13, 12, 11, 10, 9])
    p.add_argument("--fit-samples", type=int, default=200_000, help="train images for weights/refit")
    p.add_argument("--cluster-samples", type=int, default=4096)
    p.add_argument("--probe-epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    device = get_device(args.device)
    haar_ckpt = load_checkpoint(args.haar)
    haar = TopKSAE.from_checkpoint(haar_ckpt, device)
    flat = TopKSAE.from_checkpoint(load_checkpoint(args.flat), device)
    scale = haar_ckpt.get("norm_scale", 1.0) if haar_ckpt["config"]["data"]["normalize_norm"] else None
    tr_acts, tr_labels = load_split(args.activations_dir, "train")
    va_acts, va_labels = load_split(args.activations_dir, "val")
    tr_store = ActivationStore(tr_acts, tr_labels, scale=scale)
    val = ActivationStore(va_acts, scale=scale).acts.to(device)
    labels = va_labels.to(device)
    g = torch.Generator().manual_seed(args.seed)
    sub = torch.randperm(tr_store.n, generator=g)[:args.fit_samples]
    fit = tr_store.acts[sub].to(device)
    num_classes = int(torch.cat([tr_labels, va_labels]).max()) + 1

    print("[merge] fitting the frozen [CLS] head ...")
    head = fit_linear_probe(tr_store, num_classes, device=device, epochs=args.probe_epochs,
                            batch_size=args.batch_size, seed=args.seed)
    cl_store = ActivationStore(fit)  # train subset, already scaled
    cluster = dict(features="activation", matching="greedy", n_samples=args.cluster_samples,
                   device=device, batch_size=args.batch_size, seed=args.seed)
    arms = {
        "haar_fixed": haar,
        "flat_clustered": cluster_flat_sae(flat, cl_store, **cluster)[0],
        "haar_clustered": cluster_flat_sae(haar, cl_store, **cluster)[0],
        "haar_random": permute_atoms(haar, random_permutation(haar, seed=args.seed)),
    }
    res: dict = {"haar": args.haar, "flat": args.flat, "arms": {}}
    for name, m in arms.items():
        r: dict = {}
        for h in args.levels:
            avg, refit = merged_decoders(m, fit, h, args.batch_size)
            for kind, Dm in (("avg", avg), ("refit", refit)):
                fvu, acc = score(m, val, labels, Dm, h, head, args.batch_size)
                r.setdefault(f"fvu_{kind}", {})[str(h)] = fvu
                r.setdefault(f"acc_{kind}", {})[str(h)] = acc
            print(f"[merge] {name} h={h}: " + ", ".join(f"{k} {v[str(h)]:.4f}" for k, v in r.items()))
        res["arms"][name] = {"merge": r}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sibling_merge.json").write_text(json.dumps(res, indent=2))
    print(f"[merge] wrote {out / 'sibling_merge.json'}")


if __name__ == "__main__":
    main()
