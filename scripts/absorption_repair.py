#!/usr/bin/env python
"""Hypernym absorption and subtree repair.

SAEBench-style absorption with WordNet hypernyms in place of first letters.
For every hypernym H covering 5..200 ImageNet classes:
  probe p_H    unit difference of class-mean [CLS] activations, in H minus not in H (train)
  main atom    the atom with the largest class-mean sparse-code gap for H (train)
  misses       val images of H on which the main atom is silent (absorbed or missed)
Per arm (a placement of the same atoms on the tree), for the level-h node that
contains the main atom:
  absorb.miss.13  share of H images where the main atom is silent (dictionary property)
  absorb.ap.h     AP for H on val of the node's probe-projected score
                  sum_{i in node} z_i (d_i . p_H); h = 13 is the main atom alone
  absorb.rep.h    on the missed images: projection onto p_H recovered by the node's
                  other atoms, over the input's projection (x - b_pre) . p_H
Arms: haar_fixed, haar_random, flat_clustered / haar_clustered (activation
clustering on ImageNet TRAIN, frozen). Needs wordnet_wup.json (its "ancestors").
Writes absorption_repair.json in the {"arms": ...} layout for aggregate_seeds.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cub_attributes import average_precision
from haarsae.cluster import cluster_flat_sae, permute_atoms, random_permutation
from haarsae.data import ActivationStore, load_split
from haarsae.sae import TopKSAE
from haarsae.utils import get_device, load_checkpoint


def hypernyms(ancestors: list[list[str]], lo: int, hi: int) -> dict[str, torch.Tensor]:
    """Synset -> bool class mask, for synsets above lo..hi classes (first hypernym path)."""
    # first WordNet path only; multi-parent classes count under one branch
    sets: dict[str, list[int]] = {}
    for c, path in enumerate(ancestors):
        for s in path[:-1]:
            sets.setdefault(s, []).append(c)
    out = {}
    for s, cs in sets.items():
        if lo <= len(cs) <= hi:
            m = torch.zeros(len(ancestors), dtype=torch.bool)
            m[cs] = True
            out[s] = m
    return out


@torch.no_grad()
def codes(model, x: torch.Tensor, batch_size: int) -> torch.Tensor:
    return torch.cat([model(x[s:s + batch_size]).latents for s in range(0, len(x), batch_size)])


@torch.no_grad()
def class_means(v: torch.Tensor, y: torch.Tensor, C: int) -> torch.Tensor:
    s = torch.zeros(C, v.shape[1], device=v.device).index_add_(0, y, v)
    return s / torch.bincount(y, minlength=C).clamp(min=1)[:, None]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--haar", required=True)
    p.add_argument("--flat", required=True)
    p.add_argument("--activations-dir", required=True)
    p.add_argument("--wordnet", required=True, help="wordnet_wup.json (uses 'ancestors')")
    p.add_argument("--levels", type=int, nargs="+", default=[13, 12, 11, 10])
    p.add_argument("--min-classes", type=int, default=5)
    p.add_argument("--max-classes", type=int, default=200)
    p.add_argument("--fit-samples", type=int, default=200_000)
    p.add_argument("--cluster-samples", type=int, default=4096)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    torch.set_grad_enabled(False)
    device = get_device(args.device)
    haar_ckpt = load_checkpoint(args.haar)
    haar = TopKSAE.from_checkpoint(haar_ckpt, device)
    flat = TopKSAE.from_checkpoint(load_checkpoint(args.flat), device)
    scale = haar_ckpt.get("norm_scale", 1.0) if haar_ckpt["config"]["data"]["normalize_norm"] else None
    tr_acts, tr_labels = load_split(args.activations_dir, "train")
    va_acts, va_labels = load_split(args.activations_dir, "val")
    g = torch.Generator().manual_seed(args.seed)
    sub = torch.randperm(len(tr_acts), generator=g)[:args.fit_samples]
    xt = ActivationStore(tr_acts[sub], scale=scale).acts.to(device)
    yt = tr_labels[sub].to(device)
    xv = ActivationStore(va_acts, scale=scale).acts.to(device)
    yv = va_labels.to(device)
    with open(args.wordnet) as fh:
        H = hypernyms(json.load(fh)["ancestors"], args.min_classes, args.max_classes)
    C = len(next(iter(H.values())))
    print(f"[absorb] {len(H)} hypernyms with {args.min_classes}..{args.max_classes} classes")

    mu_x = class_means(xt, yt, C)
    probes, pos_val = {}, {}
    for s, m in H.items():
        m = m.to(device)
        probes[s] = torch.nn.functional.normalize(mu_x[m].mean(0) - mu_x[~m].mean(0), dim=0)
        pos_val[s] = m[yv]

    cl_store = ActivationStore(xt[:args.cluster_samples])  # train subset, already scaled
    cluster = dict(features="activation", matching="greedy", n_samples=args.cluster_samples,
                   device=device, batch_size=args.batch_size, seed=args.seed)
    arms = {
        "haar_fixed": haar,
        "flat_clustered": cluster_flat_sae(flat, cl_store, **cluster)[0],
        "haar_clustered": cluster_flat_sae(haar, cl_store, **cluster)[0],
        "haar_random": permute_atoms(haar, random_permutation(haar, seed=args.seed)),
    }
    res: dict = {"haar": args.haar, "flat": args.flat, "arms": {}}
    for name, model in arms.items():
        mu_z = class_means(codes(model, xt, args.batch_size), yt, C)
        zv = codes(model, xv, args.batch_size)
        xbar = xv - model.b_pre
        Wd = model.W_dec.t()  # (n_leaf, D)
        acc: dict = {}
        ga = torch.Generator().manual_seed(args.seed)
        for s, m in H.items():
            m = m.to(device)
            main = int((mu_z[m].mean(0) - mu_z[~m].mean(0)).argmax())
            ph, pos = probes[s], pos_val[s]
            proj = Wd @ ph  # (n_leaf,) d_i . p_H
            miss = pos & (zv[:, main] == 0)
            acc.setdefault("miss.13", []).append(float(miss.sum() / pos.sum()))
            for h in args.levels:
                size = 1 << (model.d - h)
                lo = (main // size) * size
                node = slice(lo, lo + size)
                score = zv[:, node] @ proj[node]
                acc.setdefault(f"ap.{h}", []).append(average_precision(score, pos, ga))
                if h < model.d and miss.any():
                    other = score[miss] - zv[miss, main] * proj[main]
                    acc.setdefault(f"rep.{h}", []).append(float(other.sum() / (xbar[miss] @ ph).sum()))
        r: dict = {}
        for k, v in acc.items():
            metric, h = k.split(".")
            r.setdefault(metric, {})[h] = sum(v) / len(v)
        print(f"[absorb] {name}: " + ", ".join(f"{k} {v}" for k, v in r.items()))
        res["arms"][name] = {"absorb": r}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "absorption_repair.json").write_text(json.dumps(res, indent=2))
    print(f"[absorb] wrote {out / 'absorption_repair.json'}")


if __name__ == "__main__":
    main()
