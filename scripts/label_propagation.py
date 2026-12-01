#!/usr/bin/env python
"""Annotation-efficient atom naming by tree label propagation.

An analyst names a random fraction p of the live atoms; every other live atom
borrows the name of its nearest named relative in the tree (the smallest
subtree containing it that holds a named atom; several named atoms vote with
their normalised class profiles). An atom's true name is its top class by mean
sparse code on the TARGET data (Places365 or ImageNet-Sketch).
  prop.top1.P     share of unnamed live atoms given their true name
  prop.clip.P     centred CLIP text cosine of borrowed vs true name
  prop.wup.P      WordNet Wu-Palmer of borrowed vs true name (--wordnet, ImageNet classes)
  prop.top1_sS.P  top-1 restricted to atoms whose nearest named relative is S levels up
  prop.frac_sS.P  share of unnamed atoms at that distance (S=1 sibling, 2 cousin, 3 = 3+)
P is p in percent. Arms: haar_fixed, haar_random, flat_clustered / haar_clustered
(tree fit on ImageNet TRAIN and frozen), and flat_clustered_target, a tree refit on
the target data itself (oracle upper bound for the control).
Writes label_propagation.json in the {"arms": ...} layout for aggregate_seeds.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from haarsae import tree
from haarsae.cluster import cluster_flat_sae, permute_atoms, random_permutation
from haarsae.data import ActivationStore, load_split
from haarsae.metrics.clip_semantic import compute_class_means
from haarsae.sae import TopKSAE
from haarsae.utils import get_device, load_checkpoint


def propagate(prof: torch.Tensor, named: torch.Tensor, d: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(borrowed class, levels up to the nearest named relative) per atom.

    prof: (n_leaf, C) row-normalised class profiles; named: (n_leaf,) bool.
    Atoms with no named relative at any level get distance 0 and class -1.
    """
    n = prof.shape[0]
    pred = torch.full((n,), -1, dtype=torch.long)
    dist = torch.zeros(n, dtype=torch.long)
    votes_leaf = (prof * named[:, None]).t()  # (C, n_leaf)
    leaf = torch.arange(n)
    for s in range(1, d + 1):
        votes = tree.aggregate_to_level(votes_leaf, d, d - s, reduce="sum")[:, leaf >> s]  # (C, n)
        new = (pred < 0) & (votes.sum(0) > 0)
        pred[new] = votes[:, new].argmax(0)
        dist[new] = s
    return pred, dist


def score(prof, true, live, p, draws, d, sim_clip, sim_wup, seed) -> dict:
    out: dict = {}
    g = torch.Generator().manual_seed(seed)
    acc: dict = {}
    for _ in range(draws):
        named = live & (torch.rand(len(live), generator=g) < p)
        pred, dist = propagate(prof, named, d)
        ev = live & ~named & (pred >= 0)
        hit = (pred == true)[ev].float()
        r = {"top1": hit.mean(), "clip": sim_clip[pred[ev], true[ev]].mean()}
        if sim_wup is not None:
            r["wup"] = sim_wup[pred[ev], true[ev]].mean()
        ds = dist[ev].clamp(max=3)
        for s in (1, 2, 3):
            r[f"frac_s{s}"] = (ds == s).float().mean()
            r[f"top1_s{s}"] = hit[ds == s].mean() if (ds == s).any() else torch.tensor(float("nan"))
        for k, v in r.items():
            acc.setdefault(k, []).append(float(v))
    for k, v in acc.items():
        out[k] = {str(round(100 * p)): sum(v) / len(v)}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--haar", required=True)
    p.add_argument("--flat", required=True)
    p.add_argument("--activations-dir", required=True, help="target val.pt (labelled) + ImageNet train.pt")
    p.add_argument("--clip", default=None, help="target clip_text.pt (default: <activations-dir>/clip_text.pt)")
    p.add_argument("--wordnet", default=None, help="wordnet_wup.json (ImageNet-class targets only)")
    p.add_argument("--p", type=float, nargs="+", default=[0.25], help="fractions of live atoms named")
    p.add_argument("--draws", type=int, default=10)
    p.add_argument("--cluster-samples", type=int, default=4096)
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
    tr_acts, _ = load_split(args.activations_dir, "train")
    va_acts, va_labels = load_split(args.activations_dir, "val")
    val = ActivationStore(va_acts, va_labels, scale=scale)
    g = torch.Generator().manual_seed(args.seed)
    tr = ActivationStore(tr_acts[torch.randperm(len(tr_acts), generator=g)[:args.cluster_samples]], scale=scale)
    clip = torch.load(args.clip or Path(args.activations_dir) / "clip_text.pt", map_location="cpu",
                      weights_only=False)["emb"]
    num_classes = clip.shape[0]
    assert int(va_labels.max()) < num_classes, "labels exceed the CLIP class list"
    clip = torch.nn.functional.normalize(clip.float() - clip.float().mean(0), dim=1)  # centred, as in the lift
    sim_clip = clip @ clip.t()
    sim_wup = None
    if args.wordnet:
        with open(args.wordnet) as fh:
            sim_wup = torch.tensor(json.load(fh)["sim"])
    assert sim_wup is None or sim_wup.shape[0] == num_classes, "WordNet and CLIP classes differ"

    cluster = dict(features="activation", matching="greedy", n_samples=args.cluster_samples,
                   device=device, batch_size=args.batch_size, seed=args.seed)
    arms = {
        "haar_fixed": haar,
        "flat_clustered": cluster_flat_sae(flat, tr, **cluster)[0],
        "haar_clustered": cluster_flat_sae(haar, tr, **cluster)[0],
        "haar_random": permute_atoms(haar, random_permutation(haar, seed=args.seed)),
        "flat_clustered_target": cluster_flat_sae(flat, val, **cluster)[0],
    }
    res: dict = {"haar": args.haar, "flat": args.flat, "arms": {}}
    for name, m in arms.items():
        M, _ = compute_class_means(m, val, num_classes, device=device, batch_size=args.batch_size,
                                   code="sparse")
        prof = M.t()  # (n_leaf, C)
        mass = prof.sum(1)
        live = mass > 0
        prof = prof / mass.clamp(min=1e-12)[:, None]
        true = prof.argmax(1)
        r: dict = {}
        for q in args.p:
            for k, v in score(prof, true, live, q, args.draws, m.d, sim_clip, sim_wup, args.seed).items():
                r.setdefault(k, {}).update(v)
        print(f"[prop] {name}: live {int(live.sum())}, " + ", ".join(f"{k} {v}" for k, v in r.items()))
        res["arms"][name] = {"prop": r}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "label_propagation.json").write_text(json.dumps(res, indent=2))
    print(f"[prop] wrote {out / 'label_propagation.json'}")


if __name__ == "__main__":
    main()
