#!/usr/bin/env python
"""Downstream interpretability tasks on the tree.

Arms as in scripts/paired_eval.py (same post-hoc clustering, so the
"train flat then cluster" control is built in), plus a random-tree null:
  haar_fixed, flat_clustered, haar_clustered, haar_random.

Every class c gets a *home* subtree at level h: the level-h node holding most of
c's mean sparse code, measured on TRAINING images (the errors are measured on
validation images, so homes and errors never share data).

  1. Error localisation (understanding model failures). A frozen linear
     classifier on raw [CLS] (the ablation head) makes val errors (true t,
     predicted p).
       err_share.h      fraction of all errors whose t and p share a home at h
       err_share_rand.h same for uniformly random class pairs (chance)
       err_hit_pred.h   fraction of misclassified images whose sparse code puts
                        mass in the home subtree of the PREDICTED class
       err_hit_rand.h   same for a random wrong class (chance)
  2. Concept discovery (no labels in training). NMI between class -> home node
     at level h and class -> WordNet ancestor at depth k (--wordnet json with
     "ancestors", from scripts/wordnet_similarity.py):
       nmi_wn<k>.h

Writes downstream_eval.json in the {"arms": ...} layout for aggregate_seeds.py.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from haarsae import tree
from haarsae.cluster import cluster_flat_sae, permute_atoms, random_permutation
from haarsae.data import ActivationStore, load_split
from haarsae.metrics import compute_class_means, fit_linear_probe
from haarsae.sae import TopKSAE
from haarsae.utils import get_device, load_checkpoint


def nmi(a: torch.Tensor, b: torch.Tensor) -> float:
    """Normalised mutual information (arithmetic mean normalisation)."""
    _, a = torch.unique(a, return_inverse=True)
    _, b = torch.unique(b, return_inverse=True)
    joint = torch.zeros(int(a.max()) + 1, int(b.max()) + 1, dtype=torch.float64)
    joint.index_put_((a, b), torch.ones(len(a), dtype=torch.float64), accumulate=True)
    joint /= joint.sum()
    pa, pb = joint.sum(1), joint.sum(0)
    nz = joint > 0
    mi = (joint[nz] * (joint[nz] / (pa[:, None] * pb[None, :])[nz]).log()).sum()
    ent = lambda p: -(p[p > 0] * p[p > 0].log()).sum()
    denom = (ent(pa) + ent(pb)) / 2
    return float(mi / denom) if denom > 0 else 0.0


@torch.no_grad()
def predictions(store: ActivationStore, W, b, device, batch_size) -> torch.Tensor:
    return torch.cat([(x @ W.t() + b).argmax(1).cpu()
                      for x in store.iter_batches(batch_size, shuffle=False, device=device)])


@torch.no_grad()
def arm_metrics(model, tr_store, val_store, true, pred, num_classes, levels, ancestors,
                device, batch_size, seed) -> dict:
    d = model.d
    M, _ = compute_class_means(model, tr_store, num_classes, device=device,
                               batch_size=batch_size, code="sparse")
    g = torch.Generator().manual_seed(seed)
    wrong = (pred != true).nonzero().squeeze(1)
    rand_cls = (true[wrong] + 1 + torch.randint(0, num_classes - 1, (len(wrong),), generator=g)) % num_classes
    # random wrong class that is not the true one; may equal pred (rare, harmless for chance)
    homes = {h: tree.aggregate_to_level(M, d, h, reduce="sum").argmax(1) for h in levels}

    # per-image mass in home(pred) / home(random) for misclassified val images
    hit_pred = {h: torch.zeros(len(wrong)) for h in levels}
    hit_rand = {h: torch.zeros(len(wrong)) for h in levels}
    pos_in_wrong = torch.full((len(true),), -1, dtype=torch.long)
    pos_in_wrong[wrong] = torch.arange(len(wrong))
    start = 0
    for x in val_store.iter_batches(batch_size, shuffle=False, device=device):
        n = x.shape[0]
        idx = pos_in_wrong[start:start + n]
        sel = (idx >= 0).nonzero().squeeze(1)
        if len(sel):
            z = model(x[sel.to(device)]).latents.cpu()
            w_idx = idx[sel]
            for h in levels:
                agg = tree.aggregate_to_level(z, d, h, reduce="sum")
                hp = homes[h][pred[wrong[w_idx]]]
                hr = homes[h][rand_cls[w_idx]]
                hit_pred[h][w_idx] = (agg.gather(1, hp[:, None]).squeeze(1) > 0).float()
                hit_rand[h][w_idx] = (agg.gather(1, hr[:, None]).squeeze(1) > 0).float()
        start += n

    out: dict = {"n_errors": len(wrong)}
    for h in levels:
        hm = homes[h]
        share = (hm[true[wrong]] == hm[pred[wrong]]).float().mean().item()
        counts = torch.bincount(hm, minlength=1 << h).double()
        chance = float(((counts * (counts - 1)).sum() / (num_classes * (num_classes - 1))).item())
        out.setdefault("err_share", {})[str(h)] = share
        out.setdefault("err_share_rand", {})[str(h)] = chance
        out.setdefault("err_share_lift", {})[str(h)] = share - chance
        out.setdefault("err_hit_pred", {})[str(h)] = hit_pred[h].mean().item()
        out.setdefault("err_hit_rand", {})[str(h)] = hit_rand[h].mean().item()
        out.setdefault("err_hit_lift", {})[str(h)] = (hit_pred[h] - hit_rand[h]).mean().item()
        for k, anc in (ancestors or {}).items():
            out.setdefault(f"nmi_wn{k}", {})[str(h)] = nmi(hm, anc)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--haar", required=True)
    p.add_argument("--flat", required=True)
    p.add_argument("--activations-dir", required=True)
    p.add_argument("--wordnet", default=None, help="json with 'ancestors' (wordnet_similarity.py)")
    p.add_argument("--wn-depths", type=int, nargs="+", default=[4, 6, 8])
    p.add_argument("--levels", type=int, nargs="+", default=[4, 6, 8, 10])
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--cluster-samples", type=int, default=4096)
    p.add_argument("--probe-epochs", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    device = get_device(args.device)
    haar_ckpt = load_checkpoint(args.haar)
    haar = TopKSAE.from_checkpoint(haar_ckpt, device)
    flat = TopKSAE.from_checkpoint(load_checkpoint(args.flat), device)
    scale = haar_ckpt.get("norm_scale", 1.0) if haar_ckpt["config"]["data"]["normalize_norm"] else None
    val_acts, val_labels = load_split(args.activations_dir, "val")
    tr_acts, tr_labels = load_split(args.activations_dir, "train")
    val_store = ActivationStore(val_acts, val_labels, scale=scale)
    tr_store = ActivationStore(tr_acts, tr_labels, scale=scale)
    num_classes = int(torch.cat([tr_labels, val_labels]).max().item()) + 1

    ancestors = None
    if args.wordnet:
        with open(args.wordnet) as fh:
            paths = json.load(fh)["ancestors"]  # per class: hypernym path root -> synset
        ancestors = {}
        for k in args.wn_depths:
            names = [pth[min(k, len(pth) - 1)] for pth in paths]
            ids = {n: i for i, n in enumerate(sorted(set(names)))}
            ancestors[k] = torch.tensor([ids[n] for n in names])
        for k, a in ancestors.items():
            print(f"[downstream] WordNet depth {k}: {len(torch.unique(a))} categories")

    cluster = dict(features="activation", matching="greedy", n_samples=args.cluster_samples,
                   device=device, batch_size=args.batch_size, seed=args.seed)
    arms = {
        "haar_fixed": haar,
        "flat_clustered": cluster_flat_sae(flat, val_store, **cluster)[0],
        "haar_clustered": cluster_flat_sae(haar, val_store, **cluster)[0],
        "haar_random": permute_atoms(haar, random_permutation(haar, seed=args.seed)),
    }

    print("[downstream] fitting the frozen [CLS] classifier ...")
    W, b = fit_linear_probe(tr_store, num_classes, device=device, epochs=args.probe_epochs,
                            batch_size=args.batch_size, seed=args.seed)
    pred = predictions(val_store, W, b, device, args.batch_size)
    true = val_labels.cpu()
    print(f"[downstream] classifier val acc {float((pred == true).float().mean()):.4f}")

    res: dict = {"haar": args.haar, "flat": args.flat,
                 "classifier_acc": float((pred == true).float().mean()), "arms": {}}
    for name, m in arms.items():
        print(f"[downstream] arm {name}")
        res["arms"][name] = {"downstream": arm_metrics(
            m, tr_store, val_store, true, pred, num_classes, args.levels, ancestors,
            device, args.batch_size, args.seed)}
        print(json.dumps(res["arms"][name], indent=1)[:1500])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "downstream_eval.json").write_text(json.dumps(res, indent=2))
    print(f"[downstream] wrote {out / 'downstream_eval.json'}")


if __name__ == "__main__":
    main()
