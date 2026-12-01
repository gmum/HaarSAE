#!/usr/bin/env python
"""Concept erasure with subtrees.

For every class c, take its *home* subtree at level h (the level-h node holding
most of c's mean sparse code on TRAINING images), zero those atoms in the sparse
code of validation images, decode, and classify the reconstruction with a frozen
linear head fit on raw [CLS]. A good concept index erases c and little else:

  drop_target.h   accuracy drop on images of c                (want high)
  drop_other.h    accuracy drop on a fixed set of other images (want low)
  drop_rand.h     drop on images of c when a RANDOM level-h node is erased (null)
  sel.h           drop_target - drop_other   (selective erasure)
  spec.h          drop_target - drop_rand    (the home subtree, not any subtree)
  coverage.h      fraction of c's images with an active atom in the home subtree

Drops are measured against the unedited SAE reconstruction. Arms as in
scripts/paired_eval.py (identical clustering): haar_fixed, flat_clustered,
haar_clustered, plus haar_random (random tree). Writes concept_erasure.json in the
{"arms": ...} layout for aggregate_seeds.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from haarsae import tree
from haarsae.cluster import cluster_flat_sae, permute_atoms, random_permutation
from haarsae.data import ActivationStore, load_split
from haarsae.metrics import compute_class_means, fit_linear_probe
from haarsae.sae import TopKSAE
from haarsae.utils import get_device, load_checkpoint


@torch.no_grad()
def sparse_codes(model, store, device, batch_size):
    idx, val = [], []
    for x in store.iter_batches(batch_size, shuffle=False, device=device):
        out = model(x)
        i = out.topk_indices
        idx.append(i)
        val.append(out.latents.gather(1, i))
    return torch.cat(idx), torch.cat(val)


@torch.no_grad()
def predict(model, W, b, idx, val, chunk=4096):
    """argmax of the frozen head on the decoded (possibly edited) sparse code."""
    atoms = model.W_dec.t()  # (n_leaf, D)
    out = []
    for s in range(0, len(idx), chunk):
        rec = model.b_pre + (val[s:s + chunk, :, None] * atoms[idx[s:s + chunk]]).sum(1)
        out.append((rec @ W.t() + b).argmax(1))
    return torch.cat(out)


@torch.no_grad()
def arm_metrics(model, tr_store, idx, val, labels, W, b, num_classes, levels, others, device,
                batch_size, seed) -> dict:
    d = model.d
    M, _ = compute_class_means(model, tr_store, num_classes, device=device,
                               batch_size=batch_size, code="sparse")
    g = torch.Generator().manual_seed(seed)
    clean = predict(model, W, b, idx, val)
    correct = clean == labels
    out: dict = {"recon_acc": float(correct.float().mean())}
    by_class = [(labels == c).nonzero().squeeze(1) for c in range(num_classes)]
    for h in levels:
        size = 1 << (d - h)
        home = tree.aggregate_to_level(M, d, h, reduce="sum").argmax(1)
        rnd = (home + 1 + torch.randint(0, (1 << h) - 1, (num_classes,), generator=g)) % (1 << h)
        acc = {k: [] for k in ("t_clean", "t_erased", "t_rand", "o_clean", "o_erased", "cov")}
        for c in range(num_classes):
            t = by_class[c]
            if len(t) == 0:
                continue
            o = others[labels[others] != c]

            def erased_acc(rows, node):
                lo = int(node) * size
                keep = ~((idx[rows] >= lo) & (idx[rows] < lo + size))
                pred = predict(model, W, b, idx[rows], val[rows] * keep)
                return float((pred == labels[rows]).float().mean()), keep

            a_t, keep_t = erased_acc(t, home[c])
            acc["t_clean"].append(float(correct[t].float().mean()))
            acc["t_erased"].append(a_t)
            acc["cov"].append(float((~keep_t).any(1).float().mean()))
            acc["t_rand"].append(erased_acc(t, rnd[c])[0])
            acc["o_clean"].append(float(correct[o].float().mean()))
            acc["o_erased"].append(erased_acc(o, home[c])[0])
        m = {k: sum(v) / len(v) for k, v in acc.items()}
        H = str(h)
        out.setdefault("drop_target", {})[H] = m["t_clean"] - m["t_erased"]
        out.setdefault("drop_other", {})[H] = m["o_clean"] - m["o_erased"]
        out.setdefault("drop_rand", {})[H] = m["t_clean"] - m["t_rand"]
        out.setdefault("sel", {})[H] = (m["t_clean"] - m["t_erased"]) - (m["o_clean"] - m["o_erased"])
        out.setdefault("spec", {})[H] = m["t_rand"] - m["t_erased"]
        out.setdefault("coverage", {})[H] = m["cov"]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--haar", required=True)
    p.add_argument("--flat", required=True)
    p.add_argument("--activations-dir", required=True)
    p.add_argument("--levels", type=int, nargs="+", default=[6, 8, 10])
    p.add_argument("--n-others", type=int, default=2000, help="fixed set of other-class images")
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
    labels = val_labels.to(device)
    g = torch.Generator().manual_seed(args.seed)
    others = torch.randperm(len(labels), generator=g)[:args.n_others].to(device)

    cluster = dict(features="activation", matching="greedy", n_samples=args.cluster_samples,
                   device=device, batch_size=args.batch_size, seed=args.seed)
    arms = {
        "haar_fixed": haar,
        "flat_clustered": cluster_flat_sae(flat, val_store, **cluster)[0],
        "haar_clustered": cluster_flat_sae(haar, val_store, **cluster)[0],
        "haar_random": permute_atoms(haar, random_permutation(haar, seed=args.seed)),
    }
    print("[erasure] fitting the frozen [CLS] classifier ...")
    W, b = fit_linear_probe(tr_store, num_classes, device=device, epochs=args.probe_epochs,
                            batch_size=args.batch_size, seed=args.seed)

    res: dict = {"haar": args.haar, "flat": args.flat, "arms": {}}
    for name, m in arms.items():
        print(f"[erasure] arm {name}")
        idx, val = sparse_codes(m, val_store, device, args.batch_size)
        res["arms"][name] = {"erasure": arm_metrics(
            m, tr_store, idx, val, labels, W, b, num_classes, args.levels, others, device,
            args.batch_size, args.seed)}
        print(json.dumps(res["arms"][name], indent=1))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "concept_erasure.json").write_text(json.dumps(res, indent=2))
    print(f"[erasure] wrote {out / 'concept_erasure.json'}")


if __name__ == "__main__":
    main()
