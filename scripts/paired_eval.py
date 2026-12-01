#!/usr/bin/env python
"""Paired measurements on one (HaarSAE, flat) checkpoint pair.

Arms (same post-hoc clustering as scripts/decisive_control.py):
  haar_fixed      HaarSAE on its own tree
  flat_clustered  flat lambda=0 SAE reordered by clustering (the control)
  haar_clustered  HaarSAE reordered by the SAME clustering
  matr_identity / matr_clustered   optional, with --matryoshka
  flat_identity / haar_random      optional, with --null-arms: probe baselines
                                   for arbitrary (unclustered) groupings

Per arm:
  * CLIP lift from the dense pre-top-k code t AND the sparse post-top-k code z,
    centered + raw, levels s = 0..3 from the leaf.
  * level-h linear probe on dense vs sparse subtree sums.
  * causal ablation with count-, mass- and decoded-norm-matched random controls.

Writes paired_eval.json in the decisive-control layout ({"arms": {...}}), so
scripts/aggregate_seeds.py aggregates it across seeds.

Example (CPU smoke):
    python scripts/paired_eval.py --haar runs/smoke/last.pt --flat runs/smoke_flat/last.pt \
        --activations-dir data/synth --probe-levels 2 4 --out runs/paired_smoke
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from haarsae.cluster import cluster_flat_sae, permute_atoms, random_permutation
from haarsae.data import ActivationStore, load_split
from haarsae.sae import TopKSAE
from haarsae.utils import load_checkpoint, get_device
from haarsae.metrics import (
    compute_fvu,
    compute_class_means,
    clip_semantic_lift,
    kernel_semantic_lift,
    sibling_correlation_by_lca,
    fit_linear_probe,
    subtree_ablation_selectivity,
    fit_and_eval_probe,
    raw_feature_fn,
    sae_level_feature_fn,
)


def clip_block(model, store, clip_emb, device, batch_size, wordnet=None) -> dict:
    out = {}
    for code in ("dense", "sparse"):
        M_relu, M_signed = compute_class_means(
            model, store, clip_emb.shape[0], device=device, batch_size=batch_size, code=code)
        # atoms never in the top-k have zero centroids and drop out of the lift
        out[f"{code}_zero_atoms"] = int((M_relu.abs().sum(0) == 0).sum().item())
        for center in (True, False):
            lift = clip_semantic_lift(M_relu, M_signed, clip_emb, model.d, center=center)
            out[f"{code}_{'centered' if center else 'raw'}"] = {
                str(s): lift[s]["relu_lift"] for s in lift}
        if wordnet is not None:  # CLIP-free lift: WordNet Wu-Palmer kernel
            lift = kernel_semantic_lift(M_relu, wordnet, model.d)
            out[f"wordnet_{code}"] = {str(s): lift[s]["lift"] for s in lift}
            out[f"wordnet_{code}_sib"] = {str(s): lift[s]["sib"] for s in lift}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--haar", required=True)
    p.add_argument("--flat", required=True)
    p.add_argument("--matryoshka", default=None, help="optional in-repo Matryoshka ckpt")
    p.add_argument("--activations-dir", required=True)
    p.add_argument("--clip", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--cluster-samples", type=int, default=4096)
    p.add_argument("--probe-levels", type=int, nargs="+", default=[4, 6, 8, 10, 13])
    p.add_argument("--probe-epochs", type=int, default=12)
    p.add_argument("--skip-probe", action="store_true")
    p.add_argument("--skip-ablation", action="store_true")
    p.add_argument("--sibling", action="store_true", help="add sibling ReLU correlation (label-free)")
    p.add_argument("--wordnet", default=None,
                   help="wordnet_wup.json from scripts/wordnet_similarity.py (adds the WordNet lift)")
    p.add_argument("--null-arms", action="store_true",
                   help="add flat_identity and haar_random (no ablation)")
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

    clip_path = Path(args.clip or Path(args.activations_dir) / "clip_text.pt")
    clip_emb = (torch.load(clip_path, map_location="cpu", weights_only=False)["emb"]
                if clip_path.exists() else None)
    wordnet = None
    if args.wordnet:
        with open(args.wordnet) as fh:
            wordnet = torch.tensor(json.load(fh)["sim"])
        if clip_emb is not None and wordnet.shape[0] != clip_emb.shape[0]:
            raise ValueError("WordNet matrix and CLIP classes differ in size")

    cluster = dict(features="activation", matching="greedy", n_samples=args.cluster_samples,
                   device=device, batch_size=args.batch_size, seed=args.seed)
    print("[paired_eval] clustering flat and HaarSAE dictionaries ...")
    arms_models = {
        "haar_fixed": haar,
        "flat_clustered": cluster_flat_sae(flat, val_store, **cluster)[0],
        "haar_clustered": cluster_flat_sae(haar, val_store, **cluster)[0],
    }
    if args.matryoshka:
        matr = TopKSAE.from_checkpoint(load_checkpoint(args.matryoshka), device)
        arms_models["matr_identity"] = matr
        arms_models["matr_clustered"] = cluster_flat_sae(matr, val_store, **cluster)[0]
    if args.null_arms:
        arms_models["flat_identity"] = flat
        arms_models["haar_random"] = permute_atoms(haar, random_permutation(haar, seed=args.seed))
    no_ablation = {"matr_identity", "matr_clustered", "flat_identity", "haar_random"}

    head = None
    if not args.skip_ablation:
        print("[paired_eval] fitting the frozen [CLS] classifier for the ablation ...")
        head = fit_linear_probe(tr_store, num_classes, device=device, epochs=args.probe_epochs,
                                batch_size=args.batch_size, seed=args.seed)

    res: dict = {"haar": args.haar, "flat": args.flat, "matryoshka": args.matryoshka, "arms": {}}
    if not args.skip_probe:
        res["probe_raw_cls"] = fit_and_eval_probe(
            tr_store, val_store, num_classes, raw_feature_fn(), device=device,
            epochs=args.probe_epochs, batch_size=args.batch_size, seed=args.seed)["val_acc"]

    for name, m in arms_models.items():
        print(f"[paired_eval] arm {name}")
        r: dict = {"fvu": compute_fvu(m, val_store, device=device, batch_size=args.batch_size)["fvu"]}
        if args.sibling:
            sib = sibling_correlation_by_lca(m, val_store, device=device, batch_size=args.batch_size,
                                             depths=[m.d - 1])
            r["sibling_relu_top"] = sib[m.d - 1]["relu"]
        if clip_emb is not None:
            r["clip"] = clip_block(m, val_store, clip_emb, device, args.batch_size, wordnet)
        if name not in no_ablation and not args.skip_ablation:
            r["ablation"] = subtree_ablation_selectivity(
                m, val_store, head, device=device, batch_size=args.batch_size,
                seed=args.seed, matched_controls=True)
        if not args.skip_probe and not name.startswith("matr"):
            r["probe"] = {code: {str(h): fit_and_eval_probe(
                tr_store, val_store, num_classes, sae_level_feature_fn(m, h, code=code),
                device=device, epochs=args.probe_epochs, batch_size=args.batch_size,
                seed=args.seed)["val_acc"] for h in args.probe_levels}
                for code in ("dense", "sparse")}
        res["arms"][name] = r
        print(json.dumps(r, indent=1, default=float)[:2000])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "paired_eval.json").write_text(json.dumps(res, indent=2, default=float))
    print(f"[paired_eval] wrote {out / 'paired_eval.json'}")


if __name__ == "__main__":
    main()
