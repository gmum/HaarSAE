#!/usr/bin/env python
"""The decisive control: flat SAE + post-hoc clustering vs HaarSAE's fixed tree.

We take the trained HaarSAE and the lambda=0 *flat* SAE (the
control trained with no Haar loss), discover a balanced binary tree on the flat
SAE by clustering its atoms on activation correlation (``haarsae/cluster.py``),
relabel the flat SAE's atoms into that tree, and run the *entire* downstream
battery (§4.1 FVU, §4.2 sibling correlation, §4.3 CLIP lift, §4.5 stability and
causal ablation) on every arm:

  haar_fixed       HaarSAE on its own fixed tree           (the paper's result)
  flat_clustered   flat SAE reordered by clustering        (** the control **)
  flat_identity    flat SAE on the canonical tree          (lambda=0 baseline)
  haar_random      HaarSAE with a random leaf permutation  (destroy-the-tree null)
  haar_clustered   HaarSAE reclustered on itself           (sanity: recovers it)

Reading the result:
  * raw sibling correlation is *biased toward* flat_clustered (clustering picks
    the most correlated pairs as siblings) -- if HaarSAE does not clearly beat it
    on the *non-optimised* tests (CLIP lift, stability, causal selectivity), the
    "structure for free" claim is largely a relabelling of structure a flat SAE
    already contains;
  * if haar_fixed beats flat_clustered on those tests, HaarSAE's training creates
    structure a flat SAE does not have, and the claim is strengthened.

Examples:
    python scripts/decisive_control.py \
        --haar runs/haarsae_reverse/last.pt --flat runs/flat_baseline/last.pt \
        --activations-dir data/synth                       # CPU smoke
    python scripts/decisive_control.py \
        --haar runs/haarsae_reverse/last.pt --flat runs/flat_baseline/last.pt \
        --activations-dir $ACT_DIR --clip $ACT_DIR/clip_text.pt --device cuda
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
    sibling_correlation_by_lca,
    compute_class_means,
    clip_semantic_lift,
    stability_by_level,
    fit_linear_probe,
    subtree_ablation_selectivity,
)


def run_battery(
    model: TopKSAE,
    val_store: ActivationStore,
    *,
    clip_emb: torch.Tensor | None,
    probe: tuple[torch.Tensor, torch.Tensor] | None,
    device,
    batch_size: int,
) -> dict:
    """Run every tree-dependent downstream test on one arm."""
    d = model.d
    res: dict = {}

    res["fvu"] = compute_fvu(model, val_store, device=device, batch_size=batch_size)["fvu"]

    top_depths = list(range(d - 1, max(d - 5, -1), -1))
    sib = sibling_correlation_by_lca(
        model, val_store, device=device, batch_size=batch_size, depths=top_depths
    )
    res["sibling_corr"] = {str(h): sib[h] for h in top_depths}
    res["sibling_relu_top"] = sib[d - 1]["relu"]

    if clip_emb is not None and val_store.labels is not None:
        M_relu, M_signed = compute_class_means(
            model, val_store, clip_emb.shape[0], device=device, batch_size=batch_size
        )
        lift = clip_semantic_lift(M_relu, M_signed, clip_emb, d, center=True)
        lift_raw = clip_semantic_lift(M_relu, M_signed, clip_emb, d, center=False)
        res["clip_lift_centered"] = {str(h): lift[h] for h in lift}
        res["clip_relu_lift_leaf"] = lift[0]["relu_lift"]       # centered (headline)
        res["clip_relu_lift_leaf_raw"] = lift_raw[0]["relu_lift"]  # uncentered (robustness)

    if val_store.labels is not None:
        stab = stability_by_level(model, val_store, device=device, batch_size=batch_size)
        res["stability"] = {str(h): stab[h] for h in stab}

    if probe is not None and val_store.labels is not None:
        abl = subtree_ablation_selectivity(
            model, val_store, probe, device=device, batch_size=batch_size
        )
        res["ablation"] = abl

    return res


def fmt_cell(x, sign=False, prec=3):
    if x is None:
        return "-"
    return f"{x:+.{prec}f}" if sign else f"{x:.{prec}f}"


def comparison_markdown(arms: dict, d: int) -> str:
    """A side-by-side markdown comparison of the arms on every test."""
    order = [a for a in
             ["haar_fixed", "flat_clustered", "flat_identity", "haar_random", "haar_clustered"]
             if a in arms]
    L = ["# Decisive control: flat SAE + post-hoc clustering vs HaarSAE\n",
         "Arms: `haar_fixed` (paper), `flat_clustered` (**the control**), "
         "`flat_identity` (lambda=0 baseline), `haar_random` (destroy-tree null), "
         "`haar_clustered` (sanity).\n"]

    def row(label, fn):
        return "| " + label + " | " + " | ".join(fn(arms[a]) for a in order) + " |"

    head = "| metric | " + " | ".join(f"`{a}`" for a in order) + " |"
    sep = "| --- " * (len(order) + 1) + "|"

    # §4.1 / §4.2 / §4.3 headline cells
    L += ["## Headline structural cells\n", head, sep,
          row("FVU (§4.1, lower=better)", lambda r: fmt_cell(r.get("fvu"))),
          row(f"sibling ReLU corr @ LCA {d-1} (§4.2)",
              lambda r: fmt_cell(r.get("sibling_relu_top"), sign=True)),
          row("CLIP ReLU lift @ leaf (§4.3, centered)",
              lambda r: fmt_cell(r.get("clip_relu_lift_leaf"), sign=True))]

    # §4.5 stability (Jaccard at a coarse level if present)
    any_stab = next((arms[a]["stability"] for a in order if "stability" in arms[a]), None)
    if any_stab is not None:
        levels = sorted((int(h) for h in any_stab), reverse=True)
        L += ["\n## §4.5 Stability -- raw Jaccard of top-32 subtree sets (same-class pairs)\n",
              "NOTE: raw Jaccard rises with coarsening for ANY tree (see the lift table "
              "below for the artifact-free signal).\n", head, sep]
        for h in levels:
            L.append(row(f"Jaccard @ level h={h} ({1 << h} subtrees)",
                         lambda r, h=h: fmt_cell(
                             r.get("stability", {}).get(str(h), {}).get("jaccard"))))
        L += ["\n## §4.5 Stability -- Jaccard LIFT (same-class minus cross-class)\n",
              "Coarsening cancels in the lift; >0 means genuine class-specific "
              "neighbourhood structure. This is the artifact-free version.\n", head, sep]
        for h in levels:
            L.append(row(f"Jaccard lift @ level h={h} ({1 << h} subtrees)",
                         lambda r, h=h: fmt_cell(
                             r.get("stability", {}).get(str(h), {}).get("jaccard_lift"),
                             sign=True)))

    # §4.5 causal ablation ratio
    any_abl = next((arms[a]["ablation"] for a in order if "ablation" in arms[a]), None)
    if any_abl is not None:
        hs = sorted(int(h) for h in any_abl["levels"])
        L += ["\n## §4.5 Causal ablation -- drop_subtree / drop_random ratio "
              "(higher = removing the subtree hurts more than random)\n", head, sep]
        for h in hs:
            L.append(row(f"ratio @ level h={h} (sub size {1 << (d - h)})",
                         lambda r, h=h: fmt_cell(
                             r.get("ablation", {}).get("levels", {}).get(h, {}).get("ratio"),
                             prec=2) + "x"
                         if r.get("ablation") else "-"))
        L.append(row("acc clean recon",
                     lambda r: fmt_cell(r.get("ablation", {}).get("acc_clean_recon"))
                     if r.get("ablation") else "-"))

    L += ["\n## How to read it\n",
          "- `flat_clustered` is *expected* to match or beat `haar_fixed` on **raw "
          "sibling correlation** (the clustering optimises exactly that). That alone "
          "does not vindicate HaarSAE.\n",
          "- The decisive comparison is `haar_fixed` vs `flat_clustered` on the "
          "**non-optimised** tests: CLIP semantic lift, stability Jaccard, and the "
          "causal ablation ratio. If they are close, the Haar tree mostly *relabels* "
          "structure a flat SAE already contains. If `haar_fixed` is clearly higher, "
          "HaarSAE's training creates structure clustering cannot recover.\n",
          "- `haar_random` should collapse to the noise floor (sanity: the metrics "
          "read the tree). `flat_identity` is the paper's lambda=0 control. "
          "`haar_clustered` should stay near `haar_fixed` (clustering recovers a tree "
          "that is really there).\n"]
    return "\n".join(L)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--haar", required=True, help="HaarSAE (reverse-anneal) checkpoint")
    p.add_argument("--flat", required=True, help="flat lambda=0 SAE checkpoint")
    p.add_argument("--activations-dir", required=True)
    p.add_argument("--clip", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--cluster-samples", type=int, default=4096,
                   help="# val images used to build atom profiles for clustering")
    p.add_argument("--cluster-features", default="activation",
                   choices=["activation", "decoder"],
                   help="clustering feature: activation profiles or decoder directions")
    p.add_argument("--cluster-matching", default="greedy",
                   choices=["greedy", "sorted"],
                   help="per-level matching: row-greedy (default) or stronger sorted-edge")
    p.add_argument("--probe-epochs", type=int, default=12)
    p.add_argument("--no-ablation", action="store_true",
                   help="skip the causal-ablation test (skips fitting the probe)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="output dir (default: alongside --haar)")
    args = p.parse_args()

    device = get_device(args.device)
    haar_ckpt = load_checkpoint(args.haar)
    flat_ckpt = load_checkpoint(args.flat)
    haar = TopKSAE.from_checkpoint(haar_ckpt, device)
    flat = TopKSAE.from_checkpoint(flat_ckpt, device)
    d = haar.d
    if flat.d != d or flat.n_leaf != haar.n_leaf:
        raise SystemExit("HaarSAE and flat SAE must have the same dictionary size")

    scale = haar_ckpt.get("norm_scale", 1.0)
    normalize = haar_ckpt["config"]["data"]["normalize_norm"]
    if abs(flat_ckpt.get("norm_scale", 1.0) - scale) > 1e-6:
        print("[warn] HaarSAE and flat SAE were trained with different norm scales; "
              "using the HaarSAE scale for the shared val store.")

    val_acts, val_labels = load_split(args.activations_dir, "val")
    val_store = ActivationStore(val_acts, val_labels, scale=scale if normalize else None)

    clip_emb = None
    if args.clip or (Path(args.activations_dir) / "clip_text.pt").exists():
        clip_path = args.clip or str(Path(args.activations_dir) / "clip_text.pt")
        if Path(clip_path).exists():
            clip_emb = torch.load(clip_path, map_location="cpu", weights_only=False)["emb"]

    # --- the control: cluster the FLAT SAE, relabel its atoms ----------------
    print("[control] clustering the flat (lambda=0) SAE on activation correlation ...")
    flat_clustered, perm = cluster_flat_sae(
        flat, val_store, features=args.cluster_features, matching=args.cluster_matching,
        n_samples=args.cluster_samples, device=device, batch_size=args.batch_size,
        seed=args.seed,
    )
    # nulls / sanities
    haar_random = permute_atoms(haar, random_permutation(haar, seed=args.seed))
    haar_clustered, _ = cluster_flat_sae(
        haar, val_store, features=args.cluster_features, matching=args.cluster_matching,
        n_samples=args.cluster_samples, device=device, batch_size=args.batch_size,
        seed=args.seed,
    )

    # --- probe (model-independent: fit once on raw train activations) --------
    probe = None
    if not args.no_ablation and val_labels is not None:
        tr_acts, tr_labels = load_split(args.activations_dir, "train")
        tr_store = ActivationStore(tr_acts, tr_labels, scale=scale if normalize else None)
        num_classes = int(torch.cat([tr_labels, val_labels]).max().item()) + 1
        print(f"[control] fitting linear probe ({num_classes} classes, "
              f"{args.probe_epochs} epochs) ...")
        probe = fit_linear_probe(
            tr_store, num_classes, device=device, epochs=args.probe_epochs,
            batch_size=args.batch_size, seed=args.seed,
        )

    arms_models = {
        "haar_fixed": haar,
        "flat_clustered": flat_clustered,
        "flat_identity": flat,
        "haar_random": haar_random,
        "haar_clustered": haar_clustered,
    }
    arms = {}
    for name, m in arms_models.items():
        print(f"[control] running battery on arm: {name}")
        arms[name] = run_battery(
            m, val_store, clip_emb=clip_emb, probe=probe,
            device=device, batch_size=args.batch_size,
        )

    out_dir = Path(args.out) if args.out else Path(args.haar).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "decisive_control.json").write_text(json.dumps(
        {"haar": args.haar, "flat": args.flat, "arms": arms,
         "perm_sample": perm[:16].tolist()}, indent=2))
    md = comparison_markdown(arms, d)
    (out_dir / "decisive_control.md").write_text(md + "\n")

    print("\n" + md)
    print(f"\n[control] wrote {out_dir/'decisive_control.json'} and "
          f"{out_dir/'decisive_control.md'}")


if __name__ == "__main__":
    main()
