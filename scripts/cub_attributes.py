#!/usr/bin/env python
"""CUB-200-2011 attributes with frozen ImageNet SAEs.

Species are split in half: nodes are SELECTED on species A and EVALUATED on the
disjoint species B, so a node must carry the attribute ("black wing"), not a species.

1. Few-shot attribute discovery. For each attribute, n positive and n negative
   A-images pick the best level-h node (largest standardised mean difference of the
   subtree sum of the sparse code z). On B that node is used as a detector:
     ap_n{n}.h    average precision on B (prevalence: ap_base)
     cov_n{n}.h   fraction of B positives on which the node is active at all
2. Residual-preserving erasure of the selected node (largest n, draw 0). Removing
   active atoms S edits x' = x - sum_{i in S} z_i d_i  (= x + D(z') - D(z)), so the
   rest of x and the reconstruction error are kept. Frozen multi-label attribute
   detectors (linear, raw x of A) score it on B positives where the node is active:
     er_target.h        drop of the target attribute logit
     er_other.h         mean |change| of the other attribute logits
     er_target_rand.h   same, removing random other active atoms matched on decoded
     er_other_rand.h    norm (ablation._matched_removal); capped samples excluded
     er_spec.h = er_target - er_target_rand   er_sel.h = er_target - er_other
     er_norm.h          ||removed||;   er_capped.h  capped fraction

Arms (identical clustering, fit label-free on A-images): haar_fixed, flat_clustered,
haar_clustered, haar_random. h=13 is single atoms (tree-independent).
Caveat: CUB overlaps ImageNet in part (no duplicate check): "transfer to an
attribute task", not "unseen images".
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from haarsae import tree
from haarsae.cluster import cluster_flat_sae, permute_atoms, random_permutation
from haarsae.data import ActivationStore, load_split
from haarsae.metrics.ablation import _matched_removal
from haarsae.sae import TopKSAE
from haarsae.utils import get_device, load_checkpoint


def average_precision(score: torch.Tensor, label: torch.Tensor, g: torch.Generator) -> float:
    """AP with random tie-breaking (the sparse code has many exact zeros)."""
    shuf = torch.randperm(len(score), generator=g).to(score.device)
    order = shuf[torch.argsort(score[shuf], descending=True, stable=True)]
    lab = label[order].float()
    prec = lab.cumsum(0) / torch.arange(1, len(lab) + 1, device=lab.device)
    return float((prec * lab).sum() / lab.sum().clamp(min=1))


def select_node(F: torch.Tensor, sd: torch.Tensor, pos: torch.Tensor, neg: torch.Tensor) -> int:
    """Node with the largest standardised mean difference between shots."""
    return int(((F[pos].mean(0) - F[neg].mean(0)) / sd).argmax())


def load_cub(cub_dir: Path, image_root: Path, n_acts: int, certainty: int):
    """Species (N,) and attributes (N, 312) in the extractor's ImageFolder order."""
    from torchvision.datasets import ImageFolder

    ids = {l.split()[1]: int(l.split()[0]) for l in open(cub_dir / "images.txt")}
    order = [ids[os.path.relpath(p, image_root).replace(os.sep, "/")]
             for p, _ in ImageFolder(str(image_root)).samples]
    assert len(order) == n_acts, f"{len(order)} images vs {n_acts} activations"
    cls = {int(a): int(b) for a, b in (l.split() for l in open(cub_dir / "image_class_labels.txt"))}
    Y = torch.zeros(max(ids.values()) + 1, 312, dtype=torch.bool)
    # uncertain positives (certainty < threshold) count as negatives
    for l in open(next(cub_dir.rglob("image_attribute_labels.txt"))):
        img, att, present, cert = map(int, l.split()[:4])  # some lines carry extra fields
        Y[img, att - 1] = present == 1 and cert >= certainty
    order = torch.tensor(order)
    return torch.tensor([cls[int(i)] for i in order]), Y[order]


def fit_detectors(x: torch.Tensor, Y: torch.Tensor, steps: int, seed: int):
    torch.manual_seed(seed)
    W = torch.zeros(Y.shape[1], x.shape[1], device=x.device, requires_grad=True)
    b = torch.zeros(Y.shape[1], device=x.device, requires_grad=True)
    opt = torch.optim.AdamW([W, b], lr=1e-2)
    for _ in range(steps):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ W.t() + b, Y.float())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return W.detach(), b.detach()


@torch.no_grad()
def arm_metrics(model, x, Y, A, B, shots, levels, Wd, args) -> dict:
    out = model(x)
    z, idx = out.latents, out.topk_indices
    val = z.gather(1, idx)
    atoms = model.W_dec.t()  # (n_leaf, D)
    d, res = model.d, {}
    g = torch.Generator().manual_seed(args.seed)
    for h in levels:
        F = tree.aggregate_to_level(z, d, h, reduce="sum")
        sd = F[A].std(0) + 1e-6
        H, size = str(h), 1 << (d - h)
        for n, draws in shots.items():
            ap, cov = [], []
            for a, per_draw in draws.items():
                yb = Y[B, a]
                for pos, neg in per_draw:
                    j = select_node(F, sd, pos, neg)
                    ap.append(average_precision(F[B, j], yb, g))
                    cov.append(float((F[B, j][yb] > 0).float().mean()))
            res.setdefault(f"ap_n{n}", {})[H] = sum(ap) / len(ap)
            res.setdefault(f"cov_n{n}", {})[H] = sum(cov) / len(cov)
        # erasure with the node picked from the largest shot count, first draw
        er = {k: [] for k in ("target", "other", "target_rand", "other_rand", "norm", "capped")}
        for a, per_draw in shots[max(shots)].items():
            j = select_node(F, sd, *per_draw[0])
            rows = B[Y[B, a] & (F[B, j] > 0)]
            if len(rows) == 0:
                continue
            i, v = idx[rows], val[rows]
            dirs = atoms[i]                                        # (R, k, D)
            in_node = (i >= j * size) & (i < (j + 1) * size)
            r = ((v * in_node)[..., None] * dirs).sum(1)            # removed signal
            order = torch.argsort(torch.rand(v.shape, generator=g).to(v.device), dim=1)
            frac, capped = _matched_removal(v, dirs, ~in_node, order, r.norm(dim=1), by="norm")
            r_rand = ((frac * v)[..., None] * dirs).sum(1)
            keep = ~capped
            er["capped"].append(float(capped.float().mean()))
            if keep.sum() == 0:
                continue
            others = torch.arange(Wd.shape[0], device=x.device) != a
            for name, rr in (("", r), ("_rand", r_rand)):
                delta = rr[keep] @ Wd.t()                         # logit drop, linear in r
                er["target" + name].append(float(delta[:, a].mean()))
                er["other" + name].append(float(delta[:, others].abs().mean()))
            er["norm"].append(float(r[keep].norm(dim=1).mean()))
        m = {k: sum(v) / max(len(v), 1) for k, v in er.items()}
        m["spec"], m["sel"] = m["target"] - m["target_rand"], m["target"] - m["other"]
        for k, v in m.items():
            res.setdefault(f"er_{k}", {})[H] = v
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--haar", required=True)
    p.add_argument("--flat", required=True)
    p.add_argument("--activations-dir", required=True, help="dir with CUB val.pt")
    p.add_argument("--cub-dir", required=True, help="CUB_200_2011 (images.txt, attributes/)")
    p.add_argument("--image-root", required=True, help="ImageFolder root used for extraction")
    p.add_argument("--levels", type=int, nargs="+", default=[13, 12, 11, 10, 8])
    p.add_argument("--shots", type=int, nargs="+", default=[5, 20, 50])
    p.add_argument("--draws", type=int, default=5)
    p.add_argument("--min-pos", type=int, default=100, help="positives needed in each half")
    p.add_argument("--certainty", type=int, default=3, help="min certainty of a positive (1-4)")
    p.add_argument("--detector-steps", type=int, default=500)
    p.add_argument("--cluster-samples", type=int, default=4096)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0, help="species split + shots (keep fixed across SAE seeds)")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    device = get_device(args.device)
    haar_ckpt = load_checkpoint(args.haar)
    haar = TopKSAE.from_checkpoint(haar_ckpt, device)
    flat = TopKSAE.from_checkpoint(load_checkpoint(args.flat), device)
    scale = haar_ckpt.get("norm_scale", 1.0) if haar_ckpt["config"]["data"]["normalize_norm"] else None
    acts, _ = load_split(args.activations_dir, "val")
    species, Y = load_cub(Path(args.cub_dir), Path(args.image_root), len(acts), args.certainty)
    x = ActivationStore(acts, scale=scale).acts.to(device)  # ImageNet scale, never refit on CUB

    g = torch.Generator().manual_seed(args.seed)
    sp = species.unique()
    sp_A = sp[torch.randperm(len(sp), generator=g)[: len(sp) // 2]]
    inA = torch.isin(species, sp_A)
    A, B = inA.nonzero().squeeze(1), (~inA).nonzero().squeeze(1)
    keep = ((Y[A].sum(0) >= args.min_pos) & (Y[B].sum(0) >= args.min_pos)
            & ((~Y[A]).sum(0) >= max(args.shots))).nonzero().squeeze(1)
    Y = Y[:, keep]
    print(f"[cub] {len(acts)} images, A {len(A)} / B {len(B)}, {len(keep)} attributes")
    # shots shared by every arm and level (paired comparison)
    shots = {n: {a: [(A[Y[A, a]][torch.randperm(int(Y[A, a].sum()), generator=g)[:n]],
                      A[~Y[A, a]][torch.randperm(int((~Y[A, a]).sum()), generator=g)[:n]])
                     for _ in range(args.draws)] for a in range(Y.shape[1])}
             for n in args.shots}
    Wd, bd = fit_detectors(x[A], Y[A].to(device), args.detector_steps, args.seed)
    gd = torch.Generator().manual_seed(args.seed)
    det_ap = [average_precision(x[B] @ Wd[a] + bd[a], Y[B, a].to(device), gd) for a in range(Y.shape[1])]
    Y, A, B = Y.to(device), A.to(device), B.to(device)
    shots = {n: {a: [(p.to(device), q.to(device)) for p, q in v] for a, v in d.items()}
             for n, d in shots.items()}

    store_A = ActivationStore(x[A])  # already scaled
    cluster = dict(features="activation", matching="greedy", n_samples=args.cluster_samples,
                   device=device, batch_size=4096, seed=args.seed)
    arms = {
        "haar_fixed": haar,
        "flat_clustered": cluster_flat_sae(flat, store_A, **cluster)[0],
        "haar_clustered": cluster_flat_sae(haar, store_A, **cluster)[0],
        "haar_random": permute_atoms(haar, random_permutation(haar, seed=args.seed)),
    }
    base = float(Y[B].float().mean(0).mean())
    res: dict = {"haar": args.haar, "flat": args.flat, "attributes": keep.tolist(),
                 "detector_ap_B": sum(det_ap) / len(det_ap), "ap_base": base, "arms": {}}
    print(f"[cub] detector AP on B {res['detector_ap_B']:.3f}, prevalence {base:.3f}")
    for name, m in arms.items():
        print(f"[cub] arm {name}")
        res["arms"][name] = {"cub": arm_metrics(m, x, Y, A, B, shots, args.levels, Wd, args)}
        print(json.dumps(res["arms"][name], indent=1))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cub_attributes.json").write_text(json.dumps(res, indent=2))
    print(f"[cub] wrote {out / 'cub_attributes.json'}")


if __name__ == "__main__":
    main()
