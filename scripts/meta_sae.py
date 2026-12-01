#!/usr/bin/env python
"""Meta-SAE families on the decoder vs the tree.

A small top-k "meta-SAE" (Leask et al. 2025) is trained on the 8192 unit decoder
directions of each dictionary; each meta-latent's support (the atoms that use it)
is a decoder family found without looking at images. Is a family concentrated in
one subtree? For each arm (a placement of the same atoms on the tree):
  meta.near.K   share of support pairs within a 4-atom subtree (lift distance <= 2)
  meta.sib.K    share of support pairs that are siblings (distance 1)
  meta.dist.K   mean lift distance of support pairs (13 = opposite halves)
  meta.fvu.K    meta-SAE FVU on the decoder (a dictionary property; same for all
                placements of one dictionary)
K is the meta-SAE k. Arms: haar_fixed, haar_random, flat_clustered / haar_clustered
(activation clustering on ImageNet TRAIN, frozen) and flat_clustered_decoder (flat
SAE clustered on decoder cosine: the control fit to the same signal, an upper bound).
Writes meta_sae.json in the {"arms": ...} layout for aggregate_seeds.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from haarsae.cluster import cluster_flat_sae, random_permutation
from haarsae.data import ActivationStore, load_split
from haarsae.sae import TopKSAE
from haarsae.utils import get_device, load_checkpoint


def train_meta(dirs: torch.Tensor, log2_latents: int, k: int, steps: int, seed: int) -> tuple[torch.Tensor, float]:
    """(support mask (n_atoms, n_meta), FVU) of a top-k meta-SAE fit full-batch on dirs."""
    torch.manual_seed(seed)
    m = TopKSAE(d=log2_latents, k=k, input_dim=dirs.shape[1]).to(dirs.device)
    m.init_b_pre(dirs.mean(0))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for _ in range(steps):
        loss = ((m(dirs).recon - dirs) ** 2).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            m.W_dec.copy_(F.normalize(m.W_dec, dim=0))
    with torch.no_grad():
        out = m(dirs)
        fvu = float(((out.recon - dirs) ** 2).sum() / ((dirs - dirs.mean(0)) ** 2).sum())
    return out.latents > 0, fvu


def family_stats(support: torch.Tensor, pos: torch.Tensor, cap: int, seed: int) -> dict[str, float]:
    """Pair statistics of each meta-latent's support at tree positions pos (atom -> leaf)."""
    g = torch.Generator().manual_seed(seed)
    near, sib, dist = [], [], []
    for j in range(support.shape[1]):
        atoms = support[:, j].nonzero().squeeze(1).cpu()
        if len(atoms) < 2:
            continue
        if len(atoms) > cap:  # subsample huge families, exact pairs below cap
            atoms = atoms[torch.randperm(len(atoms), generator=g)[:cap]]
        p = pos[atoms]
        x = p[:, None] ^ p[None, :]
        iu = torch.triu_indices(len(p), len(p), 1)
        s = torch.floor(torch.log2(x[iu[0], iu[1]].double())).long() + 1  # lift distance
        near.append(float((s <= 2).double().mean()))
        sib.append(float((s == 1).double().mean()))
        dist.append(float(s.double().mean()))
    return {"near": sum(near) / len(near), "sib": sum(sib) / len(sib), "dist": sum(dist) / len(dist)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--haar", required=True)
    p.add_argument("--flat", required=True)
    p.add_argument("--activations-dir", required=True, help="ImageNet train.pt for the activation clustering")
    p.add_argument("--log2-latents", type=int, default=9, help="512 meta-latents (~1/16 of the atoms)")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--cap", type=int, default=512)
    p.add_argument("--cluster-samples", type=int, default=4096)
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
    g = torch.Generator().manual_seed(args.seed)
    tr = ActivationStore(tr_acts[torch.randperm(len(tr_acts), generator=g)[:args.cluster_samples]], scale=scale)
    cluster = dict(matching="greedy", n_samples=args.cluster_samples, device=device, seed=args.seed)

    # perm[new leaf] = old atom, so an atom's leaf position is argsort(perm)
    ident = torch.arange(haar.n_leaf)
    perms = {
        "haar_fixed": ("haar", ident),
        "flat_clustered": ("flat", cluster_flat_sae(flat, tr, features="activation", **cluster)[1]),
        "haar_clustered": ("haar", cluster_flat_sae(haar, tr, features="activation", **cluster)[1]),
        "haar_random": ("haar", random_permutation(haar, seed=args.seed)),
        "flat_clustered_decoder": ("flat", cluster_flat_sae(flat, tr, features="decoder", **cluster)[1]),
    }
    meta = {}
    for name, m in (("haar", haar), ("flat", flat)):
        dirs = F.normalize(m.W_dec.detach().t(), dim=1)
        meta[name] = train_meta(dirs, args.log2_latents, args.k, args.steps, args.seed)
        sizes = meta[name][0].sum(0)
        print(f"[meta] {name}: FVU {meta[name][1]:.3f}, live meta-latents {int((sizes > 0).sum())}, "
              f"median family {int(sizes[sizes > 0].median())}")
    K = str(args.k)
    res: dict = {"haar": args.haar, "flat": args.flat, "arms": {}}
    for name, (dic, perm) in perms.items():
        support, fvu = meta[dic]
        st = family_stats(support, torch.argsort(perm.cpu()), args.cap, args.seed)
        st["fvu"] = fvu
        print(f"[meta] {name}: " + ", ".join(f"{k} {v:.4f}" for k, v in st.items()))
        res["arms"][name] = {"meta": {k: {K: v} for k, v in st.items()}}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta_sae.json").write_text(json.dumps(res, indent=2))
    print(f"[meta] wrote {out / 'meta_sae.json'}")


if __name__ == "__main__":
    main()
