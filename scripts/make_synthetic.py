#!/usr/bin/env python
"""Generate synthetic cached activations with *planted* hierarchical structure.

This lets the entire pipeline (train -> evaluate, including the §4.2 sibling
correlation and §4.3 CLIP-lift metrics) run end-to-end on CPU in seconds,
without ImageNet. It is NOT a reproduction of the paper's data -- it only
exercises the code paths and provides a sanity signal (planted siblings should
end up more correlated than random pairs).

Generative model: leaves are grouped into ``2**L`` subtrees; each subtree has a
shared random direction in R^D, and each leaf atom is that direction plus small
per-leaf noise (so siblings are genuinely correlated directions). Each sample
picks a "concept" subtree, activates mostly leaves from it, and is labelled by
that subtree -- so classes align with subtrees, mirroring the paper's setting.

Outputs under ``--out``: ``train.pt``, ``val.pt`` (each {"acts", "labels"}) and
``clip_text.pt`` ({"emb": (num_classes, 512), "names": [...]}) -- a random stand
-in for real CLIP embeddings so the §4.3 metric is runnable offline.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F


def build_dictionary(n_leaf: int, D: int, n_groups: int, gen: torch.Generator) -> torch.Tensor:
    group_dir = torch.randn(n_groups, D, generator=gen)
    leaves_per_group = n_leaf // n_groups
    base = group_dir.repeat_interleave(leaves_per_group, dim=0)  # (n_leaf, D)
    atoms = base + 0.3 * torch.randn(n_leaf, D, generator=gen)
    return F.normalize(atoms, dim=1)


def sample_split(
    n: int, atoms: torch.Tensor, n_groups: int, k: int, noise: float, gen: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    n_leaf, D = atoms.shape
    leaves_per_group = n_leaf // n_groups
    labels = torch.randint(0, n_groups, (n,), generator=gen)
    acts = torch.empty(n, D)
    for i in range(n):
        c = int(labels[i])
        lo = c * leaves_per_group
        # mostly in-group leaves, a couple random for realism
        n_in = max(1, k - 1)
        in_group = lo + torch.randint(0, leaves_per_group, (n_in,), generator=gen)
        rand = torch.randint(0, n_leaf, (k - n_in,), generator=gen)
        idx = torch.cat([in_group, rand])
        codes = torch.rand(idx.shape[0], generator=gen) + 0.5  # positive
        v = (codes.unsqueeze(1) * atoms[idx]).sum(0)
        v = v + noise * torch.randn(D, generator=gen)
        acts[i] = v
    return acts, labels


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="data/synth")
    p.add_argument("--d", type=int, default=6, help="tree depth (n_leaf=2**d)")
    p.add_argument("--input-dim", type=int, default=32)
    p.add_argument("--n-train", type=int, default=4096)
    p.add_argument("--n-val", type=int, default=1024)
    p.add_argument("--k", type=int, default=4, help="active leaves per sample")
    p.add_argument("--group-level", type=int, default=None,
                   help="levels-from-leaf at which concepts live (default d-2)")
    p.add_argument("--noise", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    gen = torch.Generator().manual_seed(args.seed)
    n_leaf = 1 << args.d
    group_level = args.group_level if args.group_level is not None else max(1, args.d - 2)
    n_groups = 1 << (args.d - group_level)  # number of concept subtrees
    n_groups = max(2, min(n_groups, n_leaf))

    atoms = build_dictionary(n_leaf, args.input_dim, n_groups, gen)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for split, n in (("train", args.n_train), ("val", args.n_val)):
        acts, labels = sample_split(n, atoms, n_groups, args.k, args.noise, gen)
        torch.save({"acts": acts, "labels": labels}, out / f"{split}.pt")
        print(f"[synth] {split}: acts {tuple(acts.shape)}, {n_groups} classes -> {out / f'{split}.pt'}")

    # Random stand-in CLIP text embeddings, one per class.
    clip = F.normalize(torch.randn(n_groups, 512, generator=gen), dim=1)
    names = [f"synthetic_class_{c}" for c in range(n_groups)]
    torch.save({"emb": clip, "names": names}, out / "clip_text.pt")
    print(f"[synth] clip_text: {tuple(clip.shape)} -> {out / 'clip_text.pt'}")


if __name__ == "__main__":
    main()
