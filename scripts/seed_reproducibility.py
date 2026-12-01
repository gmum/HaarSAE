#!/usr/bin/env python
"""Cross-seed reproducibility of tree nodes.

Atoms of SAEs trained with different seeds are largely unshared (Paulo & Belrose
2025); is a level-h subtree a more reproducible unit of analysis? For every pair
of seeds of the same arm, node activations (subtree sums of the sparse code z on
a fixed ImageNet val subset) are correlated across the two models and matched by
mutual nearest neighbour:
  best.h     mean best-match correlation (both directions averaged)
  shared.h   fraction of nodes whose mutual best match has r >= --threshold
Arms (per seed): haar_fixed; haar_random (random tree); flat_clustered and
haar_clustered with the tree fit on a TRAIN subset (fixed before evaluation).
h = 13 is single atoms. Reports means over the C(n,2) seed pairs with 95% t-CIs and
paired arm differences (pairs share seeds, so the CIs are optimistic).
Writes seed_reproducibility.json and .md.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import torch

from haarsae import tree
from haarsae.cluster import cluster_flat_sae, permute_atoms, random_permutation
from haarsae.data import ActivationStore, load_split
from haarsae.sae import TopKSAE
from haarsae.utils import get_device, load_checkpoint

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def standardise(F: torch.Tensor) -> torch.Tensor:
    """Centred, unit-norm columns; dead (constant) nodes become zero columns."""
    F = F - F.mean(0)
    n = F.norm(dim=0)
    return F / torch.where(n > 0, n, torch.ones_like(n))


@torch.no_grad()
def match(Fa: torch.Tensor, Fb: torch.Tensor, threshold: float) -> tuple[float, float]:
    """(mean best-match r, mutual-NN shared fraction) between two node sets."""
    # mutual nearest neighbour, not Hungarian (no scipy dependency)
    C = standardise(Fa).t() @ standardise(Fb)  # (Ma, Mb) Pearson r
    ra, ia = C.max(1)
    rb, ib = C.max(0)
    best = 0.5 * (float(ra.mean()) + float(rb.mean()))
    mutual = ib[ia] == torch.arange(len(ia), device=C.device)
    return best, float((mutual & (ra >= threshold)).float().mean())


def ci(v: list[float]) -> tuple[float, float]:
    m = sum(v) / len(v)
    if len(v) < 2:
        return m, float("nan")
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))
    return m, T95.get(len(v) - 1, 1.96) * sd / math.sqrt(len(v))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--haar", nargs="+", required=True, help="HaarSAE checkpoints, one per seed")
    p.add_argument("--flat", nargs="+", required=True, help="flat SAE checkpoints, one per seed")
    p.add_argument("--activations-dir", required=True)
    p.add_argument("--levels", type=int, nargs="+", default=[13, 12, 11, 10, 8])
    p.add_argument("--n-val", type=int, default=10_000, help="fixed val subset for node activations")
    p.add_argument("--threshold", type=float, default=0.7)
    p.add_argument("--cluster-samples", type=int, default=4096)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    device = get_device(args.device)
    ck0 = load_checkpoint(args.haar[0])
    scale = ck0.get("norm_scale", 1.0) if ck0["config"]["data"]["normalize_norm"] else None
    tr_acts, _ = load_split(args.activations_dir, "train")
    va_acts, _ = load_split(args.activations_dir, "val")
    g = torch.Generator().manual_seed(args.seed)
    x = ActivationStore(va_acts[torch.randperm(len(va_acts), generator=g)[:args.n_val]], scale=scale).acts.to(device)
    cl_store = ActivationStore(tr_acts[torch.randperm(len(tr_acts), generator=g)[:args.cluster_samples]],
                               scale=scale)
    cluster = dict(features="activation", matching="greedy", n_samples=args.cluster_samples,
                   device=device, batch_size=4096, seed=args.seed)

    codes: dict[str, list[torch.Tensor]] = {}
    for i, (hp, fp) in enumerate(zip(args.haar, args.flat)):
        haar = TopKSAE.from_checkpoint(load_checkpoint(hp), device)
        flat = TopKSAE.from_checkpoint(load_checkpoint(fp), device)
        arms = {
            "haar_fixed": haar,
            "flat_clustered": cluster_flat_sae(flat, cl_store, **cluster)[0],
            "haar_clustered": cluster_flat_sae(haar, cl_store, **cluster)[0],
            "haar_random": permute_atoms(haar, random_permutation(haar, seed=args.seed + i)),
        }
        with torch.no_grad():
            for name, m in arms.items():
                codes.setdefault(name, []).append(m(x).latents)
        print(f"[repro] seed {i}: {hp} / {fp}")

    d = int(math.log2(codes["haar_fixed"][0].shape[1]))
    pairs = list(itertools.combinations(range(len(args.haar)), 2))
    per: dict = {}  # arm -> metric.h -> [value per pair]
    for name, zs in codes.items():
        for h in args.levels:
            for a, b in pairs:
                Fa = tree.aggregate_to_level(zs[a], d, h, reduce="sum")
                Fb = tree.aggregate_to_level(zs[b], d, h, reduce="sum")
                best, shared = match(Fa, Fb, args.threshold)
                per.setdefault(name, {}).setdefault(f"best.{h}", []).append(best)
                per[name].setdefault(f"shared.{h}", []).append(shared)
            print(f"[repro] {name} h={h}: best {ci(per[name][f'best.{h}'])[0]:.3f}, "
                  f"shared {ci(per[name][f'shared.{h}'])[0]:.3f}")

    keys = list(per["haar_fixed"])
    L = [f"# Cross-seed node reproducibility ({len(args.haar)} seeds, {len(pairs)} pairs, "
         f"r >= {args.threshold})\n", "| metric | " + " | ".join(f"`{a}`" for a in per) + " |",
         "|---|" + "---|" * len(per)]
    for k in keys:
        L.append(f"| {k} | " + " | ".join("%.3f +/-%.3f" % ci(per[a][k]) for a in per) + " |")
    diffs = {}
    for a, b in (("haar_fixed", "flat_clustered"), ("haar_clustered", "flat_clustered"),
                 ("haar_fixed", "haar_random")):
        L += [f"\n## Paired: `{a}` minus `{b}` (per seed pair; pairs share seeds)\n",
              "| metric | delta | CI excludes 0 |", "|---|---|---|"]
        for k in keys:
            m, c = ci([u - v for u, v in zip(per[a][k], per[b][k])])
            diffs[f"{a}-{b}.{k}"] = [m, c]
            L.append(f"| {k} | {m:+.3f} +/-{c:.3f} | {'yes' if abs(m) > c else 'no'} |")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "seed_reproducibility.json").write_text(json.dumps({"per_pair": per, "diffs": diffs}, indent=2))
    (out / "seed_reproducibility.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
