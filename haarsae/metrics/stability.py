"""Same-class stability of the active set, by tree level (§4.5).

The paper's stability claim: two images of the same ImageNet class share only
~9% of their top-32 *leaves* but ~70% of their depth-4 *subtrees*. The flat-atom
view is unstable across instances; the neighbourhood is what repeats. We measure,
per class, over up to ``max_pairs`` pairs of evaluation images:

  * **top-1 match** -- fraction of pairs whose top-1 active leaf maps to the same
    level-``h`` subtree;
  * **lift vs chance** -- top-1 match divided by the uniform chance ``1/2**h``
    (the paper's "2259x" at the leaves is ``0.276 * 8192``);
  * **Jaccard** -- mean Jaccard overlap of the two top-32 active sets after
    projecting each active leaf to its level-``h`` subtree id.

Levels ``h`` are counted root-at-0 (so ``h=d`` are the leaves, ``2**h``
subtrees), matching ``tree.leaf_to_subtree_id`` and the paper's §4.5 table.

**Coarsening-artifact correction.** Raw same-class Jaccard rises monotonically as
the tree is coarsened simply because fewer subtrees means more overlap by chance
-- the decisive-control run showed an *arbitrary* tree (``flat_identity`` /
``haar_random``) reaches ~0.79 at h=4, matching or beating the trained tree. So a
high coarse-level Jaccard is not evidence of structure. We therefore also measure
a **cross-class** baseline (pairs of images from *different* classes) at every
level: coarsening inflates same-class and cross-class overlap equally, so their
difference ``jaccard_lift = jaccard_sameclass - jaccard_crossclass`` cancels the
artifact and isolates genuinely class-specific neighbourhood structure. This is
intrinsic to one model+tree (no cross-arm information needed).

This metric is tree-assignment dependent, so it is one of the downstream tests
run against the post-hoc-clustering control (``haarsae/cluster.py``).
"""

from __future__ import annotations

import torch

from ..data import ActivationStore
from ..sae import TopKSAE
from .. import tree


@torch.no_grad()
def _topk_indices(
    model: TopKSAE,
    store: ActivationStore,
    device: torch.device | str,
    batch_size: int,
) -> torch.Tensor:
    """Top-k active leaf indices for every image, shape ``(N, k)`` (CPU long).

    The top-1 leaf is column 0 (``torch.topk`` returns sorted-descending).
    """
    chunks = []
    for batch in store.iter_batches(batch_size, shuffle=False, device=device):
        _, t = model.encode_preacts(batch)
        _, idx = torch.topk(t, model.k, dim=-1)  # (b, k), sorted desc
        chunks.append(idx.cpu())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def stability_by_level(
    model: TopKSAE,
    store: ActivationStore,
    *,
    levels: list[int] | None = None,
    max_pairs_per_class: int = 300,
    device: torch.device | str = "cpu",
    batch_size: int = 4096,
    seed: int = 0,
) -> dict[int, dict[str, float]]:
    """Same-class top-1 match, chance lift, and Jaccard (with cross-class
    baseline) by level ``h``.

    Returns ``{h: {"n_subtrees", "top1_match", "lift", "jaccard",
    "jaccard_crossclass", "jaccard_lift", "n_pairs"}}``. ``levels`` defaults to a
    spread from leaves to near-root.
    """
    if store.labels is None:
        raise ValueError("stability metric needs labels in the activation cache")
    d = model.d
    if levels is None:
        levels = [d, d - 2, d - 4, d - 6, 5, 4, 3, 2]
        levels = sorted({h for h in levels if 1 <= h <= d}, reverse=True)

    topk = _topk_indices(model, store, device, batch_size)  # (N, k)
    labels = store.labels
    g = torch.Generator().manual_seed(seed)

    # Same-class pairs (reused at every level).
    pairs_a, pairs_b = [], []
    for c in labels.unique().tolist():
        members = (labels == c).nonzero(as_tuple=True)[0]
        if members.numel() < 2:
            continue
        # up to max_pairs_per_class disjoint random pairs
        perm = members[torch.randperm(members.numel(), generator=g)]
        n_pairs = min(max_pairs_per_class, perm.numel() // 2)
        sel = perm[: 2 * n_pairs].reshape(n_pairs, 2)
        pairs_a.append(sel[:, 0])
        pairs_b.append(sel[:, 1])
    if not pairs_a:
        raise ValueError("no class has >=2 images; cannot measure stability")
    A = torch.cat(pairs_a)
    B = torch.cat(pairs_b)
    n_pairs = A.numel()

    # Cross-class baseline: an equal number of random pairs from *different*
    # classes. Coarsening inflates these the same way it inflates same-class
    # overlap, so the same-minus-cross lift cancels the artifact.
    N = topk.shape[0]
    cap = n_pairs * 4 + 16  # oversample, then reject same-class
    i = torch.randint(0, N, (cap,), generator=g)
    j = torch.randint(0, N, (cap,), generator=g)
    diff = labels[i] != labels[j]
    Ax, Bx = i[diff][:n_pairs], j[diff][:n_pairs]
    have_cross = Ax.numel() > 0

    topk_a, topk_b = topk[A], topk[B]
    topk_ax, topk_bx = topk[Ax], topk[Bx]

    out: dict[int, dict[str, float]] = {}
    for h in levels:
        n_sub = 1 << h
        sub_a = tree.leaf_to_subtree_id(topk_a, d, h)  # (P, k)
        sub_b = tree.leaf_to_subtree_id(topk_b, d, h)

        # top-1 match: column 0 is the top-1 active leaf
        top1_match = (sub_a[:, 0] == sub_b[:, 0]).float().mean().item()
        jacc = _set_jaccard_rows(sub_a, sub_b, n_sub)

        if have_cross:
            jacc_x = _set_jaccard_rows(
                tree.leaf_to_subtree_id(topk_ax, d, h),
                tree.leaf_to_subtree_id(topk_bx, d, h),
                n_sub,
            )
        else:
            jacc_x = float("nan")

        out[h] = {
            "n_subtrees": n_sub,
            "top1_match": top1_match,
            "lift": top1_match * n_sub,  # vs uniform 1/n_sub chance
            "jaccard": jacc,
            "jaccard_crossclass": jacc_x,
            "jaccard_lift": jacc - jacc_x,  # artifact-free structure signal
            "n_pairs": int(n_pairs),
        }
    return out


def _set_jaccard_rows(a: torch.Tensor, b: torch.Tensor, n_sub: int) -> float:
    """Mean Jaccard of the *sets* of subtree ids in each row of ``a`` vs ``b``.

    ``a, b`` are ``(P, k)`` subtree ids (with repeats). We compute, per row,
    ``|set(a) ∩ set(b)| / |set(a) ∪ set(b)|`` via one-hot membership over the
    ``n_sub`` possible ids.
    """
    P = a.shape[0]
    oa = torch.zeros(P, n_sub, dtype=torch.bool)
    ob = torch.zeros(P, n_sub, dtype=torch.bool)
    oa.scatter_(1, a, True)
    ob.scatter_(1, b, True)
    inter = (oa & ob).sum(dim=1).float()
    union = (oa | ob).sum(dim=1).float().clamp(min=1)
    return float((inter / union).mean().item())
