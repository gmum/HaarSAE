"""Semantic alignment of the sibling structure via CLIP (§4.3).

For each atom ``a`` at level ``h`` we form its *semantic centroid*: take its
top-N classes by mean activation, and average those classes' CLIP text
embeddings, weighted by the atom's activation on them (eq. 9). The headline
number is the "lift": the mean cosine similarity between sibling centroids minus
the mean cosine similarity between random pairs of atoms at the same level.

Two variants:
  * ReLU centroid -- weights are the post-ReLU mean activations ``mu^(h)_a[c]``
    over top-N classes (non-negative; pure attraction toward preferred classes).
  * signed centroid -- weights from the raw pre-ReLU profile, top-N by ``|u|``,
    L1-normalised (so atoms can also repel from avoided classes).

Level convention here follows the paper's §4.3 table, where ``h`` is counted
**from the leaves**: ``h=0`` are the 8192 leaves, ``h=1`` the 4096 first
internal nodes, etc. (This differs from the root-at-0 convention used for LCA
depth in §4.2 -- see tree.py.)
"""

from __future__ import annotations

import torch

from ..data import ActivationStore
from ..sae import TopKSAE
from .. import tree


@torch.no_grad()
def compute_class_means(
    model: TopKSAE,
    store: ActivationStore,
    num_classes: int,
    *,
    device: torch.device | str = "cpu",
    batch_size: int = 4096,
    code: str = "dense",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-class mean leaf activations (post-ReLU and signed).

    Requires ``store.labels`` to be present. Returns ``(M_relu, M_signed)`` each
    of shape ``(num_classes, n_leaf)``: row ``c`` is the mean activation over the
    evaluation images of class ``c``. ``code="sparse"`` uses the post-top-k code
    ``z`` instead of the dense ``t``; it has no signed counterpart, so both
    returned matrices are the sparse means.
    """
    if code not in ("dense", "sparse"):
        raise ValueError(f"code must be 'dense' or 'sparse', got {code!r}")
    if store.labels is None:
        raise ValueError("CLIP semantic metric needs labels in the activation cache")
    n_leaf = model.n_leaf
    sum_relu = torch.zeros(num_classes, n_leaf, dtype=torch.float64)
    sum_signed = torch.zeros(num_classes, n_leaf, dtype=torch.float64)
    count = torch.zeros(num_classes, dtype=torch.float64)

    labels = store.labels
    pos = 0
    for batch in store.iter_batches(batch_size, shuffle=False, device=device):
        bsz = batch.shape[0]
        lbl = labels[pos : pos + bsz]
        pos += bsz
        if code == "sparse":
            w = t = model(batch).latents
        else:
            w, t = model.encode_preacts(batch)
        w = w.double().cpu()
        t = t.double().cpu()
        sum_relu.index_add_(0, lbl, t)
        sum_signed.index_add_(0, lbl, w)
        count.index_add_(0, lbl, torch.ones(bsz, dtype=torch.float64))

    count = count.clamp(min=1).unsqueeze(1)
    return (sum_relu / count).float(), (sum_signed / count).float()


def _centroids(
    mu_level: torch.Tensor,  # (n_nodes, num_classes) node x class weights
    clip_emb: torch.Tensor,  # (num_classes, E) L2-normalised text embeddings
    top_n: int,
    signed: bool,
) -> torch.Tensor:
    """Activation-weighted CLIP centroid per node (eq. 9). Returns (n_nodes, E)."""
    rank_by = mu_level.abs() if signed else mu_level
    _, top_idx = torch.topk(rank_by, k=min(top_n, mu_level.shape[1]), dim=1)
    # gather the chosen weights and embeddings
    weights = torch.gather(mu_level, 1, top_idx)  # (n_nodes, N) signed or >=0
    if signed:
        denom = weights.abs().sum(dim=1, keepdim=True).clamp(min=1e-12)  # L1
    else:
        weights = weights.clamp(min=0)
        denom = weights.sum(dim=1, keepdim=True).clamp(min=1e-12)
    weights = weights / denom
    # (n_nodes, N, E) = weights[:,:,None] * clip_emb[top_idx]
    emb = clip_emb[top_idx]  # (n_nodes, N, E)
    centroids = (weights.unsqueeze(-1) * emb).sum(dim=1)  # (n_nodes, E)
    return centroids


def _mean_pair_cosine(centroids: torch.Tensor, pairs: torch.Tensor) -> float:
    """Mean cosine over index pairs, skipping pairs with a zero centroid."""
    a = centroids[pairs[:, 0]]
    b = centroids[pairs[:, 1]]
    na = a.norm(dim=1)
    nb = b.norm(dim=1)
    valid = (na > 0) & (nb > 0)
    if valid.sum() == 0:
        return float("nan")
    cos = (a[valid] * b[valid]).sum(dim=1) / (na[valid] * nb[valid])
    return float(cos.mean().item())


def clip_semantic_lift(
    M_relu: torch.Tensor,
    M_signed: torch.Tensor,
    clip_emb: torch.Tensor,
    depth: int,
    *,
    levels_from_leaf: list[int] | None = None,
    top_n: int = 20,
    seed: int = 0,
    center: bool = False,
) -> dict[int, dict[str, float]]:
    """Sibling-vs-random CLIP cosine lift at several levels.

    Args:
        M_relu / M_signed: ``(num_classes, n_leaf)`` per-class mean leaf
            activations from :func:`compute_class_means`.
        clip_emb: ``(num_classes, E)`` CLIP text embeddings.
        depth: tree depth ``d``.
        levels_from_leaf: levels to report, counted from the leaves (default
            ``[0, 1, 2, 3]`` as in the paper's table).
        center: if True, subtract the global mean text embedding (over classes)
            before L2-normalising. CLIP text embeddings for the 1000 ImageNet
            prompts are strongly anisotropic -- they sit in a narrow cone, so the
            random-pair cosine baseline is high and the sibling-minus-random
            *lift* is compressed. Mean-centering removes that shared component (a
            standard de-anisotropy step). The size of the lift depends on it, so
            both are reported. See docs/implementation_notes.md.

    Returns ``{h_from_leaf: {"relu_lift", "signed_lift", "relu_sib",
    "relu_rand", ...}}``.
    """
    if levels_from_leaf is None:
        levels_from_leaf = [0, 1, 2, 3]
    clip_emb = clip_emb.float()
    if center:
        clip_emb = clip_emb - clip_emb.mean(dim=0, keepdim=True)
    clip_emb = torch.nn.functional.normalize(clip_emb, dim=1)
    gen = torch.Generator().manual_seed(seed)

    out: dict[int, dict[str, float]] = {}
    for h_leaf in levels_from_leaf:
        level = depth - h_leaf  # root-at-0 level used by tree.aggregate_to_level
        n_nodes = 1 << level
        # Aggregate per-class leaf means -> per-class node means, then transpose
        # to (n_nodes, num_classes). aggregate_to_level expects (..., n_leaf).
        mu_relu = tree.aggregate_to_level(M_relu, depth, level, reduce="mean").t().contiguous()
        mu_signed = tree.aggregate_to_level(M_signed, depth, level, reduce="mean").t().contiguous()

        # sibling pairs (2v, 2v+1) at this level
        sib = torch.arange(n_nodes).reshape(n_nodes // 2, 2)
        # random pairs (same count), fixed seed, distinct endpoints
        perm = torch.randperm(n_nodes, generator=gen)
        rnd = perm.reshape(n_nodes // 2, 2)

        row: dict[str, float] = {"n_nodes": n_nodes}
        for name, mu in (("relu", mu_relu), ("signed", mu_signed)):
            cents = _centroids(mu, clip_emb, top_n, signed=(name == "signed"))
            sib_cos = _mean_pair_cosine(cents, sib)
            rnd_cos = _mean_pair_cosine(cents, rnd)
            row[f"{name}_sib"] = sib_cos
            row[f"{name}_rand"] = rnd_cos
            row[f"{name}_lift"] = sib_cos - rnd_cos
        out[h_leaf] = row
    return out


def kernel_semantic_lift(
    M_relu: torch.Tensor,
    sim: torch.Tensor,
    depth: int,
    *,
    levels_from_leaf: list[int] | None = None,
    top_n: int = 20,
    seed: int = 0,
) -> dict[int, dict[str, float]]:
    """Sibling-vs-random lift under a class-by-class similarity kernel.

    The CLIP-free counterpart of :func:`clip_semantic_lift` (same node
    aggregation, top-N class weights and seeded random pairs): each node is a
    weight vector ``w`` over its top-N classes, and a pair scores
    ``w_a^T S w_b``. With ``S`` = WordNet Wu-Palmer similarity
    (``scripts/wordnet_similarity.py``) the lift uses only the hypernym
    hierarchy. Nodes with no activation (all-zero weights) are skipped.
    """
    if levels_from_leaf is None:
        levels_from_leaf = [0, 1, 2, 3]
    sim = sim.to(torch.float64)
    gen = torch.Generator().manual_seed(seed)
    out: dict[int, dict[str, float]] = {}
    for h_leaf in levels_from_leaf:
        level = depth - h_leaf
        n_nodes = 1 << level
        mu = tree.aggregate_to_level(M_relu, depth, level, reduce="mean").t().contiguous().to(torch.float64)
        vals, idx = torch.topk(mu, k=min(top_n, mu.shape[1]), dim=1)
        vals = vals.clamp(min=0)
        live = vals.sum(1) > 0
        W = torch.zeros_like(mu).scatter_(1, idx, vals / vals.sum(1, keepdim=True).clamp(min=1e-12))
        WS = W @ sim

        def pair_mean(pairs: torch.Tensor) -> float:
            a, b = pairs[:, 0], pairs[:, 1]
            ok = live[a] & live[b]
            if ok.sum() == 0:
                return float("nan")
            return float((WS[a[ok]] * W[b[ok]]).sum(1).mean().item())

        sib = torch.arange(n_nodes).reshape(n_nodes // 2, 2)
        rnd = torch.randperm(n_nodes, generator=gen).reshape(n_nodes // 2, 2)
        s_sib, s_rnd = pair_mean(sib), pair_mean(rnd)
        out[h_leaf] = {"n_nodes": n_nodes, "sib": s_sib, "rand": s_rnd, "lift": s_sib - s_rnd}
    return out
