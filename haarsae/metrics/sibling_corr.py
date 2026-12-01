"""Sibling correlation by LCA depth (§4.2).

We measure the Pearson correlation between every pair of leaf activations over
the evaluation set and bin those correlations by the depth of the pair's lowest
common ancestor (LCA) in the tree. The headline number is the *post-ReLU*
sibling (LCA depth d-1) Pearson.

We report both the signed pre-activation ``w`` and the post-ReLU activation
``t = ReLU(w)`` (the paper's table has both columns).

Implementation: we accumulate, in a single streaming pass over the val set, the
per-leaf sums and the Gram matrix ``sum_b a_b a_b^T`` (8192x8192). From these we
form the full Pearson correlation matrix in closed form, then average it within
each LCA-depth bin using the vectorised LCA-depth matrix from ``tree.py``. The
Gram matrix is the only large object (~256 MB f32 at d=13); accumulation is in
float64 for numerical stability.
"""

from __future__ import annotations

import torch

from ..data import ActivationStore
from ..sae import TopKSAE
from .. import tree


@torch.no_grad()
def _accumulate_moments(
    model: TopKSAE,
    store: ActivationStore,
    which: str,
    device: torch.device | str,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return (colsum (n_leaf,), gram (n_leaf, n_leaf), N) in float64 on CPU."""
    n_leaf = model.n_leaf
    colsum = torch.zeros(n_leaf, dtype=torch.float64)
    gram = torch.zeros(n_leaf, n_leaf, dtype=torch.float64)
    N = 0
    for batch in store.iter_batches(batch_size, shuffle=False, device=device):
        w, t = model.encode_preacts(batch)
        a = (w if which == "signed" else t).double()  # (B, n_leaf)
        colsum += a.sum(dim=0).cpu()
        gram += (a.t() @ a).cpu()
        N += a.shape[0]
    return colsum, gram, N


def _corr_from_moments(colsum: torch.Tensor, gram: torch.Tensor, N: int) -> torch.Tensor:
    """Pearson correlation matrix from streamed first/second moments."""
    mean = colsum / N
    # cov_ij = E[a_i a_j] - mean_i mean_j
    cov = gram / N - torch.outer(mean, mean)
    var = torch.diagonal(cov).clamp(min=0)
    std = torch.sqrt(var)
    denom = torch.outer(std, std)
    corr = torch.where(denom > 0, cov / denom, torch.zeros_like(cov))
    return corr


@torch.no_grad()
def sibling_correlation_by_lca(
    model: TopKSAE,
    store: ActivationStore,
    *,
    device: torch.device | str = "cpu",
    batch_size: int = 4096,
    depths: list[int] | None = None,
) -> dict[int, dict[str, float]]:
    """Mean Pearson correlation binned by LCA depth, for signed and post-ReLU.

    Returns ``{lca_depth: {"signed": float, "relu": float, "n_pairs": int}}``.
    ``depths`` defaults to ``[d-1, d-2, ..., 0]`` (siblings down to root-sharing
    pairs); the paper tabulates the top few depths (12, 11, 10, 9, <=8).
    """
    d = model.d
    if depths is None:
        depths = list(range(d - 1, -1, -1))

    corr = {}
    for which in ("signed", "relu"):
        colsum, gram, N = _accumulate_moments(model, store, which, device, batch_size)
        corr[which] = _corr_from_moments(colsum, gram, N)

    lca = tree.lca_depth_matrix(d).to(torch.int64)
    # Exclude the diagonal (self-correlation == 1) from every bin.
    eye = torch.eye(model.n_leaf, dtype=torch.bool)

    out: dict[int, dict[str, float]] = {}
    for h in depths:
        mask = (lca == h) & (~eye)
        n_pairs = int(mask.sum().item()) // 2  # symmetric matrix => halve
        row: dict[str, float] = {"n_pairs": n_pairs}
        for which, key in (("signed", "signed"), ("relu", "relu")):
            vals = corr[which][mask]
            row[key] = float(vals.mean().item()) if vals.numel() > 0 else float("nan")
        out[h] = row
    return out
