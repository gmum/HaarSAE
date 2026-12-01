"""Matryoshka SAE baseline (Bussmann et al., 2025) -- the paper's named missing
external comparison.

A Matryoshka SAE is a single top-k dictionary trained so that nested *prefixes*
of the dictionary each reconstruct the input on their own. The hierarchy is
prefix-nesting: atom ``i`` belongs to every prefix of length ``>= i``, and the
"granularity" is the prefix length. This is the main alternative way to put
hierarchy into an SAE (HaarSAE puts it in the training signal of a binary tree;
Matryoshka puts it in nested reconstruction targets).

We implement it as a thin subclass of :class:`TopKSAE` so that:
  * the **eval** forward pass is identical to a flat top-k SAE (largest prefix =
    full dictionary, top-k), hence every existing metric and
    ``TopKSAE.from_checkpoint`` work on a trained Matryoshka checkpoint unchanged;
  * the only addition is the **training** loss :meth:`matryoshka_loss`, a sum of
    per-prefix reconstruction MSE.

The §4.2/§4.3 binary-tree metrics (sibling correlation, CLIP lift by LCA) do NOT
apply to Matryoshka -- its hierarchy is not a binary tree. The fair common ground
is full-size FVU and the multi-scale classification probe
(``haarsae/metrics/level_probe.py``), compared at matched feature counts. See
``scripts/compare_matryoshka.py``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .sae import TopKSAE


def default_prefixes(n_leaf: int, k: int, n_levels: int = 5) -> tuple[list[int], list[int]]:
    """Power-of-two prefix sizes (coarse->full) and matched per-prefix k.

    Prefixes are ``[n_leaf/2^(L-1), ..., n_leaf]`` (e.g. for n_leaf=8192, L=5:
    512, 1024, 2048, 4096, 8192) so they align with the binary-tree levels used by
    HaarSAE's level features. Per-prefix ``k_m = round(k * m / n_leaf)`` keeps the
    sparsity *ratio* constant across prefixes (clamped to ``[1, m]``).
    """
    prefixes = [n_leaf >> j for j in range(n_levels - 1, -1, -1)]
    prefixes = sorted({m for m in prefixes if 1 <= m <= n_leaf})
    ks = [max(1, min(m, round(k * m / n_leaf))) for m in prefixes]
    return prefixes, ks


class MatryoshkaSAE(TopKSAE):
    """Top-k SAE trained with nested-prefix reconstruction (Matryoshka)."""

    def __init__(self, *args, prefixes: list[int], prefix_ks: list[int], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if len(prefixes) != len(prefix_ks):
            raise ValueError("prefixes and prefix_ks must have equal length")
        if max(prefixes) != self.n_leaf:
            raise ValueError(
                f"largest prefix {max(prefixes)} must equal n_leaf {self.n_leaf} "
                "so the full-dictionary eval forward is a standard top-k SAE"
            )
        self.prefixes = list(prefixes)
        self.prefix_ks = list(prefix_ks)

    def matryoshka_loss(self, v: torch.Tensor) -> torch.Tensor:
        """Mean over prefixes of per-prefix reconstruction MSE.

        For each prefix length ``m`` we keep only the first ``m`` atoms, take
        top-``k_m`` within that prefix, decode with the first ``m`` decoder
        columns, and average the per-coordinate MSE (matching the train.py
        per-element scale convention). The mean over prefixes is the Matryoshka
        objective.
        """
        xbar = v - self.b_pre
        t = F.relu(F.linear(xbar, self.W_enc, self.b_enc))  # (B, n_leaf) post-ReLU
        total = v.new_zeros(())
        for m, km in zip(self.prefixes, self.prefix_ks):
            tm = t[:, :m]
            vals, idx = torch.topk(tm, km, dim=-1)
            z = torch.zeros_like(tm)
            z.scatter_(-1, idx, vals)
            vhat = F.linear(z, self.W_dec[:, :m], self.b_pre)
            total = total + ((v - vhat) ** 2).mean()
        return total / len(self.prefixes)

    @torch.no_grad()
    def prefix_features(self, v: torch.Tensor, m: int) -> torch.Tensor:
        """Post-ReLU activations of the first ``m`` atoms -> ``(B, m)`` features.

        Used by the level probe to compare Matryoshka's prefix-``m`` representation
        against HaarSAE's level-``h`` (``2**h``-feature) representation at matched
        feature count ``m = 2**h``.
        """
        t = F.relu(F.linear(v - self.b_pre, self.W_enc, self.b_enc))
        return t[:, :m]
