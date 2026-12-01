"""The Haar-wavelet structural regulariser (§3.2) and the zero-parameter
per-node readout (§3.3).

This is the *only* thing HaarSAE adds to a flat top-k SAE. It acts on the
empirical post-ReLU activation profiles of the leaves on a training batch --
never on the encoder/decoder weights directly -- so it composes with any
decoder parameterisation and adds no parameters.

Per the paper, for a batch of ``B`` inputs with leaf post-ReLU activations
``t_b in R^{n_leaf}``, leaf ``i`` carries the batch profile
``phi_i^(d) = (t_1[i], ..., t_B[i]) in R^B``. Profiles propagate upward by
pair-averaging ``phi_v^(h-1) = 1/2 (phi_{2v}^(h) + phi_{2v+1}^(h))``, and the
regulariser is the discrete Haar-wavelet energy summed over every dyadic level
(eq. 6):

    L_Haar = 1/((n_leaf - 1) * B) * sum_{h=1}^{d} sum_v || phi_{2v}^(h) - phi_{2v+1}^(h) ||^2

We compute it exactly as the paper describes the implementation: starting from
the leaf profile matrix, apply ``d = log2(n_leaf)`` pair-difference / pair-mean
iterations, each halving the working tensor with a single elementwise op (no
Python loop over samples or atoms; the only loop is over the ``d`` tree
levels). Total work is ``O(B * n_leaf)``.
"""

from __future__ import annotations

import math
from typing import List

import torch


def _check_pow2(n_leaf: int) -> int:
    depth = int(round(math.log2(n_leaf)))
    if (1 << depth) != n_leaf:
        raise ValueError(f"n_leaf must be a power of two, got {n_leaf}")
    return depth


def haar_energy(activations: torch.Tensor, alpha: float = 0.0) -> torch.Tensor:
    """Haar-wavelet proximity loss on a batch of leaf activation profiles.

    Args:
        activations: ``(B, n_leaf)`` matrix of *post-ReLU* leaf activations
            ``t = ReLU(W_enc xbar + b_enc)`` for the batch (the pre-top-k,
            non-negative vector). ``n_leaf`` must be a power of two.

    Returns:
        Scalar tensor ``L_Haar`` (eq. 6). Differentiable w.r.t. ``activations``.

    Notes:
        Column ``i`` of ``activations`` *is* the leaf profile ``phi_i^(d)`` (the
        batch dimension plays the role of the profile's coordinates). Summing
        squared sibling differences over columns and over batch rows, then
        dividing by ``(n_leaf - 1) * B``, is exactly eq. (6).

        ``alpha`` (an ablation of eq. 6, not used in the paper) weights a
        sibling pair whose children hold ``m`` leaves each by ``m**alpha``,
        rescaled so the total weight over all pairs is eq. 6's ``n_leaf - 1``.
        ``alpha=0`` is eq. 6 exactly. ``alpha=1`` is proportional to the
        squared orthonormal Haar coefficients (``m/2 * diff^2``), and also to
        "level-balanced" weighting (each level's mean pair term counted
        equally, since a level has ``n_leaf/(2m)`` pairs). By Parseval it equals
        the leaf-permutation-invariant ``sum_i ||phi_i - mean||^2`` up to a
        constant: a tree-blind control. ``0 < alpha < 1`` interpolates.
    """
    if activations.dim() != 2:
        raise ValueError(f"expected (B, n_leaf), got shape {tuple(activations.shape)}")
    B, n_leaf = activations.shape
    depth = _check_pow2(n_leaf)
    # rescale by (n_leaf - 1) / sum_levels n_pairs * m**alpha, with n_pairs = n_leaf / (2m)
    norm = 1.0
    if alpha:
        norm = (n_leaf - 1) / sum((n_leaf // (2 << j)) * float(1 << j) ** alpha for j in range(depth))

    # `cur` holds the level-h profiles as columns; we start at the leaves
    # (h=d) and average upward. Energy accumulates squared sibling differences
    # at every level h = d, d-1, ..., 1.
    cur = activations  # (B, m), m = n_leaf at the leaves
    energy = activations.new_zeros(())
    m = n_leaf
    leaves_per_child = 1
    for _ in range(depth):
        pairs = cur.reshape(B, m // 2, 2)
        diff = pairs[..., 0] - pairs[..., 1]
        w = norm * float(leaves_per_child) ** alpha
        energy = energy + w * (diff * diff).sum()
        cur = 0.5 * (pairs[..., 0] + pairs[..., 1])  # level h-1 profiles
        m //= 2
        leaves_per_child *= 2

    return energy / ((n_leaf - 1) * B)


def node_profiles(activations: torch.Tensor) -> List[torch.Tensor]:
    """Per-node activation-profile readout (§3.3, eq. 8), zero extra params.

    Returns a list ``profiles`` of length ``d + 1`` where ``profiles[h]`` has
    shape ``(B, 2**h)`` and column ``v`` is the level-``h`` node profile -- the
    *mean* post-ReLU profile of the leaves in node ``v``'s subtree. ``profiles[d]``
    is the input (leaves); ``profiles[0]`` is the single root profile.

    This is the same pair-averaging recursion used by :func:`haar_energy`; it is
    a readout, not a decoder path, and is used by the LCA-binned correlation and
    CLIP-semantic evaluations of §4.
    """
    if activations.dim() != 2:
        raise ValueError(f"expected (B, n_leaf), got shape {tuple(activations.shape)}")
    B, n_leaf = activations.shape
    depth = _check_pow2(n_leaf)

    profiles: List[torch.Tensor] = [None] * (depth + 1)  # type: ignore[list-item]
    profiles[depth] = activations
    cur = activations
    m = n_leaf
    for h in range(depth, 0, -1):
        pairs = cur.reshape(B, m // 2, 2)
        cur = 0.5 * (pairs[..., 0] + pairs[..., 1])
        profiles[h - 1] = cur
        m //= 2
    return profiles
