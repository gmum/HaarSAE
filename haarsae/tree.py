"""Binary-tree indexing for the HaarSAE dictionary (§3.2).

The dictionary has ``n_leaf = 2**d`` atoms which we *identify* with the leaves
of a complete binary tree of depth ``d`` by a fixed ordering. Crucially, the
tree exists only as an indexing convention: the SAE forward pass never touches
it. These helpers implement that convention:

  * level / position addressing (level ``h=0`` is the root, ``h=d`` the leaves);
  * lowest-common-ancestor (LCA) depth between two leaves (§4.2);
  * mapping a leaf to the id of the level-``h`` subtree that contains it;
  * aggregating per-leaf values into per-subtree values (used for the
    per-node readout of §3.3 and the LCA-binned correlations of §4.2).

Indexing facts used throughout (and checked in tests/test_tree.py):
  * leaf ``i`` (a ``d``-bit integer, MSB = root-side) lies in level-``h``
    subtree ``i >> (d - h)``;
  * consecutive blocks of ``2**(d-h)`` leaves form one level-``h`` subtree, so
    a reshape ``(..., 2**h, 2**(d-h))`` groups leaves by subtree;
  * siblings share an LCA at depth ``d-1`` (one step above the leaves), which
    is the ``depth=12`` row for ``d=13`` in the paper's §4.2 table; leaves that
    share only the root have LCA depth ``0``.
"""

from __future__ import annotations

import torch


def n_leaf(depth: int) -> int:
    """Number of leaves (= atoms) in a complete binary tree of given depth."""
    return 1 << depth


def lca_depth(i: int, j: int, depth: int) -> int:
    """Depth of the lowest common ancestor of leaves ``i`` and ``j``.

    Equals the number of shared leading (MSB-side) bits of the ``depth``-bit
    leaf indices. ``i == j`` returns ``depth`` (the leaf itself). Siblings
    return ``depth - 1``; leaves under different root children return ``0``.
    """
    if i == j:
        return depth
    x = i ^ j
    # Position (from LSB) of the highest set bit = first level (from the
    # leaves) at which the two paths diverge.
    highest_diff = x.bit_length() - 1
    return depth - 1 - highest_diff


def lca_depth_matrix(depth: int, device=None) -> torch.Tensor:
    """Full ``(n_leaf, n_leaf)`` integer matrix of pairwise LCA depths.

    Vectorised so §4.2 can bin a precomputed correlation matrix by LCA depth in
    one shot. For ``d=13`` this is ``8192**2`` int8  values (~64 MB) -- fine.
    """
    n = n_leaf(depth)
    idx = torch.arange(n, device=device)
    x = idx[:, None] ^ idx[None, :]  # (n, n) XOR of indices
    # bit_length - 1 of the XOR; the diagonal (x == 0) is handled separately.
    # floor(log2(x)) via the position of the highest set bit.
    highest_diff = torch.where(
        x > 0,
        (torch.floor(torch.log2(x.clamp(min=1).float())) + 0.5).long(),
        torch.zeros_like(x),
    )
    out = (depth - 1 - highest_diff).to(torch.int16)
    out.fill_diagonal_(depth)
    return out


def leaf_to_subtree_id(leaf_idx: torch.Tensor, depth: int, h: int) -> torch.Tensor:
    """Map leaf indices to the id of the level-``h`` subtree containing them.

    Subtree ids run ``0 .. 2**h - 1``. Used by the stability test (§4.5) and by
    the per-node aggregation below.
    """
    if not (0 <= h <= depth):
        raise ValueError(f"level h={h} out of range [0, {depth}]")
    return leaf_idx >> (depth - h)


def aggregate_to_level(
    leaf_values: torch.Tensor, depth: int, h: int, reduce: str = "mean"
) -> torch.Tensor:
    """Aggregate per-leaf values into per-subtree values at level ``h``.

    ``leaf_values`` has shape ``(..., n_leaf)``; the return has shape
    ``(..., 2**h)``. ``reduce="mean"`` realises the per-node activation-profile
    readout of eq. (8) (a node's profile is the *mean* of its leaf
    descendants); ``reduce="sum"`` gives the leaf-sum features used by the
    level-``h`` probes of §4.5.
    """
    if reduce not in ("mean", "sum"):
        raise ValueError(f"reduce must be 'mean' or 'sum', got {reduce!r}")
    n = n_leaf(depth)
    if leaf_values.shape[-1] != n:
        raise ValueError(
            f"expected last dim {n} (=2**{depth}), got {leaf_values.shape[-1]}"
        )
    n_sub = 1 << h
    group = n >> h  # leaves per level-h subtree = 2**(d-h)
    reshaped = leaf_values.reshape(*leaf_values.shape[:-1], n_sub, group)
    return reshaped.mean(dim=-1) if reduce == "mean" else reshaped.sum(dim=-1)
