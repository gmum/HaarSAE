"""H-tree fractal layout + tree-path colour map (supplement, Sec. H).

Deterministic embedding of a complete binary tree of depth ``d`` into the plane:
sibling leaves sit at minimum Euclidean distance, distant subtrees occupy
disjoint quadrants. Used to lay out the ``n_leaf = 2**d`` dictionary atoms for the
H-tree figures.
Pure geometry, no model and no images, so it is fully unit-testable.

Node ordering is level-major: node id ``(2**h - 1) + v`` for position ``v`` at
level ``h`` (``h=0`` root, ``h=d`` leaves), so ``n_nodes = 2**(d+1) - 1`` and the
leaf block is the last ``2**d`` ids. This matches `concept_pyramid.py`.
"""

from __future__ import annotations

import torch


def n_nodes(d: int) -> int:
    return (1 << (d + 1)) - 1


def level_offset(h: int) -> int:
    """First node id at level ``h`` (level-major ordering)."""
    return (1 << h) - 1


def htree_positions(d: int) -> torch.Tensor:
    """All-node positions, shape ``(n_nodes, 2)``, rescaled to ``[-1, 1]^2``.

    Construction: root at the origin; each node's two children at
    depth ``h+1`` are placed at ``p +/- l_h * n_hat`` with segment length
    ``l_h = 2**(-(h-1)/2)`` oriented horizontally when ``h+1`` is odd, vertically
    when ``h+1`` is even. The leaf slice is ``pos[level_offset(d):]``.
    """
    pos = torch.zeros(n_nodes(d), 2)
    for h in range(d):                       # place children of every level-h node
        seg = 2.0 ** (-((h + 1) - 1) / 2.0)  # l_h with l_h indexing the parent depth
        horizontal = ((h + 1) % 2 == 1)
        unit = torch.tensor([seg, 0.0] if horizontal else [0.0, seg])
        base, child_base = level_offset(h), level_offset(h + 1)
        for v in range(1 << h):
            p = pos[base + v]
            pos[child_base + 2 * v] = p - unit
            pos[child_base + 2 * v + 1] = p + unit
    # rescale to [-1,1]^2 (preserve aspect via a single scale)
    span = pos.abs().max()
    if span > 0:
        pos = pos / span
    return pos


def leaf_positions(d: int) -> torch.Tensor:
    return htree_positions(d)[level_offset(d):]


def tree_path_colors(d: int) -> torch.Tensor:
    """Per-leaf RGB colour from the root-to-leaf bit path, shape ``(n_leaf, 3)``.

    ``rgb(i) = clip01( 0.5 + sum_b 0.5*0.6**b * (2*bit_b(i)-1) * e_(b mod 3) )``
    with bit ``b=0`` the most-significant (root-side) bit. The geometric ``0.6**b``
    makes early bits dominate, so siblings (differ only in the last bit) get nearly
    identical colours and root-split leaves get maximally distinct ones.
    """
    n = 1 << d
    idx = torch.arange(n)
    rgb = torch.full((n, 3), 0.5)
    for b in range(d):
        bit = (idx >> (d - 1 - b)) & 1          # b=0 is the MSB
        w = 0.5 * (0.6 ** b) * (2 * bit.float() - 1)
        rgb[:, b % 3] += w
    return rgb.clamp(0.0, 1.0)
