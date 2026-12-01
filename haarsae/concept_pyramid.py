"""Per-node concept pyramid (supplement, Sec. G).

Distinct from the eq.8 readout in `haar.py::node_profiles` (which averages
post-ReLU *activation profiles*). This builds, for every internal node, a
*virtual encoder direction* as a frequency-weighted average of its children's
encoder rows, then reads off (a) the single val image that most activates that
direction and (b) a class tag from the subtree's leaf-votes of the §4.5 probe.
The result is a coherent concept label at every level of the tree, not just at
the leaves.

Node ordering is level-major (see `htree.py`): id ``(2**h - 1) + v`` for position
``v`` at level ``h``; ``n_nodes = 2**(d+1) - 1``; leaves are the last ``2**d`` ids.
Everything here is computed from the cached activations only (no image files).
"""

from __future__ import annotations

import torch

from .data import ActivationStore
from .sae import TopKSAE
from . import tree
from .htree import n_nodes, level_offset


@torch.no_grad()
def leaf_frequencies(
    model: TopKSAE, store: ActivationStore, *, device="cpu", batch_size: int = 4096
) -> torch.Tensor:
    """Fraction of evaluation images in which each leaf is in the hard top-k set."""
    counts = torch.zeros(model.n_leaf, dtype=torch.float64)
    n = 0
    for batch in store.iter_batches(batch_size, shuffle=False, device=device):
        idx = model(batch).topk_indices.cpu()           # (B, k)
        counts.index_add_(0, idx.reshape(-1),
                          torch.ones(idx.numel(), dtype=torch.float64))
        n += batch.shape[0]
    return (counts / max(n, 1)).float()


@torch.no_grad()
def node_prototypes(
    model: TopKSAE, leaf_freq: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Frequency-weighted virtual encoder direction per node.

    Bottom-up: leaves take the model's own encoder row/bias; an internal node ``v``
    with children ``l, r`` gets freq ``f_v = f_l + f_r`` and
    ``Wbar_v = (f_l*Wbar_l + f_r*Wbar_r)/f_v`` (same for the bias). Note:
    ``f_v = f_l + f_r`` makes the weight ``f_child/f_v`` exactly the paper's
    frequency weight, and the recursion is one bottom-up pass.

    Returns ``(Wbar (n_nodes, D), bbar (n_nodes,), freq (n_nodes,))``.
    """
    d = model.d
    D = model.input_dim
    N = n_nodes(d)
    Wbar = torch.zeros(N, D)
    bbar = torch.zeros(N)
    freq = torch.zeros(N)

    lo = level_offset(d)
    Wbar[lo:] = model.W_enc.detach().cpu()
    bbar[lo:] = model.b_enc.detach().cpu()
    freq[lo:] = leaf_freq

    for h in range(d - 1, -1, -1):
        base, child = level_offset(h), level_offset(h + 1)
        for v in range(1 << h):
            l, r = child + 2 * v, child + 2 * v + 1
            fl, fr = freq[l], freq[r]
            fv = fl + fr
            freq[base + v] = fv
            w = fv if fv > 0 else 1.0          # dead pair -> plain mean
            Wbar[base + v] = (fl * Wbar[l] + fr * Wbar[r]) / w
            bbar[base + v] = (fl * bbar[l] + fr * bbar[r]) / w
    return Wbar, bbar, freq


@torch.no_grad()
def node_top1_images(
    model: TopKSAE, store: ActivationStore, Wbar: torch.Tensor, bbar: torch.Tensor,
    *, device="cpu", batch_size: int = 4096,
) -> torch.Tensor:
    """Index of the single val image that most activates each node's direction.

    Response ``r_v(x) = ReLU((x - b_pre) . Wbar_v + bbar_v)``; streaming per-node
    argmax over the evaluation set. Returns ``(n_nodes,)`` long indices into
    ``store`` (which align with the extraction order, hence with image files).
    """
    b_pre = model.b_pre.detach().to(device)
    Wd = Wbar.to(device)
    bd = bbar.to(device)
    best_val = torch.full((Wbar.shape[0],), float("-inf"), device=device)
    best_idx = torch.zeros(Wbar.shape[0], dtype=torch.long, device=device)
    pos = 0
    for batch in store.iter_batches(batch_size, shuffle=False, device=device):
        r = torch.relu((batch - b_pre) @ Wd.t() + bd)        # (B, n_nodes)
        vmax, amax = r.max(dim=0)                            # per node, within batch
        upd = vmax > best_val
        best_val[upd] = vmax[upd]
        best_idx[upd] = amax[upd] + pos
        pos += batch.shape[0]
    return best_idx.cpu()


@torch.no_grad()
def node_class_tags(
    model: TopKSAE, store: ActivationStore, probe: tuple[torch.Tensor, torch.Tensor],
    *, device="cpu", batch_size: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-node concept tag from subtree leaf-votes of the 1000-way probe.

    Leaf-vote matrix ``L[j, c] = #{val images i : leaf j in top-k(i) and probe
    predicts class c}``. A node's votes are the sum over its subtree's leaves;
    its tag is ``argmax_c`` and the mass is that class's vote fraction. Returns
    ``(tag (n_nodes,), mass (n_nodes,))``.
    """
    W, b = probe[0].to(device), probe[1].to(device)
    C = W.shape[0]
    d = model.d
    L = torch.zeros(model.n_leaf, C, dtype=torch.float64)
    for batch in store.iter_batches(batch_size, shuffle=False, device=device):
        out = model(batch)
        pred = (batch @ W.t() + b).argmax(dim=1).cpu()       # (B,)
        idx = out.topk_indices.cpu()                         # (B, k)
        k = idx.shape[1]
        flat_leaf = idx.reshape(-1)
        flat_cls = pred.repeat_interleave(k)
        L.index_put_((flat_leaf, flat_cls),
                     torch.ones(flat_leaf.numel(), dtype=torch.float64), accumulate=True)

    tag = torch.zeros(n_nodes(d), dtype=torch.long)
    mass = torch.zeros(n_nodes(d))
    for h in range(d + 1):
        # subtree leaf-vote sums at level h: (2**h, C)
        votes = tree.aggregate_to_level(L.t(), d, h, reduce="sum").t()  # (2**h, C)
        total = votes.sum(dim=1).clamp(min=1)
        m, t = votes.max(dim=1)
        base = level_offset(h)
        tag[base: base + (1 << h)] = t
        mass[base: base + (1 << h)] = (m / total).float()
    return tag, mass


@torch.no_grad()
def concept_pyramid(
    model: TopKSAE, store: ActivationStore,
    probe: tuple[torch.Tensor, torch.Tensor] | None = None,
    *, device="cpu", batch_size: int = 4096,
) -> dict:
    """Full readout. ``class_tag``/``class_mass`` only if ``probe`` given."""
    freq = leaf_frequencies(model, store, device=device, batch_size=batch_size)
    Wbar, bbar, node_freq = node_prototypes(model, freq)
    out = {
        "Wbar": Wbar, "bbar": bbar, "node_freq": node_freq, "leaf_freq": freq,
        "top1_image": node_top1_images(model, store, Wbar, bbar,
                                       device=device, batch_size=batch_size),
        "n_nodes": n_nodes(model.d), "d": model.d,
    }
    if probe is not None:
        tag, mass = node_class_tags(model, store, probe,
                                    device=device, batch_size=batch_size)
        out["class_tag"], out["class_mass"] = tag, mass
    return out
