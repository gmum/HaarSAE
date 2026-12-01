"""Post-hoc hierarchical clustering of a flat SAE -- the decisive control.

Could a flat SAE plus post-hoc reordering of its leaves recover the same
compact regions (§4.7)?

This module builds that control. Given a *flat* top-k SAE (the lambda=0 control,
trained with no Haar loss), we:

  1. read each atom's post-ReLU activation profile over a fixed sample of inputs
     (the same per-leaf profile phi the paper regularises, §3.2);
  2. agglomerate the n_leaf atoms into a **balanced binary tree** of depth d by
     greedy bottom-up sibling pairing on profile correlation -- merging paired
     profiles by the *mean* (eq. 5, the Haar parent profile), so the clustering
     uses the identical multi-scale recursion HaarSAE is trained under;
  3. return the leaf permutation that lays the discovered tree out in the
     canonical complete-binary-tree order used by ``tree.py``.

Applying that permutation to the flat SAE (:func:`permute_atoms`) relabels its
atoms so that *discovered* siblings become *tree* siblings. The reconstruction
is bit-identical (FVU unchanged) -- only the atom->leaf assignment changes -- so
every existing structural metric (§4.2 sibling correlation, §4.3 CLIP lift,
§4.5 stability / causal ablation) runs unchanged on the result.

Interpretation. The clustering *maximises* within-sibling correlation by
construction, so the flat-clustered model is biased to score *high* on raw
sibling correlation -- and that is precisely the point of the control: if a flat
SAE plus reordering matches HaarSAE on the downstream tests, the Haar training
adds nothing the data did not already contain. The discriminating tests are the
ones that are not directly optimised by the clustering: semantic (CLIP) lift,
same-class stability, and causal subtree selectivity.
"""

from __future__ import annotations

import torch

from .data import ActivationStore
from .sae import TopKSAE


@torch.no_grad()
def atom_profiles(
    model: TopKSAE,
    store: ActivationStore,
    *,
    n_samples: int = 4096,
    device: torch.device | str = "cpu",
    batch_size: int = 4096,
    seed: int = 0,
) -> torch.Tensor:
    """Per-atom post-ReLU activation profile over a fixed sample of inputs.

    Returns ``(n_leaf, S)`` where column ``s`` is the post-ReLU activation
    vector for sample ``s`` (so row ``i`` is atom ``i``'s profile phi_i). This is
    the same data-dependent profile the Haar loss acts on (§3.2), sampled to a
    fixed ``S`` so the n_leaf x n_leaf correlation is cheap.

    The sample is a fixed pseudo-random subset of ``store`` (seeded), so the
    clustering is deterministic and does not depend on batch order.
    """
    n = store.n
    s = min(n_samples, n)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(n, generator=g)[:s].sort().values
    sample = store.acts[idx]  # (S, D) on CPU

    cols = []
    for start in range(0, s, batch_size):
        batch = sample[start : start + batch_size].to(device)
        _, t = model.encode_preacts(batch)  # (b, n_leaf) post-ReLU
        cols.append(t.t().cpu())  # (n_leaf, b)
    return torch.cat(cols, dim=1)  # (n_leaf, S)


def _row_correlation(profiles: torch.Tensor) -> torch.Tensor:
    """Pearson correlation between every pair of node profiles (rows).

    Rows with zero variance (dead atoms) become zero vectors, so their
    correlation with everything is 0 -- they get paired arbitrarily, which is
    the correct behaviour for an atom that never fires.
    """
    P = profiles - profiles.mean(dim=1, keepdim=True)
    P = torch.nn.functional.normalize(P, dim=1)  # unit rows; zero stays zero
    return P @ P.t()


def _row_cosine(profiles: torch.Tensor) -> torch.Tensor:
    """Cosine similarity between rows (no centering).

    Appropriate when the rows are *directions* (e.g. decoder columns), where the
    raw angle, not the mean-subtracted correlation, is the meaningful similarity.
    """
    P = torch.nn.functional.normalize(profiles, dim=1)
    return P @ P.t()


def _row_similarity(profiles: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "correlation":
        return _row_correlation(profiles)
    if kind == "cosine":
        return _row_cosine(profiles)
    raise ValueError(f"unknown similarity {kind!r} (use 'correlation' or 'cosine')")


def _greedy_match(sim: torch.Tensor) -> list[tuple[int, int]]:
    """Greedy maximum-similarity perfect matching on a symmetric matrix.

    Pairs the ``c`` nodes (``c`` even) into ``c/2`` disjoint pairs, processing
    nodes in order of decreasing best-available similarity (confident matches
    first). This is a heuristic, not the optimal (Blossom) matching -- for a
    null-hypothesis control the greedy pairing is the standard, cheap choice and
    only ever helps the control (it can only raise within-sibling similarity).
    Cost is O(c^2); the leaf level (c = n_leaf) dominates and every level above
    halves c.
    """
    c = sim.shape[0]
    if c % 2 != 0:
        raise ValueError(f"need an even number of nodes to pair, got {c}")
    s = sim.clone()
    neg = torch.finfo(s.dtype).min
    s.fill_diagonal_(neg)
    used = torch.zeros(c, dtype=torch.bool)
    rowmax, _ = s.max(dim=1)
    order = torch.argsort(rowmax, descending=True).tolist()

    pairs: list[tuple[int, int]] = []
    for i in order:
        if used[i]:
            continue
        row = s[i].clone()
        row[used] = neg
        row[i] = neg
        j = int(torch.argmax(row).item())
        used[i] = True
        used[j] = True
        pairs.append((i, j))
    return pairs


def _sorted_edge_match(sim: torch.Tensor, cand: int = 16) -> list[tuple[int, int]]:
    """Stronger (sorted-edge) greedy matching, restricted to each node's top-``cand``
    candidate partners.

    Globally sorting all candidate edges by similarity and taking them greedily is
    a 1/2-approximation to maximum-weight matching -- markedly better than the
    row-by-row :func:`_greedy_match`. Restricting to each node's top-``cand``
    partners makes it fast (``c*cand`` edges instead of ``c^2/2``) while keeping
    essentially all the edges an optimal matching would use (the optimal partner
    is almost always within a node's top neighbours). Any node whose candidates
    were all taken is paired off among the leftovers. Used by the clustering-
    strength ablation to show HaarSAE's residual advantage is not an artifact of a
    weak control clustering.
    """
    c = sim.shape[0]
    if c % 2 != 0:
        raise ValueError(f"need an even number of nodes to pair, got {c}")
    s = sim.clone()
    neg = torch.finfo(s.dtype).min
    s.fill_diagonal_(neg)
    kk = min(cand, c - 1)
    topv, topi = torch.topk(s, kk, dim=1)                       # (c, kk)
    rows = torch.arange(c).unsqueeze(1).expand_as(topi).reshape(-1)
    cols = topi.reshape(-1)
    w = topv.reshape(-1)
    a = torch.minimum(rows, cols)
    b = torch.maximum(rows, cols)
    order = torch.argsort(w, descending=True)
    a_o, b_o = a[order].tolist(), b[order].tolist()

    used = torch.zeros(c, dtype=torch.bool)
    pairs: list[tuple[int, int]] = []
    for i, j in zip(a_o, b_o):
        if i == j or used[i] or used[j]:
            continue
        used[i] = used[j] = True
        pairs.append((i, j))
    rem = (~used).nonzero(as_tuple=True)[0].tolist()
    for x in range(0, len(rem) - 1, 2):
        pairs.append((rem[x], rem[x + 1]))
    return pairs


def balanced_binary_order(
    profiles: torch.Tensor,
    *,
    return_merges: bool = False,
    matching: str = "greedy",
    similarity: str = "correlation",
):
    """Lay out atoms as the leaves of a discovered balanced binary tree.

    ``profiles`` is ``(n_leaf, S)`` with ``n_leaf`` a power of two. We pair nodes
    bottom-up by profile correlation, merge paired profiles by the **mean**
    (eq. 5, the Haar parent profile), and recurse to the root. The returned
    permutation ``perm`` (LongTensor, length n_leaf) is the left-to-right leaf
    order of the discovered tree: ``perm[2v]`` and ``perm[2v+1]`` are discovered
    siblings, ``perm`` grouped in blocks of ``2**(d-h)`` are discovered level-h
    subtrees -- exactly the canonical indexing of ``tree.py``.

    ``matching`` selects the per-level pairing: ``"greedy"`` (row-by-row, the
    default and original behaviour) or ``"sorted"`` (the stronger sorted-edge
    matching, used by the clustering-strength ablation). ``similarity`` selects
    the node-similarity: ``"correlation"`` (Pearson, for activation profiles) or
    ``"cosine"`` (for decoder directions).

    If ``return_merges`` is set, also return the list of per-level pair lists
    (leaf level first), for inspection / tests.
    """
    m = profiles.shape[0]
    if m & (m - 1) != 0:
        raise ValueError(f"n_leaf must be a power of two, got {m}")
    match_fn = {"greedy": _greedy_match, "sorted": _sorted_edge_match}.get(matching)
    if match_fn is None:
        raise ValueError(f"unknown matching {matching!r} (use 'greedy' or 'sorted')")

    cur_prof = profiles.clone()
    cur_order: list[list[int]] = [[i] for i in range(m)]
    merges: list[list[tuple[int, int]]] = []

    while len(cur_order) > 1:
        sim = _row_similarity(cur_prof, similarity)
        pairs = match_fn(sim)
        merges.append(pairs)
        new_prof = torch.stack(
            [0.5 * (cur_prof[i] + cur_prof[j]) for i, j in pairs]
        )
        new_order = [cur_order[i] + cur_order[j] for i, j in pairs]
        cur_prof = new_prof
        cur_order = new_order

    perm = torch.tensor(cur_order[0], dtype=torch.long)
    return (perm, merges) if return_merges else perm


@torch.no_grad()
def permute_atoms(model: TopKSAE, perm: torch.Tensor) -> TopKSAE:
    """Return a copy of ``model`` with its atoms relabelled by ``perm``.

    ``perm`` is a permutation of ``range(n_leaf)``: atom ``perm[new]`` becomes
    leaf ``new``. The forward pass is **invariant** to this relabelling -- top-k
    selects the same atoms (just under new indices) and the decoder sums the same
    contributions -- so reconstruction / FVU are bit-identical. Only the
    atom->tree-leaf assignment changes, which is the whole point: the discovered
    clustering becomes the canonical tree the §4.2-§4.5 metrics read.
    """
    if perm.numel() != model.n_leaf:
        raise ValueError(f"perm length {perm.numel()} != n_leaf {model.n_leaf}")
    perm = perm.to(torch.long)

    out = TopKSAE(
        d=model.d,
        k=model.k,
        input_dim=model.input_dim,
        normalize_decoder=model.normalize_decoder,
        decoder_parallel_grad_removal=model.decoder_parallel_grad_removal,
        tie_init=False,
    )
    out.b_pre.copy_(model.b_pre)
    out.b_enc.copy_(model.b_enc[perm])
    out.W_enc.copy_(model.W_enc[perm, :])
    out.W_dec.copy_(model.W_dec[:, perm])
    out.to(model.b_pre.device)
    out.eval()
    return out


@torch.no_grad()
def atom_decoder_dirs(model: TopKSAE) -> torch.Tensor:
    """Per-atom decoder direction, shape ``(n_leaf, D)`` (the decoder columns).

    An alternative clustering feature to the activation profile: groups atoms by
    the *geometry* of their dictionary directions rather than by co-activation.
    """
    return model.W_dec.t().detach().cpu().contiguous()


@torch.no_grad()
def cluster_flat_sae(
    model: TopKSAE,
    store: ActivationStore,
    *,
    features: str = "activation",
    matching: str = "greedy",
    similarity: str | None = None,
    n_samples: int = 4096,
    device: torch.device | str = "cpu",
    batch_size: int = 4096,
    seed: int = 0,
) -> tuple[TopKSAE, torch.Tensor]:
    """End-to-end control: feature -> balanced binary clustering -> relabel.

    Returns ``(clustered_model, perm)``. The clustered model is the SAME flat
    SAE (identical reconstruction) with atoms reordered so that discovered
    neighbourhoods occupy compact subtrees of the canonical tree -- the
    flat-SAE-plus-post-hoc-clustering baseline.

    Clustering strength is configurable for the ablation that shows HaarSAE's
    residual advantage is not an artifact of a weak control:
      * ``features="activation"`` (default): cluster on post-ReLU activation
        profiles over ``n_samples`` inputs (Pearson similarity);
      * ``features="decoder"``: cluster on decoder directions (cosine similarity);
      * ``matching="greedy"`` (default) or ``"sorted"`` (stronger matching);
      * ``n_samples``: more samples = a better activation-profile estimate.
    ``similarity`` defaults to ``"correlation"`` for activation features and
    ``"cosine"`` for decoder features; override to force one.
    """
    if features == "activation":
        feats = atom_profiles(model, store, n_samples=n_samples, device=device,
                              batch_size=batch_size, seed=seed)
        sim = similarity or "correlation"
    elif features == "decoder":
        feats = atom_decoder_dirs(model)
        sim = similarity or "cosine"
    else:
        raise ValueError(f"unknown features {features!r} (use 'activation' or 'decoder')")
    perm = balanced_binary_order(feats, matching=matching, similarity=sim)
    return permute_atoms(model, perm), perm


def random_permutation(model: TopKSAE, *, seed: int = 0) -> torch.Tensor:
    """A random leaf permutation -- the destroy-the-tree null.

    Applying this to HaarSAE should collapse its sibling structure to the noise
    floor, confirming the metrics read the tree assignment (not some global
    property of the dictionary).
    """
    g = torch.Generator().manual_seed(seed)
    return torch.randperm(model.n_leaf, generator=g)
