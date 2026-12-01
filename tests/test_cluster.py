import torch

from haarsae import tree
from haarsae.cluster import (
    balanced_binary_order,
    permute_atoms,
    cluster_flat_sae,
    random_permutation,
    _greedy_match,
    _row_correlation,
)
from haarsae.data import ActivationStore
from haarsae.sae import TopKSAE
from haarsae.metrics import sibling_correlation_by_lca


def test_greedy_match_is_a_perfect_matching():
    torch.manual_seed(0)
    c = 16
    sim = torch.randn(c, c)
    sim = sim + sim.t()
    pairs = _greedy_match(sim)
    assert len(pairs) == c // 2
    covered = sorted(i for pair in pairs for i in pair)
    assert covered == list(range(c))  # every node used exactly once


def test_balanced_binary_order_recovers_block_structure():
    # Profiles with 4 tight groups of 4 correlated rows each (16 atoms).
    # A correct balanced clustering must place same-group rows in the same
    # size-4 (level h=d-2) subtree.
    torch.manual_seed(0)
    d, n_leaf, S = 4, 16, 64
    group_dir = torch.randn(4, S)
    profiles = group_dir.repeat_interleave(4, dim=0) + 0.01 * torch.randn(n_leaf, S)
    # shuffle so the answer is non-trivial (not already block-ordered)
    shuffle = torch.randperm(n_leaf)
    true_group = (torch.arange(n_leaf) // 4)[shuffle]
    profiles = profiles[shuffle]

    perm = balanced_binary_order(profiles)
    assert sorted(perm.tolist()) == list(range(n_leaf))  # valid permutation

    # group label of the atom placed at each leaf position
    placed_group = true_group[perm]
    # leaves in blocks of 4 (level h=d-2) should be a single group
    sub_ids = tree.leaf_to_subtree_id(torch.arange(n_leaf), d, d - 2)
    for s in sub_ids.unique():
        members = placed_group[sub_ids == s]
        assert members.unique().numel() == 1, f"subtree {s} mixes groups {members.tolist()}"


def test_permute_atoms_preserves_reconstruction():
    torch.manual_seed(0)
    model = TopKSAE(d=5, k=4, input_dim=12)
    perm = random_permutation(model, seed=1)
    pm = permute_atoms(model, perm)
    v = torch.randn(8, 12)
    r0 = model(v).recon
    r1 = pm(v).recon
    assert torch.allclose(r0, r1, atol=1e-5), (r0 - r1).abs().max().item()


def test_permute_atoms_relabels_indices_consistently():
    # The active leaf set must be the perm-image of the original active set.
    torch.manual_seed(0)
    model = TopKSAE(d=5, k=3, input_dim=10)
    perm = random_permutation(model, seed=2)
    pm = permute_atoms(model, perm)
    # inverse perm: original atom a sits at leaf inv[a]
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.numel())
    v = torch.randn(4, 10)
    orig_idx = set(model(v).topk_indices.flatten().tolist())
    new_idx = set(pm(v).topk_indices.flatten().tolist())
    assert {int(inv[a]) for a in orig_idx} == new_idx


def _planted_store(d=4, D=24, n=512, k=3, seed=0):
    """A store whose activations are built from correlated atom *pairs* that are
    *scattered* across non-adjacent leaves. So a flat SAE tied to these atom
    directions has genuine sibling structure to find, but the canonical identity
    ordering does NOT already expose it -- clustering has to recover it.
    """
    g = torch.Generator().manual_seed(seed)
    n_leaf = 1 << d
    # one shared direction per pair; two leaves per pair, placed at scattered
    # leaf positions via a random atom->leaf permutation.
    pair_dir = torch.nn.functional.normalize(torch.randn(n_leaf // 2, D, generator=g), dim=1)
    place = torch.randperm(n_leaf, generator=g)  # construction-order -> leaf id
    leaf_dir = torch.zeros(n_leaf, D)
    pair_leaves = []  # (leafA, leafB) per pair, scattered
    for p in range(n_leaf // 2):
        la, lb = int(place[2 * p]), int(place[2 * p + 1])
        leaf_dir[la] = pair_dir[p] + 0.05 * torch.randn(D, generator=g)
        leaf_dir[lb] = pair_dir[p] + 0.05 * torch.randn(D, generator=g)
        pair_leaves.append((la, lb))
    leaf_dir = torch.nn.functional.normalize(leaf_dir, dim=1)

    acts = torch.zeros(n, D)
    labels = torch.zeros(n, dtype=torch.long)
    for i in range(n):
        p = int(torch.randint(0, n_leaf // 2, (1,), generator=g))
        la, lb = pair_leaves[p]
        extra = torch.randint(0, n_leaf, (k - 2,), generator=g).tolist()
        idx = torch.tensor([la, lb] + extra)
        codes = (torch.rand(idx.numel(), generator=g) + 0.5)
        acts[i] = (codes.unsqueeze(1) * leaf_dir[idx]).sum(0)
        labels[i] = p
    return ActivationStore(acts, labels), leaf_dir


def test_clustering_a_flat_sae_raises_sibling_correlation():
    # A flat SAE whose decoder = planted atoms, with correlated pairs scattered
    # across leaves. Clustering should reorder it so siblings (LCA depth d-1) are
    # far more correlated than under the arbitrary identity ordering.
    store, atoms = _planted_store(d=4, D=24, n=512, k=3, seed=0)
    D, n_leaf = atoms.shape[1], atoms.shape[0]
    d = 4
    model = TopKSAE(d=d, k=3, input_dim=D, tie_init=False)
    with torch.no_grad():
        model.W_dec.copy_(atoms.t())              # columns = planted atoms
        model.W_enc.copy_(atoms)                  # tied
        model.b_pre.copy_(store.mean())

    base = sibling_correlation_by_lca(model, store, depths=[d - 1])[d - 1]["relu"]
    clustered, perm = cluster_flat_sae(model, store, n_samples=512)
    after = sibling_correlation_by_lca(clustered, store, depths=[d - 1])[d - 1]["relu"]

    # FVU-irrelevant relabelling, so reconstruction is unchanged ...
    v = store.acts[:8]
    assert torch.allclose(model(v).recon, clustered(v).recon, atol=1e-5)
    # ... but discovered siblings are markedly more correlated.
    assert after > base + 0.1, f"clustering did not raise sibling corr: {base:.3f} -> {after:.3f}"


def test_row_correlation_handles_dead_rows():
    P = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [2.0, 4.0, 6.0]])
    C = _row_correlation(P)
    assert torch.allclose(C[0, 2], torch.tensor(1.0), atol=1e-5)  # perfectly correlated
    assert torch.allclose(C[1], torch.zeros(3), atol=1e-6)        # dead row -> all zero
