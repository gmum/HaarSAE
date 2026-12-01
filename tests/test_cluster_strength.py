import torch

from haarsae.cluster import (
    balanced_binary_order,
    cluster_flat_sae,
    permute_atoms,
    atom_decoder_dirs,
    _sorted_edge_match,
    _row_cosine,
)
from haarsae.data import ActivationStore
from haarsae.sae import TopKSAE
from haarsae import tree


def test_sorted_edge_match_is_a_perfect_matching():
    torch.manual_seed(0)
    c = 32
    sim = torch.randn(c, c)
    sim = sim + sim.t()
    pairs = _sorted_edge_match(sim, cand=4)
    assert len(pairs) == c // 2
    covered = sorted(i for pair in pairs for i in pair)
    assert covered == list(range(c))


def test_sorted_matching_recovers_block_structure():
    # same block-structure recovery as the greedy test, with sorted matching
    torch.manual_seed(0)
    d, n_leaf, S = 4, 16, 64
    group_dir = torch.randn(4, S)
    profiles = group_dir.repeat_interleave(4, dim=0) + 0.01 * torch.randn(n_leaf, S)
    shuffle = torch.randperm(n_leaf)
    true_group = (torch.arange(n_leaf) // 4)[shuffle]
    profiles = profiles[shuffle]

    perm = balanced_binary_order(profiles, matching="sorted")
    assert sorted(perm.tolist()) == list(range(n_leaf))
    placed = true_group[perm]
    sub_ids = tree.leaf_to_subtree_id(torch.arange(n_leaf), d, d - 2)
    for s in sub_ids.unique():
        members = placed[sub_ids == s]
        assert members.unique().numel() == 1


def test_cosine_similarity_groups_directions():
    # rows that point the same way should be grouped even with very different norms
    P = torch.tensor([[1.0, 0.0], [5.0, 0.0], [0.0, 1.0], [0.0, 9.0]])
    C = _row_cosine(P)
    assert torch.allclose(C[0, 1], torch.tensor(1.0), atol=1e-6)  # same direction
    assert torch.allclose(C[0, 2], torch.tensor(0.0), atol=1e-6)  # orthogonal


def test_decoder_feature_clustering_is_reconstruction_invariant():
    torch.manual_seed(0)
    store = ActivationStore(torch.randn(128, 12), torch.zeros(128, dtype=torch.long))
    model = TopKSAE(d=4, k=3, input_dim=12)
    clustered, perm = cluster_flat_sae(model, store, features="decoder", matching="sorted")
    assert sorted(perm.tolist()) == list(range(model.n_leaf))
    v = store.acts[:8]
    assert torch.allclose(model(v).recon, clustered(v).recon, atol=1e-5)


def test_atom_decoder_dirs_shape():
    model = TopKSAE(d=5, k=4, input_dim=20)
    dirs = atom_decoder_dirs(model)
    assert dirs.shape == (model.n_leaf, 20)
    # decoder columns are unit norm at init -> rows of the transpose are unit norm
    assert torch.allclose(dirs.norm(dim=1), torch.ones(model.n_leaf), atol=1e-5)
