import torch

from haarsae import tree


def test_lca_depth_scalar():
    d = 4  # 16 leaves
    # identical leaf -> depth d
    assert tree.lca_depth(5, 5, d) == d
    # siblings (differ only in LSB) -> d-1
    assert tree.lca_depth(0, 1, d) == d - 1
    assert tree.lca_depth(6, 7, d) == d - 1
    # leaves under different root children (differ in MSB) -> 0
    assert tree.lca_depth(0, 8, d) == 0
    assert tree.lca_depth(3, 15, d) == 0
    # share top two bits only: 0b0000 vs 0b0011 -> first diff at bit 1 -> depth d-1-1
    assert tree.lca_depth(0, 3, d) == d - 1 - 1


def test_lca_depth_matrix_matches_scalar():
    d = 5
    M = tree.lca_depth_matrix(d)
    n = 1 << d
    for i in (0, 1, 7, 13, n - 1):
        for j in (0, 2, 7, 30, n - 1):
            assert int(M[i, j]) == tree.lca_depth(i, j, d)


def test_aggregate_to_level_mean_and_sum():
    d = 3  # 8 leaves
    vals = torch.arange(8, dtype=torch.float32).reshape(1, 8)
    # level 2 -> 4 subtrees of 2 leaves each: means [0.5, 2.5, 4.5, 6.5]
    agg = tree.aggregate_to_level(vals, d, 2, reduce="mean")
    assert torch.allclose(agg, torch.tensor([[0.5, 2.5, 4.5, 6.5]]))
    # level 0 -> root = sum of all = 28
    s = tree.aggregate_to_level(vals, d, 0, reduce="sum")
    assert torch.allclose(s, torch.tensor([[28.0]]))


def test_leaf_to_subtree_id():
    d = 3
    leaves = torch.arange(8)
    # level 1 -> two subtrees: leaves 0-3 -> 0, leaves 4-7 -> 1
    ids = tree.leaf_to_subtree_id(leaves, d, 1)
    assert ids.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
