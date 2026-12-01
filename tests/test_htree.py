import torch

from haarsae import htree


def test_node_count_and_positions_bounds():
    d = 5
    pos = htree.htree_positions(d)
    assert pos.shape == (htree.n_nodes(d), 2) == ((1 << (d + 1)) - 1, 2)
    assert pos.abs().max() <= 1.0 + 1e-6     # rescaled into [-1,1]^2


def test_siblings_closer_than_root_split():
    d = 5
    leaves = htree.leaf_positions(d)         # (2**d, 2)
    sib = (leaves[0] - leaves[1]).norm()     # leaves 0,1 are siblings
    root_split = (leaves[0] - leaves[(1 << d) - 1]).norm()  # opposite quadrants
    assert sib < root_split


def test_colors_in_unit_cube_and_siblings_close():
    d = 6
    c = htree.tree_path_colors(d)
    assert c.shape == (1 << d, 3)
    assert (c >= 0).all() and (c <= 1).all()
    # siblings differ only in the least-significant bit -> nearly identical colour
    sib = (c[0] - c[1]).abs().max()
    far = (c[0] - c[(1 << d) - 1]).abs().max()
    assert sib < far
