import math

import torch

from haarsae.haar import haar_energy, node_profiles
from haarsae import tree


def naive_haar_energy(acts: torch.Tensor) -> torch.Tensor:
    """Independent reference: sum over levels h=1..d of squared sibling diffs of
    the per-node mean profiles, divided by (n_leaf - 1) * B."""
    B, n_leaf = acts.shape
    d = int(round(math.log2(n_leaf)))
    energy = acts.new_zeros(())
    for h in range(1, d + 1):
        prof = tree.aggregate_to_level(acts, d, h, reduce="mean")  # (B, 2**h)
        diff = prof[:, 0::2] - prof[:, 1::2]  # sibling pairs (2v, 2v+1)
        energy = energy + (diff * diff).sum()
    return energy / ((n_leaf - 1) * B)


def test_constant_leaves_zero_energy():
    # Zero Haar energy requires equality of siblings at EVERY level, which holds
    # iff all leaf profiles are identical (a constant dictionary response).
    B, n_leaf = 4, 8
    acts = torch.randn(B, 1).expand(B, n_leaf).contiguous()
    assert torch.allclose(haar_energy(acts), torch.zeros(()), atol=1e-6)


def test_sibling_equal_only_is_nonzero():
    # Making only leaf-level siblings equal does NOT zero the energy: higher
    # levels still differ. This is the multi-scale property of eq. (6).
    torch.manual_seed(0)
    B, n_leaf = 4, 8
    base = torch.randn(B, n_leaf // 2)
    acts = base.repeat_interleave(2, dim=1)  # leaf 2v == leaf 2v+1
    assert haar_energy(acts).item() > 0.0


def test_depth1_closed_form():
    # d=1, n_leaf=2, B=1: energy = (a-b)^2 / ((2-1)*1)
    acts = torch.tensor([[3.0, -1.0]])
    assert torch.allclose(haar_energy(acts), torch.tensor((3.0 - (-1.0)) ** 2))


def test_matches_naive_reference():
    torch.manual_seed(0)
    acts = torch.rand(7, 16)  # post-ReLU-like, non-negative
    assert torch.allclose(haar_energy(acts), naive_haar_energy(acts), atol=1e-5)


def test_gradient_flows():
    acts = torch.rand(5, 8, requires_grad=True)
    loss = haar_energy(acts)
    loss.backward()
    assert acts.grad is not None
    assert torch.isfinite(acts.grad).all()


def test_node_profiles_are_subtree_means():
    torch.manual_seed(1)
    acts = torch.rand(3, 8)
    profs = node_profiles(acts)
    assert len(profs) == 4  # d+1 = 3+1
    assert profs[3].shape == (3, 8)  # leaves
    assert profs[0].shape == (3, 1)  # root
    # level-1 profile == mean of the two halves
    expect = tree.aggregate_to_level(acts, 3, 1, reduce="mean")
    assert torch.allclose(profs[1], expect, atol=1e-6)
