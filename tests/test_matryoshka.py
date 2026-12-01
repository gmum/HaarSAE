import torch

from haarsae.matryoshka import MatryoshkaSAE, default_prefixes
from haarsae.sae import TopKSAE


def test_default_prefixes_shapes():
    prefixes, ks = default_prefixes(n_leaf=8192, k=32, n_levels=5)
    assert prefixes == [512, 1024, 2048, 4096, 8192]
    assert ks == [2, 4, 8, 16, 32]          # round(32 * m / 8192)
    assert max(prefixes) == 8192


def test_largest_prefix_must_equal_n_leaf():
    try:
        MatryoshkaSAE(d=4, k=4, input_dim=8, prefixes=[4, 8], prefix_ks=[2, 4])
    except ValueError:
        return
    raise AssertionError("should reject prefixes whose max != n_leaf")


def test_matryoshka_loss_runs_and_is_positive():
    torch.manual_seed(0)
    prefixes, ks = default_prefixes(n_leaf=16, k=4, n_levels=3)  # [4,8,16]
    model = MatryoshkaSAE(d=4, k=4, input_dim=10, prefixes=prefixes, prefix_ks=ks)
    v = torch.randn(8, 10)
    loss = model.matryoshka_loss(v)
    assert loss.ndim == 0 and loss.item() >= 0
    loss.backward()  # gradients flow
    assert model.W_enc.grad is not None


def test_eval_forward_is_a_standard_topk_sae():
    # The full-dictionary forward must equal a plain TopKSAE forward (largest
    # prefix = n_leaf), so existing metrics / from_checkpoint work unchanged.
    torch.manual_seed(0)
    prefixes, ks = default_prefixes(n_leaf=16, k=4, n_levels=3)
    m = MatryoshkaSAE(d=4, k=4, input_dim=10, prefixes=prefixes, prefix_ks=ks)
    flat = TopKSAE(d=4, k=4, input_dim=10, tie_init=False)
    flat.load_state_dict(m.state_dict())  # same params
    v = torch.randn(8, 10)
    assert torch.allclose(m(v).recon, flat(v).recon, atol=1e-6)


def test_prefix_features_shape():
    prefixes, ks = default_prefixes(n_leaf=16, k=4, n_levels=3)
    m = MatryoshkaSAE(d=4, k=4, input_dim=10, prefixes=prefixes, prefix_ks=ks)
    feats = m.prefix_features(torch.randn(5, 10), 8)
    assert feats.shape == (5, 8)
    assert (feats >= 0).all()  # post-ReLU
