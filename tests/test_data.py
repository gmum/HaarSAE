import math

import torch

from haarsae.data import compute_norm_scale, ActivationStore


def test_norm_scale_gives_sqrt_D_mean_norm():
    torch.manual_seed(0)
    D = 32
    acts = torch.randn(1000, D) * 5.0  # arbitrary scale
    s = compute_norm_scale(acts)
    scaled = acts * s
    mean_norm = scaled.norm(dim=1).mean().item()
    assert abs(mean_norm - math.sqrt(D)) < 1e-3


def test_store_applies_scale_and_batches():
    acts = torch.randn(100, 8)
    store = ActivationStore(acts, scale=2.0)
    assert torch.allclose(store.acts, acts * 2.0)
    assert store.n == 100 and store.dim == 8
    batches = list(store.iter_batches(32, shuffle=False))
    total = sum(b.shape[0] for b in batches)
    assert total == 100


def test_store_mean():
    acts = torch.randn(50, 4)
    store = ActivationStore(acts, scale=None)
    assert torch.allclose(store.mean(), acts.mean(dim=0))
