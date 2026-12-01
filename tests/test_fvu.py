"""compute_fvu returns both the population FVU and MSAE's per-sample formula."""

import torch

from haarsae.data import ActivationStore
from haarsae.metrics import compute_fvu


class _FakeOut:
    def __init__(self, recon):
        self.recon = recon


class _FakeSAE:
    """Reconstructs v + fixed offset c, so FVU is nonzero and hand-computable
    regardless of how the store batches the data."""

    k = 32

    def __init__(self, c):
        self._c = c

    def eval(self):
        return self

    def __call__(self, batch):
        return _FakeOut(batch + self._c)


def _msae_explained_variance(v, vhat):
    # verbatim port of MSAE metrics.explained_variance (returns FVU)
    return ((v - vhat).var(dim=-1) / v.var(dim=-1)).mean().item()


def test_fvu_both_conventions():
    torch.manual_seed(0)
    N, D = 500, 64
    v = torch.randn(N, D)
    c = 0.3 * torch.randn(D)  # fixed per-feature offset added to every sample
    store = ActivationStore(v, labels=None, scale=None)
    model = _FakeSAE(c)

    out = compute_fvu(model, store, batch_size=128)

    # population FVU = sum||c||^2 (per sample) / sum||v - vbar||^2
    vbar = v.mean(0)
    fvu_ref = (N * (c**2).sum()).item() / ((v - vbar) ** 2).sum().item()
    assert abs(out["fvu"] - fvu_ref) < 1e-4, (out["fvu"], fvu_ref)

    # MSAE-formula FVU matches a direct port of their explained_variance
    assert abs(out["fvu_msae"] - _msae_explained_variance(v, v + c)) < 1e-4

    # the two conventions are close but not identical
    assert out["fvu"] != out["fvu_msae"]
