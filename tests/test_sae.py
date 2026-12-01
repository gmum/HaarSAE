import torch

from haarsae.sae import TopKSAE
from haarsae.train import reconstruction_loss


def test_forward_shapes_and_topk():
    torch.manual_seed(0)
    model = TopKSAE(d=5, k=4, input_dim=16)
    v = torch.randn(8, 16)
    out = model(v)
    assert out.recon.shape == (8, 16)
    assert out.act.shape == (8, 32)
    assert out.latents.shape == (8, 32)
    assert out.topk_indices.shape == (8, 4)
    # exactly k non-zeros per sample in the sparse code
    nnz = (out.latents != 0).sum(dim=1)
    assert torch.all(nnz <= 4)  # <= k (could be < k if ties at zero)
    # post-ReLU activation is non-negative
    assert torch.all(out.act >= 0)


def test_decoder_unit_norm_after_normalize():
    model = TopKSAE(d=4, k=2, input_dim=8)
    # perturb decoder, then renormalise
    with torch.no_grad():
        model.W_dec.mul_(3.7)
    model.normalize_decoder_()
    norms = model.W_dec.norm(dim=0)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_parallel_grad_removal_orthogonal():
    model = TopKSAE(d=4, k=2, input_dim=8)
    model.normalize_decoder_()
    model.W_dec.grad = torch.randn_like(model.W_dec)
    model.remove_decoder_parallel_grad()
    # remaining grad should be orthogonal to each (unit) atom
    par = (model.W_dec.grad * model.W_dec).sum(dim=0)
    assert torch.allclose(par, torch.zeros_like(par), atol=1e-5)


def test_reconstruction_improves():
    torch.manual_seed(0)
    model = TopKSAE(d=6, k=8, input_dim=16)
    data = torch.randn(256, 16)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    first, last = None, None
    for step in range(60):
        out = model(data)
        loss = reconstruction_loss(data, out.recon)
        opt.zero_grad()
        loss.backward()
        model.remove_decoder_parallel_grad()
        opt.step()
        model.normalize_decoder_()
        if step == 0:
            first = loss.item()
        last = loss.item()
    assert last < first
