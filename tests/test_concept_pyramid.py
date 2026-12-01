import torch

from haarsae.data import ActivationStore
from haarsae.sae import TopKSAE
from haarsae.htree import n_nodes, level_offset
from haarsae.concept_pyramid import (
    leaf_frequencies, node_prototypes, node_class_tags, concept_pyramid,
)
from haarsae.metrics import fit_linear_probe


def _store(d=3, D=12, n=256, n_classes=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, n_classes, (n,), generator=g)
    centers = torch.randn(n_classes, D, generator=g) * 3.0
    acts = torch.randn(n, D, generator=g) + centers[labels]
    return ActivationStore(acts, labels), n_classes


def test_freq_weighted_prototype_matches_manual():
    # d=2 (4 leaves). Set known encoder rows + leaf freqs, check one parent.
    model = TopKSAE(d=2, k=2, input_dim=3, tie_init=False)
    with torch.no_grad():
        model.W_enc.copy_(torch.tensor([[1., 0, 0], [0, 1., 0], [0, 0, 1.], [1., 1, 1]]))
        model.b_enc.zero_()
    freq = torch.tensor([0.1, 0.3, 0.0, 0.0])
    Wbar, bbar, nf = node_prototypes(model, freq)
    # parent of leaves 0,1 sits at level 1, position 0 -> id level_offset(1)+0
    parent = Wbar[level_offset(1) + 0]
    expect = (0.1 * model.W_enc[0] + 0.3 * model.W_enc[1]) / 0.4
    assert torch.allclose(parent, expect, atol=1e-6)
    assert Wbar.shape[0] == n_nodes(2) == 7
    assert torch.allclose(nf[level_offset(0)], torch.tensor(0.4))  # root freq = sum


def test_leaf_frequencies_bounds():
    store, _ = _store()
    model = TopKSAE(d=3, k=2, input_dim=12)
    f = leaf_frequencies(model, store)
    assert f.shape == (8,)
    assert (f >= 0).all() and (f <= 1).all()
    # k active per image, n_leaf=8 -> mean freq = k/n_leaf
    assert abs(f.mean().item() - 2 / 8) < 1e-6


def test_class_tags_and_driver():
    store, n_classes = _store()
    model = TopKSAE(d=3, k=2, input_dim=12)
    probe = fit_linear_probe(store, n_classes, epochs=3)
    out = concept_pyramid(model, store, probe=probe)
    assert out["Wbar"].shape[0] == n_nodes(3)
    assert out["top1_image"].min() >= 0 and out["top1_image"].max() < store.n
    assert out["class_tag"].shape == (n_nodes(3),)
    assert (out["class_mass"] >= 0).all() and (out["class_mass"] <= 1).all()
    assert out["class_tag"].max() < n_classes
