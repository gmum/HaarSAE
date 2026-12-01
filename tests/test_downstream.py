import torch

from haarsae.data import ActivationStore
from haarsae.sae import TopKSAE
from haarsae.metrics import (
    stability_by_level,
    fit_linear_probe,
    subtree_ablation_selectivity,
)


def _labelled_store(d=4, D=16, n=256, k=4, n_classes=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    acts = torch.randn(n, D, generator=g)
    labels = torch.randint(0, n_classes, (n,), generator=g)
    # make classes linearly separable-ish so the probe learns something
    centers = torch.randn(n_classes, D, generator=g) * 3.0
    acts = acts + centers[labels]
    return ActivationStore(acts, labels), n_classes


def test_stability_by_level_shapes_and_bounds():
    store, _ = _labelled_store()
    model = TopKSAE(d=4, k=4, input_dim=16)
    out = stability_by_level(model, store, levels=[4, 2], max_pairs_per_class=20)
    for h in (4, 2):
        rec = out[h]
        assert rec["n_subtrees"] == (1 << h)
        assert 0.0 <= rec["top1_match"] <= 1.0
        assert 0.0 <= rec["jaccard"] <= 1.0
        assert rec["n_pairs"] > 0


def test_ablation_runs_and_subtree_removes_at_least_as_many_atoms():
    store, n_classes = _labelled_store()
    model = TopKSAE(d=4, k=4, input_dim=16)
    probe = fit_linear_probe(store, n_classes, epochs=3)
    out = subtree_ablation_selectivity(model, store, probe, levels=[2, 3])
    assert 0.0 <= out["acc_clean_recon"] <= 1.0
    assert 0.0 <= out["acc_raw"] <= 1.0
    for h in (2, 3):
        rec = out["levels"][h]
        # dominant subtree contains >= 1 active leaf
        assert rec["atoms_ablated"] >= 1.0
        # drops are well-defined floats
        assert rec["drop_subtree"] == rec["drop_subtree"]  # not nan
        assert rec["drop_random"] == rec["drop_random"]
