import torch

from haarsae.data import ActivationStore
from haarsae.sae import TopKSAE
from haarsae.matryoshka import MatryoshkaSAE, default_prefixes
from haarsae.metrics.level_probe import (
    fit_and_eval_probe, raw_feature_fn, sae_level_feature_fn,
    matryoshka_prefix_feature_fn,
)


def _labelled_store(d=4, D=16, n=256, n_classes=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    acts = torch.randn(n, D, generator=g)
    labels = torch.randint(0, n_classes, (n,), generator=g)
    centers = torch.randn(n_classes, D, generator=g) * 3.0
    acts = acts + centers[labels]
    return ActivationStore(acts, labels), n_classes


def test_sae_level_feature_count_matches_2_pow_h():
    store, n_classes = _labelled_store()
    model = TopKSAE(d=4, k=4, input_dim=16)
    res = fit_and_eval_probe(store, store, n_classes, sae_level_feature_fn(model, 2),
                             epochs=2)
    assert res["n_features"] == 4          # 2**2
    assert 0.0 <= res["val_acc"] <= 1.0


def test_matryoshka_prefix_feature_count():
    store, n_classes = _labelled_store()
    prefixes, ks = default_prefixes(n_leaf=16, k=4, n_levels=3)
    m = MatryoshkaSAE(d=4, k=4, input_dim=16, prefixes=prefixes, prefix_ks=ks)
    res = fit_and_eval_probe(store, store, n_classes,
                             matryoshka_prefix_feature_fn(m, 8), epochs=2)
    assert res["n_features"] == 8
    assert 0.0 <= res["val_acc"] <= 1.0


def test_raw_probe_learns_separable_classes():
    # planted class centers => a linear probe should beat chance comfortably.
    store, n_classes = _labelled_store(n=512, n_classes=4)
    res = fit_and_eval_probe(store, store, n_classes, raw_feature_fn(), epochs=15)
    assert res["val_acc"] > 0.5            # chance = 0.25
