"""Multi-scale classification probe by granularity (§4.5 compressibility).

The paper's §4.5 compressibility test asks how much class information survives at
each granularity: train a linear 1000-way probe on the subtree-aggregated
post-ReLU activations at level ``h`` (``2**h`` features) and report val accuracy.
This module implements that, generalized to ANY feature builder so the same probe
can score three representations at matched feature count ``2**h``:

  * HaarSAE / flat-clustered: level-``h`` subtree-SUM of post-ReLU leaf activations
    (``2**h`` features) via :func:`sae_level_feature_fn`;
  * Matryoshka: first ``2**h`` atoms' post-ReLU activations (the prefix-``2**h``
    representation) via :func:`matryoshka_prefix_feature_fn`;
  * raw activations (the ``D``-dim baseline) via :func:`raw_feature_fn`.

This is the common ground for the Matryoshka comparison (the binary-tree metrics
of §4.2/§4.3 do not apply to Matryoshka). It also strengthens §4.5 itself by
turning the single-model compressibility table into a head-to-head curve.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F

from ..data import ActivationStore
from ..sae import TopKSAE
from .. import tree

# A feature builder maps a batch of (normalised) activations (B, D) on device to
# a feature matrix (B, F) on the same device.
FeatureFn = Callable[[torch.Tensor], torch.Tensor]


def raw_feature_fn() -> FeatureFn:
    return lambda batch: batch


def sae_level_feature_fn(model: TopKSAE, h: int, code: str = "dense") -> FeatureFn:
    """Level-``h`` subtree-SUM of leaf activations (``2**h`` features).

    ``code="dense"`` sums the post-ReLU pre-top-k ``t`` (the paper's §4.5 probe);
    ``code="sparse"`` sums the post-top-k code ``z`` the decoder actually uses.
    """
    d = model.d
    if code not in ("dense", "sparse"):
        raise ValueError(f"code must be 'dense' or 'sparse', got {code!r}")

    def fn(batch: torch.Tensor) -> torch.Tensor:
        t = model(batch).latents if code == "sparse" else model.encode_preacts(batch)[1]
        return tree.aggregate_to_level(t, d, h, reduce="sum")  # (B, 2**h)

    return fn


def matryoshka_prefix_feature_fn(model: TopKSAE, m: int) -> FeatureFn:
    """First ``m`` atoms' post-ReLU activations (``m`` features)."""
    def fn(batch: torch.Tensor) -> torch.Tensor:
        _, t = model.encode_preacts(batch)
        return t[:, :m]

    return fn


@torch.no_grad()
def _infer_n_features(store: ActivationStore, feature_fn: FeatureFn, device) -> int:
    for batch in store.iter_batches(64, shuffle=False, device=device):
        return int(feature_fn(batch).shape[1])
    raise ValueError("empty store")


def fit_and_eval_probe(
    train_store: ActivationStore,
    val_store: ActivationStore,
    num_classes: int,
    feature_fn: FeatureFn,
    *,
    device: torch.device | str = "cpu",
    epochs: int = 12,
    lr: float = 1e-3,
    batch_size: int = 4096,
    weight_decay: float = 0.0,
    seed: int = 0,
) -> dict:
    """Train a linear probe on ``feature_fn`` features; return val accuracy.

    Streams the feature builder over batches (so ``2**h``-feature representations
    at large ``h`` never materialise the full matrix). Mirrors the AdamW /
    cross-entropy recipe of :func:`haarsae.metrics.ablation.fit_linear_probe`.
    """
    if train_store.labels is None or val_store.labels is None:
        raise ValueError("level probe needs labels in the activation cache")
    torch.manual_seed(seed)
    F_dim = _infer_n_features(train_store, feature_fn, device)
    W = torch.zeros(num_classes, F_dim, device=device, requires_grad=True)
    b = torch.zeros(num_classes, device=device, requires_grad=True)
    opt = torch.optim.AdamW([W, b], lr=lr, weight_decay=weight_decay)

    tr_labels = train_store.labels.to(device)
    for _ in range(epochs):
        pos = 0
        for batch in train_store.iter_batches(batch_size, shuffle=False, device=device):
            bsz = batch.shape[0]
            lbl = tr_labels[pos:pos + bsz]
            pos += bsz
            logits = F.linear(feature_fn(batch), W, b)
            loss = F.cross_entropy(logits, lbl)
            opt.zero_grad()
            loss.backward()
            opt.step()

    va_labels = val_store.labels.to(device)
    correct, total, pos = 0, 0, 0
    with torch.no_grad():
        for batch in val_store.iter_batches(batch_size, shuffle=False, device=device):
            bsz = batch.shape[0]
            lbl = va_labels[pos:pos + bsz]
            pos += bsz
            pred = F.linear(feature_fn(batch), W, b).argmax(dim=1)
            correct += (pred == lbl).sum().item()
            total += bsz
    return {"n_features": F_dim, "val_acc": correct / total}
