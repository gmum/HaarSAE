"""Cached-activation loading and the input normalisation of §4.

Following standard SAE practice (Gao et al., Bricken et al., Templeton et al.),
the ViT-S [CLS] activations are extracted *once* and the SAE trains on the
cached vectors -- no augmentations, no per-epoch forward passes through the
base model. That cache reuse is what makes 800-epoch training affordable.

Cache format (produced by scripts/extract_activations.py and
scripts/make_synthetic.py): a ``.pt`` file per split holding a dict::

    {"acts": FloatTensor (N, D), "labels": LongTensor (N,) | None}

Input normalisation (§4): inputs are scaled so the *mean* L2 norm equals
``sqrt(D)``. The scale is computed on the training split and applied identically
to validation -- a single global scalar, exactly as the paper specifies
(``E||x||_2 = sqrt(D)``).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterator, Optional

import torch


def load_split(activations_dir: str | Path, split: str) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Load ``{split}.pt`` -> (acts (N, D) float32, labels (N,) long | None)."""
    path = Path(activations_dir) / f"{split}.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"missing cached activations: {path}. Run scripts/extract_activations.py "
            f"(real) or scripts/make_synthetic.py (smoke) first."
        )
    blob = torch.load(path, map_location="cpu", weights_only=False)
    acts = blob["acts"].float()
    labels = blob.get("labels", None)
    if labels is not None:
        labels = labels.long()
    return acts, labels


def compute_norm_scale(acts: torch.Tensor) -> float:
    """Global scale ``s`` such that ``E||s * x||_2 = sqrt(D)``.

    ``s = sqrt(D) / mean_b ||x_b||_2``.
    """
    D = acts.shape[1]
    mean_norm = acts.norm(dim=1).mean().item()
    if mean_norm == 0:
        return 1.0
    return math.sqrt(D) / mean_norm


class ActivationStore:
    """In-memory store of (optionally normalised) activations + batch iterator.

    For ImageNet-1k the train cache is ~1.28M x 384 float32 (~2 GB) which fits
    in host RAM; we move batches to the device on the fly. Keeping it as one
    contiguous tensor and shuffling an index permutation is faster than a
    DataLoader for this fixed in-memory workload.
    """

    def __init__(
        self,
        acts: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        *,
        scale: Optional[float] = None,
    ) -> None:
        self.scale = 1.0 if scale is None else float(scale)
        self.acts = acts * self.scale if scale is not None else acts
        self.labels = labels

    @property
    def n(self) -> int:
        return self.acts.shape[0]

    @property
    def dim(self) -> int:
        return self.acts.shape[1]

    def mean(self) -> torch.Tensor:
        return self.acts.mean(dim=0)

    def iter_batches(
        self,
        batch_size: int,
        *,
        shuffle: bool = True,
        device: torch.device | str = "cpu",
        drop_last: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> Iterator[torch.Tensor]:
        n = self.n
        order = (
            torch.randperm(n, generator=generator)
            if shuffle
            else torch.arange(n)
        )
        last = n - (n % batch_size) if drop_last else n
        for start in range(0, last, batch_size):
            idx = order[start : start + batch_size]
            yield self.acts[idx].to(device, non_blocking=True)
