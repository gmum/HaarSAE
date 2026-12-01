"""Typed experiment configuration (dataclass schema + YAML loader).

We keep a typed dataclass schema (so the rest of the code has IDE/type support
and sane defaults) but drive runs from YAML files in ``configs/`` -- a YAML maps
1:1 onto these fields via :func:`load_config`. Unknown keys raise, so typos in a
config fail loudly rather than silently doing nothing.

The defaults here encode the paper's headline configuration (§4): d=13
(n_leaf=8192), k=32, batch 4096, AdamW lr=1e-3, 800 epochs, reverse-anneal
lambda 4 -> 0.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class ModelConfig:
    d: int = 13               # tree depth => n_leaf = 2**13 = 8192 atoms
    k: int = 32               # per-sample top-k sparsity
    input_dim: int = 384      # D: ViT-S [CLS] dimension
    normalize_decoder: bool = True
    decoder_parallel_grad_removal: bool = True  # Gao et al. (inferred default)
    tie_init: bool = True


@dataclass
class LambdaConfig:
    mode: str = "reverse"     # "reverse" | "forward" | "fixed"
    lambda_0: float = 4.0
    lambda_T: float = 0.0
    # Per-level weighting exponent of the Haar loss: 0 = eq. 6 (paper), 1 = tree-blind
    # orthonormal / level-balanced (ablation, see haar.haar_energy).
    alpha: float = 0.0


@dataclass
class TrainConfig:
    epochs: int = 800
    batch_size: int = 4096
    lr: float = 1e-3
    weight_decay: float = 0.0  # AdamW; Gao default 0 (inferred)
    seed: int = 0
    # AuxK dead-latent loss: OFF by default (the paper states plain
    # reconstruction MSE with no auxiliary term). Provided as an option because
    # without it large dictionaries can accumulate dead atoms.
    auxk_enabled: bool = False
    auxk_coef: float = 1.0 / 32.0
    auxk_k: int = 512          # number of dead latents used by the aux recon
    auxk_dead_steps: int = 200  # a latent is "dead" if unfired for this many steps
    # Checkpoint every N epochs (the paper checkpoints every 40 for the sweep).
    checkpoint_every: int = 40
    log_every: int = 50        # steps
    num_workers: int = 4
    amp: bool = False          # paper uses no bf16; keep fp32 by default
    # Start from a trained checkpoint's weights (continued-training experiments).
    # Optimizer state is not checkpointed, so AdamW restarts fresh.
    init_ckpt: Optional[str] = None


@dataclass
class DataConfig:
    # Directory holding cached activations: train.pt / val.pt, each a dict with
    # {"acts": (N, D) float tensor, "labels": (N,) long tensor or None}.
    activations_dir: str = "data/synth"
    # Target mean L2 norm of inputs: E||x||_2 = sqrt(D). Computed on train,
    # applied to both splits. None disables normalisation.
    normalize_norm: bool = True


@dataclass
class Config:
    name: str = "default"
    out_dir: str = "runs/default"
    model: ModelConfig = field(default_factory=ModelConfig)
    lam: LambdaConfig = field(default_factory=LambdaConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_SECTION_TYPES = {
    "model": ModelConfig,
    "lam": LambdaConfig,
    "train": TrainConfig,
    "data": DataConfig,
}


def _build_section(cls, data: dict[str, Any]):
    valid = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - valid
    if unknown:
        raise ValueError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**data)


def load_config(path: str | Path) -> Config:
    """Load a YAML config into a :class:`Config`.

    Use the CLI in ``scripts/train_sae.py`` for ergonomic nested overrides.
    """
    path = Path(path)
    with open(path) as fh:
        raw = yaml.safe_load(fh) or {}

    top_valid = {f.name for f in dataclasses.fields(Config)}
    unknown = set(raw) - top_valid
    if unknown:
        raise ValueError(f"unknown top-level config keys: {sorted(unknown)}")

    kwargs: dict[str, Any] = {}
    for key, value in raw.items():
        if key in _SECTION_TYPES:
            kwargs[key] = _build_section(_SECTION_TYPES[key], value or {})
        else:
            kwargs[key] = value

    return Config(**kwargs)
