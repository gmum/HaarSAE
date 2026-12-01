"""Small utilities: seeding, device selection, checkpoint I/O."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python / Torch. ``deterministic`` also pins cuDNN."""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def get_device(prefer: str | None = None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: str | Path, map_location: str | None = "cpu") -> dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=False)
