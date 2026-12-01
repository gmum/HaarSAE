#!/usr/bin/env python
"""Convert cached HaarSAE activations (.pt) to MSAE's .npy input format.

HaarSAE caches ``{train,val}.pt`` = ``{"acts": (N, D) float32, "labels": ...}``
and ``clip_text.pt`` = ``{"emb": (C, D), "names": [...]}``. MSAE
(github.com/WolodjaZ/MSAE, arXiv:2502.20578) loads via
``np.memmap(path, dtype="float32", shape=(N, D))`` and parses N, D from the
filename ``{dataset}_{model}_{split}_{modality}_{N}_{D}.npy``. Despite the
``.npy`` extension these are HEADERLESS raw float32 dumps -- memmap reads from
byte 0, so we must write with ``ndarray.tofile`` (NOT ``np.save``, whose ~128 B
header would be misread as data and overflow MSAE's norm computation).

This lets MSAE train on the SAME CLIP ViT-B/16 (or ViT-L/14) ImageNet activations
HaarSAE uses, for a matched FVU-vs-L0 comparison at nested level k=32, nleaf=8192.

FVU is a ratio (E||v-v_hat||^2 / E||v-v_bar||^2), invariant to global scaling and
mean-centering, so it stays comparable regardless of each toolkit's internal
activation normalization.

Example (after extraction):
    python scripts/pt_to_msae_npy.py \
        --pt-dir $DATA_ROOT/imagenet_clip_vit_b16 \
        --out-dir $DATA_ROOT/msae_npy --dataset imagenet --tag "ViT-B~16"
    # -> imagenet_ViT-B~16_train_image_1281166_512.npy
    #    imagenet_ViT-B~16_validation_image_50000_512.npy
    #    imagenet_ViT-B~16_validation_text_1000_512.npy  (from clip_text.pt)
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _load_matrix(pt_path: Path):
    import torch

    blob = torch.load(pt_path, map_location="cpu", weights_only=False)
    mat = blob["acts"] if "acts" in blob else blob["emb"]  # image vs text cache
    return mat.numpy().astype("float32")


def convert(pt_path: Path, out_dir: Path, dataset: str, tag: str,
            split: str, modality: str) -> Path:
    import numpy as np

    arr = np.ascontiguousarray(_load_matrix(pt_path))  # C-order for a correct raw dump
    n, d = arr.shape
    out = out_dir / f"{dataset}_{tag}_{split}_{modality}_{n}_{d}.npy"
    out.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(out)  # headerless raw float32, matching MSAE's np.memmap loader
    print(f"[convert] {pt_path.name} -> {out.name}  shape=({n}, {d})")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pt-dir", help="dir with train.pt / val.pt / clip_text.pt")
    p.add_argument("--out-dir")
    p.add_argument("--dataset", default="imagenet")
    p.add_argument("--tag", default="ViT-B~16", help="MSAE model tag (~ replaces /)")
    p.add_argument("--self-check", action="store_true", help="run offline sanity test and exit")
    args = p.parse_args()

    if args.self_check:
        _self_check()
        return
    if not args.pt_dir or not args.out_dir:
        p.error("--pt-dir and --out-dir are required (unless --self-check)")

    pt = Path(args.pt_dir)
    out = Path(args.out_dir)
    convert(pt / "train.pt", out, args.dataset, args.tag, "train", "image")
    convert(pt / "val.pt", out, args.dataset, args.tag, "validation", "image")
    text = pt / "clip_text.pt"
    if text.exists():
        convert(text, out, args.dataset, args.tag, "validation", "text")
    else:
        print(f"[convert] no {text.name}; skip text modality (pass -dm only if MSAE needs it)")


def _self_check() -> None:
    """Fabricate a tiny .pt, convert, assert the .npy shape and MSAE naming."""
    import tempfile

    import numpy as np
    import torch

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        acts = torch.randn(7, 512)
        torch.save({"acts": acts, "labels": torch.zeros(7, dtype=torch.long)}, d / "train.pt")
        out = convert(d / "train.pt", d / "out", "imagenet", "ViT-B~16", "train", "image")
        assert out.name == "imagenet_ViT-B~16_train_image_7_512.npy", out.name
        # headerless: byte size is exactly N*D*4, and MSAE's memmap read round-trips
        assert out.stat().st_size == 7 * 512 * 4, out.stat().st_size
        mm = np.memmap(out, dtype="float32", mode="r", shape=(7, 512))  # MSAE's exact call
        assert np.allclose(np.asarray(mm), acts.numpy(), atol=1e-6)
        del mm  # Windows cannot delete an open file
    print("[self-check] OK")


if __name__ == "__main__":
    main()
