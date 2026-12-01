#!/usr/bin/env python
"""Extract and cache frozen base-model activations over ImageNet-1k (§4).

Following standard SAE practice, the base-model features are computed ONCE and
cached; the SAE then trains on the cached vectors. This produces ``train.pt`` and
``val.pt`` under ``--out``, each a dict ``{"acts": (N, D) float32,
"labels": (N,) long}``.

Two backbones (``--backbone``):

* ``timm`` (default): the paper's ViT-S/16
  ``vit_small_patch16_224.augreg_in21k_ft_in1k``, D=384. Tap point (see
  docs/implementation_notes.md): the [CLS] token after the final transformer block
  and final LayerNorm, i.e. ``forward_features(x)[:, 0]`` -- the representation
  the classifier head reads.

* ``clip``: an OpenAI CLIP image encoder via open_clip, tapping the pooled,
  projected image embedding ``encode_image(x)`` -- the SAME feature MSAE
  (arXiv:2502.20578) reconstructs, for a matched hierarchical-SAE comparison.
  ``ViT-B-16`` -> D=512, ``ViT-L-14`` -> D=768 (OpenAI weights). Uses CLIP's own
  eval preprocessing, not timm's.

Labels follow torchvision ``ImageFolder`` ordering (classes sorted by WNID). The
CLIP text embeddings (extract_clip_text.py) must use the SAME ordering.

Examples:
    # paper default (ViT-S/16, D=384)
    python scripts/extract_activations.py \
        --imagenet-dir $WORK_DIR/data/imagenet --out $WORK_DIR/data/imagenet_vit_s \
        --split both --batch-size 512 --num-workers 8

    # MSAE-matched CLIP image embeddings (ViT-B/16, D=512)
    python scripts/extract_activations.py \
        --imagenet-dir $WORK_DIR/data/imagenet --out $WORK_DIR/data/imagenet_clip_vit_b16 \
        --backbone clip --model ViT-B-16 --pretrained openai \
        --split both --batch-size 512 --num-workers 8
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def build_model_and_transform(model_name: str, device, backbone: str, pretrained: str):
    """Return ``(model, transform, featurize)``; ``featurize(x)->(B, D)``."""
    if backbone == "clip":
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained)
        model.eval().to(device)
        for p in model.parameters():
            p.requires_grad_(False)
        # Pooled, projected image embedding -- the feature MSAE reconstructs.
        return model, preprocess, lambda x: model.encode_image(x)

    import timm
    from timm.data import resolve_model_data_config, create_transform

    model = timm.create_model(model_name, pretrained=True, num_classes=0)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = resolve_model_data_config(model)
    transform = create_transform(**cfg, is_training=False)
    return model, transform, lambda x: extract_cls(model, x)


@torch.no_grad()
def extract_cls(model, x: torch.Tensor) -> torch.Tensor:
    """Return the [CLS] token (B, D) after the final norm.

    ``num_classes=0`` makes timm's ``forward_features`` return the token sequence
    (B, 1+num_patches, D) post-norm; index 0 is the class token.
    """
    feats = model.forward_features(x)
    if feats.dim() == 3:
        return feats[:, 0]  # CLS token (ViT)
    if feats.dim() == 4:
        # ConvNeXt spatial map (B,C,H,W): pre_logits gives global-pool -> final-norm
        # feature the classifier reads -- the analog of the ViT post-norm CLS tap.
        return model.forward_head(feats, pre_logits=True)
    # Some configs already pool; fall back to the pooled feature.
    return feats


@torch.no_grad()
def run_split(featurize, transform, root: Path, batch_size: int, num_workers: int,
              device, max_images: int | None) -> tuple[torch.Tensor, torch.Tensor]:
    from torchvision.datasets import ImageFolder
    from torch.utils.data import DataLoader

    ds = ImageFolder(str(root), transform=transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    acts_chunks, label_chunks, seen = [], [], 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        cls = featurize(x).float().cpu()
        acts_chunks.append(cls)
        label_chunks.append(y.clone())
        seen += x.shape[0]
        if seen % (batch_size * 20) == 0:
            print(f"  ... {seen} images")
        if max_images is not None and seen >= max_images:
            break
    return torch.cat(acts_chunks), torch.cat(label_chunks)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--imagenet-dir", required=True,
                   help="root with train/ and val/ subdirs (ImageFolder layout)")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="vit_small_patch16_224.augreg_in21k_ft_in1k",
                   help="timm model name, or open_clip name (e.g. ViT-B-16) if --backbone clip")
    p.add_argument("--backbone", default="timm", choices=["timm", "clip"],
                   help="timm: [CLS] token; clip: open_clip encode_image (MSAE-matched)")
    p.add_argument("--pretrained", default="openai", help="open_clip weights tag (clip only)")
    p.add_argument("--split", default="both", choices=["train", "val", "both"])
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--device", default=None)
    p.add_argument("--max-images", type=int, default=None, help="cap per split (debug)")
    args = p.parse_args()

    device = torch.device(args.device) if args.device else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    model, transform, featurize = build_model_and_transform(
        args.model, device, args.backbone, args.pretrained)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = ["train", "val"] if args.split == "both" else [args.split]
    for split in splits:
        root = Path(args.imagenet_dir) / split
        print(f"[extract] {split}: {root}")
        acts, labels = run_split(featurize, transform, root, args.batch_size,
                                 args.num_workers, device, args.max_images)
        torch.save({"acts": acts, "labels": labels}, out / f"{split}.pt")
        print(f"[extract] {split}: acts {tuple(acts.shape)} -> {out / f'{split}.pt'}")


if __name__ == "__main__":
    main()
