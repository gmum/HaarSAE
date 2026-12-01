#!/usr/bin/env python
"""Build CLIP text embeddings for the §4.3 semantic-alignment metric.

For each ImageNet class we embed the prompt "a photo of a {class_name}" with a
CLIP text encoder and L2-normalise. Output: ``clip_text.pt`` =
``{"emb": (num_classes, E), "names": [...]}`` (E=512 for ViT-B-32, matching the
paper's e_c in R^512).

CRITICAL ordering constraint: the activation labels come from torchvision
``ImageFolder`` (classes sorted by WNID). The text embeddings MUST be in the same
order. We therefore read the sorted WNID list from the ImageNet ``train/`` dir
and map each WNID to a human-readable name via a WNID->name JSON.

The WNID->name map: pass ``--wnid-map`` pointing to the standard
``imagenet_class_index.json`` (the torchvision/Keras file: {"0": ["n01440764",
"tench"], ...}); we invert it to WNID->name. If no map is given we fall back to
using the WNID string itself as the class name (runs, but semantically weaker).

Example:
    python scripts/extract_clip_text.py --imagenet-dir $WORK_DIR/data/imagenet \
        --wnid-map $WORK_DIR/data/imagenet_class_index.json \
        --out $WORK_DIR/data/imagenet_vit_s/clip_text.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def sorted_wnids(imagenet_dir: Path) -> list[str]:
    train = imagenet_dir / "train"
    wnids = sorted(d.name for d in train.iterdir() if d.is_dir())
    if not wnids:
        raise SystemExit(f"no class subdirs under {train}")
    return wnids


def wnid_to_name(wnid_map_path: str | None) -> dict[str, str]:
    if wnid_map_path is None or not Path(wnid_map_path).exists():
        if wnid_map_path:
            print(f"[clip] WARNING: wnid-map not found at {wnid_map_path}; "
                  f"falling back to WNID strings as class names.")
        return {}
    with open(wnid_map_path) as fh:
        idx = json.load(fh)  # {"0": ["n01440764", "tench"], ...}
    return {wnid: name.replace("_", " ") for wnid, name in idx.values()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--imagenet-dir", required=True)
    p.add_argument("--wnid-map", default=None, help="imagenet_class_index.json")
    p.add_argument("--out", required=True)
    p.add_argument("--clip-model", default="ViT-B-32")
    p.add_argument("--pretrained", default="openai")
    p.add_argument("--prompt", default="a photo of a {}")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    import open_clip

    device = torch.device(args.device) if args.device else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))

    wnids = sorted_wnids(Path(args.imagenet_dir))
    name_map = wnid_to_name(args.wnid_map)
    names = [name_map.get(w, w) for w in wnids]
    prompts = [args.prompt.format(n) for n in names]

    model, _, _ = open_clip.create_model_and_transforms(args.clip_model, pretrained=args.pretrained)
    model.eval().to(device)
    tokenizer = open_clip.get_tokenizer(args.clip_model)

    embs = []
    with torch.no_grad():
        for start in range(0, len(prompts), 256):
            toks = tokenizer(prompts[start : start + 256]).to(device)
            e = model.encode_text(toks)
            e = torch.nn.functional.normalize(e, dim=1)
            embs.append(e.cpu())
    emb = torch.cat(embs).float()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"emb": emb, "names": names}, out)
    print(f"[clip] {emb.shape[0]} classes, dim {emb.shape[1]} -> {out}")
    if not name_map:
        print("[clip] WARNING: no --wnid-map given; used WNID strings as names.")


if __name__ == "__main__":
    main()
