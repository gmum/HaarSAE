#!/usr/bin/env python
"""H-tree, top-image and concept-pyramid figures.

One script, three modes:
  * `cross-class` : colour leaf dots at their H-tree positions by per-class top-k
                    activation rate. Cache + labels only,
                    NO image files.
  * `top9`        : top-9 activating val images per leaf, in a grid.
                    Needs `--imagenet-dir` (val images).
  * `pyramid`     : top-down concept-pyramid render of a subtree -- per-node top-1
                    image + class tag. Needs images.

Image index -> file path uses `torchvision ImageFolder(val_root).samples` in the
same `shuffle=False` order `extract_activations.py` used, so cache row i is
image i. (This reuses that ordering instead of storing a path index.)

Examples:
    python scripts/visualize.py cross-class --ckpt runs/r/last.pt \
        --activations-dir $ACT_DIR --classes 207,250,919 --out fig_classes.png
    python scripts/visualize.py top9 --ckpt runs/r/last.pt --activations-dir $ACT_DIR \
        --imagenet-dir $IMAGENET_DIR --leaves 2008,2009,2010 --out fig_top9.png
    python scripts/visualize.py pyramid --ckpt runs/r/last.pt --activations-dir $ACT_DIR \
        --imagenet-dir $IMAGENET_DIR --level 9 --pos 125 --depth 4 --out fig_pyr.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from haarsae.data import ActivationStore, load_split
from haarsae.sae import TopKSAE
from haarsae.utils import load_checkpoint, get_device
from haarsae import htree


def _store(args, ckpt):
    scale = ckpt.get("norm_scale", 1.0)
    normalize = ckpt["config"]["data"]["normalize_norm"]
    acts, labels = load_split(args.activations_dir, "val")
    return ActivationStore(acts, labels, scale=scale if normalize else None), labels


@torch.no_grad()
def _per_class_leaf_rate(model, store, device, batch_size):
    """(C, n_leaf) top-k membership rate per class."""
    C = int(store.labels.max().item()) + 1
    counts = torch.zeros(C, model.n_leaf, dtype=torch.float64)
    pos = 0
    for batch in store.iter_batches(batch_size, shuffle=False, device=device):
        idx = model(batch).topk_indices.cpu()
        lbl = store.labels[pos:pos + batch.shape[0]]
        pos += batch.shape[0]
        rows = lbl.repeat_interleave(idx.shape[1])
        counts.index_put_((rows, idx.reshape(-1)),
                          torch.ones(rows.numel(), dtype=torch.float64), accumulate=True)
    per_class_n = torch.bincount(store.labels, minlength=C).clamp(min=1).double()
    return (counts / per_class_n.unsqueeze(1)).float()


def _val_paths(imagenet_dir):
    from torchvision.datasets import ImageFolder
    return [p for p, _ in ImageFolder(str(Path(imagenet_dir) / "val")).samples]


def cross_class(args, model, store, device):
    import matplotlib.pyplot as plt
    classes = [int(c) for c in args.classes.split(",")]
    rate = _per_class_leaf_rate(model, store, device, args.batch_size)
    pos = htree.leaf_positions(model.d)
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(pos[:, 0], pos[:, 1], s=2, c="0.85")          # grey skeleton
    for j, c in enumerate(classes):
        on = (rate[c] >= args.threshold * rate[c].max().clamp(min=1e-9)).nonzero().flatten()
        ax.scatter(pos[on, 0], pos[on, 1], s=18, color=cmap(j % 10), label=f"class {c}", alpha=0.7)
    ax.set_aspect("equal"); ax.axis("off"); ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Per-class active leaves on the H-tree")
    fig.savefig(args.out, dpi=150, bbox_inches="tight"); print(f"[viz] wrote {args.out}")


@torch.no_grad()
def _leaf_top_images(model, store, leaves, k, device, batch_size):
    """Top-k val indices per leaf by post-ReLU activation. {leaf: LongTensor(k)}."""
    leaves = torch.tensor(leaves)
    vals = torch.full((len(leaves), 0), 0.0)
    chunks = []
    for batch in store.iter_batches(batch_size, shuffle=False, device=device):
        _, t = model.encode_preacts(batch)
        chunks.append(t[:, leaves].cpu())
    acts = torch.cat(chunks, dim=0)                          # (N, n_leaves)
    out = {}
    for i, leaf in enumerate(leaves.tolist()):
        out[leaf] = torch.topk(acts[:, i], min(k, acts.shape[0])).indices
    return out


def top9(args, model, store, device):
    import matplotlib.pyplot as plt
    from PIL import Image
    leaves = [int(x) for x in args.leaves.split(",")]
    paths = _val_paths(args.imagenet_dir)
    top = _leaf_top_images(model, store, leaves, 9, device, args.batch_size)
    fig, axes = plt.subplots(len(leaves), 9, figsize=(9 * 1.4, len(leaves) * 1.4))
    axes = axes.reshape(len(leaves), 9)
    for r, leaf in enumerate(leaves):
        for c, idx in enumerate(top[leaf].tolist()):
            axes[r, c].imshow(Image.open(paths[idx]).convert("RGB").resize((96, 96)))
            axes[r, c].axis("off")
        axes[r, 0].set_ylabel(f"leaf {leaf}", rotation=0, ha="right", va="center", fontsize=8)
    fig.suptitle("Top-9 activating val images per leaf")
    fig.savefig(args.out, dpi=150, bbox_inches="tight"); print(f"[viz] wrote {args.out}")


def pyramid(args, model, store, device):
    import matplotlib.pyplot as plt
    from PIL import Image
    from haarsae.concept_pyramid import concept_pyramid
    from haarsae.htree import level_offset
    from haarsae.metrics import fit_linear_probe

    probe = None
    if args.imagenet_dir and not args.no_tags:
        tr_acts, tr_labels = load_split(args.activations_dir, "train")
        scale = store.scale
        tr = ActivationStore(tr_acts, tr_labels, scale=scale if scale != 1.0 else None)
        C = int(torch.cat([tr_labels, store.labels]).max().item()) + 1
        probe = fit_linear_probe(tr, C, device=device, epochs=args.probe_epochs,
                                 batch_size=args.batch_size)
    cp = concept_pyramid(model, store, probe=probe, device=device, batch_size=args.batch_size)
    paths = _val_paths(args.imagenet_dir)

    h0, v0, depth = args.level, args.pos, args.depth
    rows = depth + 1
    width = 1 << depth
    fig, axes = plt.subplots(rows, width, figsize=(width * 1.2, rows * 1.4))
    axes = axes.reshape(rows, width)
    for ax in axes.flatten():
        ax.axis("off")
    for dh in range(rows):                       # relative depth below the subtree root
        h = h0 + dh
        n_here = 1 << dh
        span = width // n_here
        for j in range(n_here):
            v = v0 * n_here + j                  # absolute position at level h
            node = level_offset(h) + v
            ax = axes[dh, j * span + span // 2]
            ax.imshow(Image.open(paths[int(cp["top1_image"][node])]).convert("RGB").resize((80, 80)))
            if "class_tag" in cp:
                ax.set_title(f"c{int(cp['class_tag'][node])}", fontsize=6)
    fig.suptitle(f"Concept pyramid: subtree (level {h0}, pos {v0})")
    fig.savefig(args.out, dpi=150, bbox_inches="tight"); print(f"[viz] wrote {args.out}")


MODES = {"cross-class": cross_class, "top9": top9, "pyramid": pyramid}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=list(MODES))
    p.add_argument("--ckpt", required=True)
    p.add_argument("--activations-dir", required=True)
    p.add_argument("--imagenet-dir", default=None, help="needed for top9 / pyramid")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=4096)
    # cross-class
    p.add_argument("--classes", default="0,1,2")
    p.add_argument("--threshold", type=float, default=0.10)
    # top9
    p.add_argument("--leaves", default="0,1,2")
    # pyramid
    p.add_argument("--level", type=int, default=9)
    p.add_argument("--pos", type=int, default=0)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--no-tags", action="store_true", help="skip the probe class tags")
    p.add_argument("--probe-epochs", type=int, default=12)
    args = p.parse_args()

    if args.mode in ("top9", "pyramid") and not args.imagenet_dir:
        raise SystemExit(f"--imagenet-dir is required for mode '{args.mode}'")

    device = get_device(args.device)
    ckpt = load_checkpoint(args.ckpt)
    model = TopKSAE.from_checkpoint(ckpt, device)
    store, _ = _store(args, ckpt)
    MODES[args.mode](args, model, store, device)


if __name__ == "__main__":
    main()
