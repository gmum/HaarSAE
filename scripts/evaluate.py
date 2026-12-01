#!/usr/bin/env python
"""Evaluate a trained checkpoint: §4.1 FVU, §4.2 sibling correlation by LCA
depth, §4.3 CLIP semantic lift. Writes JSON + a markdown report mirroring the
paper's table layout.

Examples:
    python scripts/evaluate.py --ckpt runs/smoke/last.pt --activations-dir data/synth
    python scripts/evaluate.py --ckpt runs/haarsae_reverse/last.pt \
        --activations-dir data/imagenet_vit_s --clip data/imagenet_vit_s/clip_text.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from haarsae.data import ActivationStore, load_split
from haarsae.sae import TopKSAE
from haarsae.utils import load_checkpoint, get_device
from haarsae.metrics import (
    compute_fvu,
    sibling_correlation_by_lca,
    compute_class_means,
    clip_semantic_lift,
)


def md_table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join("---" for _ in headers) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--activations-dir", required=True)
    p.add_argument("--clip", default=None, help="path to clip_text.pt ({'emb','names'})")
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--out", default=None, help="output dir (default: alongside ckpt)")
    p.add_argument("--skip-clip", action="store_true")
    p.add_argument("--clip-levels", default="0,1,2,3",
                   help="comma-separated levels s (height above the leaf) for the "
                        "CLIP semantic lift, e.g. 0,1,2,3,4")
    args = p.parse_args()
    clip_levels = [int(x) for x in args.clip_levels.split(",") if x.strip() != ""]

    device = get_device(args.device)
    ckpt = load_checkpoint(args.ckpt)
    model = TopKSAE.from_checkpoint(ckpt, device)
    cfg = ckpt["config"]
    scale = ckpt.get("norm_scale", 1.0)
    depth = cfg["model"]["d"]

    acts, labels = load_split(args.activations_dir, "val")
    store = ActivationStore(acts, labels, scale=scale if cfg["data"]["normalize_norm"] else None)

    report: dict = {"ckpt": args.ckpt, "epoch": ckpt.get("epoch")}

    # ---- §4.1 FVU ----------------------------------------------------------
    fvu = compute_fvu(model, store, device=device, batch_size=args.batch_size)
    report["fvu"] = fvu
    print(f"[eval] FVU = {fvu['fvu']:.4f}  (MSAE-formula {fvu['fvu_msae']:.4f}; "
          f"active/sample = {fvu['active_per_sample']:.0f})")

    # ---- §4.2 sibling correlation by LCA depth -----------------------------
    top_depths = list(range(depth - 1, max(depth - 6, -1), -1))
    sib = sibling_correlation_by_lca(
        model, store, device=device, batch_size=args.batch_size, depths=top_depths
    )
    report["sibling_corr"] = {str(h): v for h, v in sib.items()}
    print("[eval] sibling correlation by LCA depth:")
    for h in top_depths:
        print(f"  depth {h:2d}: signed {sib[h]['signed']:+.3f}  relu {sib[h]['relu']:+.3f}"
              f"  ({sib[h]['n_pairs']} pairs)")

    # ---- §4.3 CLIP semantic lift ------------------------------------------
    if not args.skip_clip and labels is not None:
        clip_path = args.clip or str(Path(args.activations_dir) / "clip_text.pt")
        if Path(clip_path).exists():
            blob = torch.load(clip_path, map_location="cpu", weights_only=False)
            clip_emb = blob["emb"]
            num_classes = clip_emb.shape[0]
            M_relu, M_signed = compute_class_means(
                model, store, num_classes, device=device, batch_size=args.batch_size
            )
            # Report both the raw and the mean-centered (de-anisotropy) variant.
            # CLIP text embeddings are anisotropic, which compresses the raw
            # sibling-vs-random lift; centering is the standard fix.
            # See docs/implementation_notes.md.
            lift = clip_semantic_lift(M_relu, M_signed, clip_emb, depth,
                                      levels_from_leaf=clip_levels, center=False)
            lift_c = clip_semantic_lift(M_relu, M_signed, clip_emb, depth,
                                        levels_from_leaf=clip_levels, center=True)
            report["clip_lift"] = {str(h): v for h, v in lift.items()}
            report["clip_lift_centered"] = {str(h): v for h, v in lift_c.items()}
            print("[eval] CLIP semantic lift (h from leaf)   raw | centered:")
            for h in lift:
                print(f"  h={h}: relu lift {lift[h]['relu_lift']:+.3f} | "
                      f"{lift_c[h]['relu_lift']:+.3f}   "
                      f"signed {lift[h]['signed_lift']:+.3f} | {lift_c[h]['signed_lift']:+.3f}")
        else:
            print(f"[eval] no CLIP embeddings at {clip_path}; skipping §4.3")

    # ---- write outputs -----------------------------------------------------
    out_dir = Path(args.out) if args.out else Path(args.ckpt).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "eval.json", "w") as fh:
        json.dump(report, fh, indent=2)

    # markdown report
    lines = [f"# Evaluation report\n", f"checkpoint: `{args.ckpt}` (epoch {ckpt.get('epoch')})\n",
             "## §4.1 Leaf reconstruction\n",
             md_table(["FVU (population)", "FVU (MSAE formula)", "active/sample"],
                      [[f"{fvu['fvu']:.4f}", f"{fvu['fvu_msae']:.4f}",
                        f"{fvu['active_per_sample']:.0f}"]]),
             "\n## §4.2 Sibling correlation by LCA depth\n",
             md_table(["LCA depth", "n_pairs", "corr signed", "corr ReLU"],
                      [[h, sib[h]["n_pairs"], f"{sib[h]['signed']:+.3f}", f"{sib[h]['relu']:+.3f}"]
                       for h in top_depths])]
    if "clip_lift" in report:
        cl, clc = report["clip_lift"], report.get("clip_lift_centered", {})
        lines += ["\n## §4.3 CLIP semantic lift (h from leaf)\n",
                  "ReLU lift, raw vs mean-centered embeddings (see docs/implementation_notes.md):\n",
                  md_table(["h", "n_nodes", "ReLU lift (raw)", "ReLU lift (centered)",
                            "signed (raw)", "signed (centered)"],
                           [[h, v["n_nodes"], f"{v['relu_lift']:+.3f}",
                             f"{clc.get(h, {}).get('relu_lift', float('nan')):+.3f}",
                             f"{v['signed_lift']:+.3f}",
                             f"{clc.get(h, {}).get('signed_lift', float('nan')):+.3f}"]
                            for h, v in cl.items()])]
    (out_dir / "eval_report.md").write_text("\n".join(lines) + "\n")
    print(f"[eval] wrote {out_dir/'eval.json'} and {out_dir/'eval_report.md'}")


if __name__ == "__main__":
    main()
