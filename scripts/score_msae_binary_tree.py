#!/usr/bin/env python
"""Score an external MSAE (github.com/WolodjaZ/MSAE, arXiv:2502.20578) checkpoint
on HaarSAE's binary-tree structural axis -- the sibling correlation (§4.2) and
CLIP-semantic lift (§4.3) that Table tab:backbone-clip reports. Matryoshka's
prefix-nesting has no dyadic sibling relation, so the expected result is the
flat-SAE chance level (~0); this fills the "---" cells with measured nulls.

MSAE stores a different model than HaarSAE's TopKSAE, so we wrap its forward in
a shim exposing ``encode_preacts`` and reuse the *identical* metric functions
evaluate.py uses (no reimplementation, no divergence in metric definitions).

Load correctness is validated by a convention-free checksum: the mean
reconstruction cosine similarity must match MSAE's own reported
"Cosine Similarity Sparse" (passed via --expect-cos). If it does not, the script
aborts rather than report an unvalidated number.

MSAE checkpoint (from its load_model): a dict with
  'model'          : state_dict with encoder [D, L], decoder [L, D] (or absent
                     if tied), pre_bias [D], latent_bias [L]
  'mean_center'    : [D]      (self.mean;  x <- (x-mean)*scaling_factor)
  'scaling_factor' : scalar or [D]
  'target_norm'    : scalar   (informational)
Forward:  x=(x-mean)*sf ; x=x-pre_bias ; pre = x@encoder + latent_bias ;
          TopKReLU_k on pre ; recon_norm = z@decoder + pre_bias ; recon = recon_norm/sf + mean.

Example:
    python scripts/score_msae_binary_tree.py \
        --pth "$MSAE_DIR/8192_384_TopKReLU_32_RW_False_False_0.0_imagenet_ViT-S~16_train_image_1281167_384.pth" \
        --activations-dir "$DATA_ROOT/imagenet_vit_s" --k 32 \
        --expect-cos 0.8827 --out "$RUNS_DIR/msae_ext_vits"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from haarsae.data import ActivationStore, load_split
from haarsae.utils import get_device
from haarsae.metrics import (
    sibling_correlation_by_lca,
    compute_class_means,
    clip_semantic_lift,
)


class MSAEShim:
    """Replicates MSAE's encode/decode so the HaarSAE metric code can consume it.

    Exposes the minimal TopKSAE surface the metrics touch: ``encode_preacts``
    (returns signed pre-activation ``w`` and post-ReLU ``t``), ``n_leaf``, ``d``.
    """

    def __init__(self, ckpt: dict, device, k: int):
        state = ckpt["model"] if "model" in ckpt else ckpt
        self.encoder = state["encoder"].to(device).float()            # [D, L]
        self.latent_bias = state["latent_bias"].to(device).float()    # [L]
        self.pre_bias = state["pre_bias"].to(device).float()          # [D]
        self.decoder = (
            state["decoder"].to(device).float() if "decoder" in state and state["decoder"] is not None
            else None
        )                                                             # [L, D] or tied
        self.input_dim, self.n_leaf = self.encoder.shape
        self.k = k

        # normalization constants (SAE wrapper); default to identity if absent.
        mean = ckpt.get("mean_center", ckpt.get("mean"))
        sf = ckpt.get("scaling_factor")
        self.mean = (torch.as_tensor(mean, dtype=torch.float32, device=device)
                     if mean is not None else torch.zeros(self.input_dim, device=device))
        self.sf = (torch.as_tensor(sf, dtype=torch.float32, device=device)
                   if sf is not None else torch.tensor(1.0, device=device))

        d = self.n_leaf.bit_length() - 1
        self.d = d
        self.is_power_of_two = (1 << d) == self.n_leaf

    def _normalize(self, v: torch.Tensor) -> torch.Tensor:
        return (v - self.mean) * self.sf

    @torch.no_grad()
    def encode_preacts(self, v: torch.Tensor):
        x = self._normalize(v) - self.pre_bias
        w = x @ self.encoder + self.latent_bias   # [B, L] signed pre-activation
        t = F.relu(w)
        return w, t

    @torch.no_grad()
    def reconstruct(self, v: torch.Tensor):
        """Returns (x_norm, recon_norm, recon_orig).

        MSAE computes reconstruction in its *normalized* space and reports
        "Cosine Similarity Sparse" there, so the load checksum must compare
        x_norm vs recon_norm -- not the original-space vectors, whose cosine is
        inflated for anisotropic (CLIP) backbones by the shared mean component.
        """
        x_norm = self._normalize(v)                # (v - mean) * sf
        w, _ = self.encode_preacts(v)
        vals, idx = torch.topk(w, self.k, dim=-1)
        z = torch.zeros_like(w)
        z.scatter_(-1, idx, F.relu(vals))          # TopKReLU: ReLU on the kept k
        dec = self.decoder if self.decoder is not None else self.encoder.t()
        recon_norm = z @ dec + self.pre_bias
        recon_orig = recon_norm / self.sf + self.mean
        return x_norm, recon_norm, recon_orig


@torch.no_grad()
def recon_cosine(shim: MSAEShim, store: ActivationStore, device, batch_size: int):
    """Mean reconstruction cosine in normalized space (MSAE's convention) and
    in original space. Returns (cos_norm, cos_raw)."""
    sn = sr = 0.0
    n = 0
    for batch in store.iter_batches(batch_size, shuffle=False, device=device):
        x_norm, recon_norm, recon_orig = shim.reconstruct(batch)
        sn += float(F.cosine_similarity(x_norm, recon_norm, dim=-1).sum())
        sr += float(F.cosine_similarity(batch, recon_orig, dim=-1).sum())
        n += batch.shape[0]
    return sn / n, sr / n


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pth", required=True, help="MSAE checkpoint path")
    p.add_argument("--activations-dir", required=True, help="matching activation cache (val.pt, clip_text.pt)")
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--expect-cos", type=float, default=None,
                   help="MSAE's reported Cosine Similarity Sparse (load checksum)")
    p.add_argument("--cos-tol", type=float, default=0.02)
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    device = get_device(args.device)
    ckpt = torch.load(args.pth, map_location="cpu", weights_only=False)
    shim = MSAEShim(ckpt, device, args.k)
    print(f"[msae-score] {Path(args.pth).name}")
    print(f"[msae-score] L={shim.n_leaf} D={shim.input_dim} d={shim.d} "
          f"tied={shim.decoder is None} sf_scalar={shim.sf.ndim == 0}")

    acts, labels = load_split(args.activations_dir, "val")
    if acts.shape[1] != shim.input_dim:
        raise SystemExit(f"[abort] cache D={acts.shape[1]} != MSAE input_dim {shim.input_dim}")
    store = ActivationStore(acts, labels, scale=None)  # raw acts; shim applies MSAE norm

    # ---- load checksum: normalized-space recon cosine vs MSAE's value ---------
    cos_norm, cos_raw = recon_cosine(shim, store, device, args.batch_size)
    print(f"[msae-score] recon cosine: normalized {cos_norm:.4f} | raw {cos_raw:.4f}"
          + (f"  (MSAE reported {args.expect_cos:.4f})" if args.expect_cos is not None else ""))
    if args.expect_cos is not None and abs(cos_norm - args.expect_cos) > args.cos_tol:
        raise SystemExit(f"[abort] normalized cosine {cos_norm:.4f} != expected "
                         f"{args.expect_cos:.4f} (tol {args.cos_tol}); load/normalization "
                         f"likely wrong -- not reporting metrics.")

    if not shim.is_power_of_two:
        raise SystemExit(f"[abort] L={shim.n_leaf} is not 2^d; binary-tree metrics undefined "
                         f"(e.g. the 8191-latent ConvNeXt-L checkpoint). Skip this backbone.")

    # ---- the shared-axis metrics (identical funcs as evaluate.py) -------------
    depths = list(range(shim.d - 1, max(shim.d - 6, -1), -1))
    sib = sibling_correlation_by_lca(shim, store, device=device,
                                     batch_size=args.batch_size, depths=depths)

    clip_path = Path(args.activations_dir) / "clip_text.pt"
    report = {"pth": args.pth, "recon_cosine_norm": cos_norm, "recon_cosine_raw": cos_raw,
              "expect_cos": args.expect_cos, "n_leaf": shim.n_leaf, "d": shim.d,
              "sibling_corr": {str(h): v for h, v in sib.items()}}
    if clip_path.exists() and labels is not None:
        blob = torch.load(clip_path, map_location="cpu", weights_only=False)
        clip_emb = blob["emb"]
        M_relu, M_signed = compute_class_means(shim, store, clip_emb.shape[0],
                                               device=device, batch_size=args.batch_size)
        lift = clip_semantic_lift(M_relu, M_signed, clip_emb, shim.d, center=False)
        lift_c = clip_semantic_lift(M_relu, M_signed, clip_emb, shim.d, center=True)
        report["clip_lift"] = {str(h): v for h, v in lift.items()}
        report["clip_lift_centered"] = {str(h): v for h, v in lift_c.items()}
        print("[msae-score] sibling ReLU corr @ siblings = "
              f"{sib[shim.d - 1]['relu']:+.3f}")
        print("[msae-score] CLIP leaf lift  raw | centered = "
              f"{lift[0]['relu_lift']:+.3f} | {lift_c[0]['relu_lift']:+.3f}")
    else:
        print(f"[msae-score] no clip_text.pt or labels; skipped CLIP lift")

    out_dir = Path(args.out) if args.out else Path(args.pth).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "msae_binary_tree.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[msae-score] wrote {out_path}")


if __name__ == "__main__":
    main()
