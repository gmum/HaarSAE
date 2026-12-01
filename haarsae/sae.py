"""The flat top-k sparse autoencoder (§3.1).

This is exactly the top-k SAE of Gao et al. (2024), with *no* modification --
HaarSAE adds nothing to the forward pass, decoder, or sparsity rule. The tree
and the Haar loss live entirely outside this module (see haar.py / train.py).

Forward pass (eqs. 1-2):
    xbar = v - b_pre
    w    = W_enc @ xbar + b_enc          # pre-activation
    t    = ReLU(w)                        # non-negative pre-top-k activation
    z    = TopK_k(t)                      # keep k largest entries, zero the rest
    vhat = W_dec @ z + b_pre

Decoder columns (the dictionary atoms) are renormalised to unit L2 norm after
every optimiser step. Following Gao et al., we also (optionally, default on)
remove the gradient component parallel to each decoder column before the
optimiser step, so the unit-norm constraint does not fight the update -- the
paper calls this "equivalent column normalisation".

Shapes:
    b_pre : (D,)
    W_enc : (n_leaf, D)        b_enc : (n_leaf,)
    W_dec : (D, n_leaf)        -- column j is atom j, a D-dim unit vector
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SAEOutput:
    """Container for a forward pass (keeps metric/eval code readable)."""

    recon: torch.Tensor       # (B, D) reconstruction vhat
    act: torch.Tensor         # (B, n_leaf) post-ReLU activation t (pre-top-k)
    latents: torch.Tensor     # (B, n_leaf) sparse code z (after top-k)
    topk_indices: torch.Tensor  # (B, k) indices of the kept atoms


class TopKSAE(nn.Module):
    def __init__(
        self,
        d: int,
        k: int,
        input_dim: int,
        *,
        normalize_decoder: bool = True,
        decoder_parallel_grad_removal: bool = True,
        tie_init: bool = True,
    ) -> None:
        """Args:
        d: tree depth; the dictionary has ``n_leaf = 2**d`` atoms.
        k: per-sample sparsity (number of active atoms kept by top-k).
        input_dim: activation dimension ``D`` (384 for ViT-S [CLS]).
        normalize_decoder: renormalise decoder columns to unit norm each step.
        decoder_parallel_grad_removal: project out the decoder-parallel gradient
            component before the optimiser step (Gao et al.).
        tie_init: initialise ``W_enc = W_dec.T`` (standard SAE init).
        """
        super().__init__()
        if k > (1 << d):
            raise ValueError(f"k={k} cannot exceed n_leaf=2**{d}={1 << d}")
        self.d = d
        self.k = k
        self.n_leaf = 1 << d
        self.input_dim = input_dim
        self.normalize_decoder = normalize_decoder
        self.decoder_parallel_grad_removal = decoder_parallel_grad_removal

        self.b_pre = nn.Parameter(torch.zeros(input_dim))
        self.b_enc = nn.Parameter(torch.zeros(self.n_leaf))
        # Decoder: column j = atom j. Init random then unit-norm columns.
        W_dec = torch.randn(input_dim, self.n_leaf)
        W_dec = F.normalize(W_dec, dim=0)
        self.W_dec = nn.Parameter(W_dec)
        # Encoder: tied to the decoder transpose by default.
        W_enc = W_dec.t().clone() if tie_init else torch.randn(self.n_leaf, input_dim)
        self.W_enc = nn.Parameter(W_enc)

    # ------------------------------------------------------------- factories
    @classmethod
    def from_checkpoint(cls, ckpt: dict, device=None) -> "TopKSAE":
        """Rebuild a model from a checkpoint dict (as saved by train.py)."""
        m = ckpt["config"]["model"]
        model = cls(
            d=m["d"], k=m["k"], input_dim=m["input_dim"],
            normalize_decoder=m["normalize_decoder"],
            decoder_parallel_grad_removal=m["decoder_parallel_grad_removal"],
            tie_init=m["tie_init"],
        )
        model.load_state_dict(ckpt["model_state"])
        if device is not None:
            model.to(device)
        model.eval()
        return model

    # ------------------------------------------------------------------ init
    @torch.no_grad()
    def init_b_pre(self, mean_activation: torch.Tensor) -> None:
        """Set the pre-bias to the dataset mean (standard SAE practice).

        ``mean_activation`` is the mean over the (normalised) training
        activations, shape ``(D,)``.
        """
        if mean_activation.shape != self.b_pre.shape:
            raise ValueError(
                f"mean shape {tuple(mean_activation.shape)} != {tuple(self.b_pre.shape)}"
            )
        self.b_pre.copy_(mean_activation.to(self.b_pre.device))

    # --------------------------------------------------------------- forward
    def encode_preacts(self, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(w, t)``: signed pre-activation and post-ReLU activation.

        Used by the Haar loss (needs ``t``) and the §4.2 correlation metric
        (needs both signed ``w`` and post-ReLU ``t``), without paying for the
        top-k / decode.
        """
        xbar = v - self.b_pre
        w = F.linear(xbar, self.W_enc, self.b_enc)  # (B, n_leaf)
        t = F.relu(w)
        return w, t

    def _topk(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-sample hard top-k on the post-ReLU activations."""
        values, indices = torch.topk(t, self.k, dim=-1)
        z = torch.zeros_like(t)
        z.scatter_(-1, indices, values)
        return z, indices

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return F.linear(z, self.W_dec, self.b_pre)  # (B, D)

    def forward(self, v: torch.Tensor) -> SAEOutput:
        _, t = self.encode_preacts(v)
        z, indices = self._topk(t)
        recon = self.decode(z)
        return SAEOutput(recon=recon, act=t, latents=z, topk_indices=indices)

    # ---------------------------------------------- decoder constraint hooks
    @torch.no_grad()
    def remove_decoder_parallel_grad(self) -> None:
        """Project out the component of ``W_dec.grad`` parallel to each atom.

        Call after ``loss.backward()`` and before ``optimizer.step()``. Keeps the
        update tangent to the unit sphere so the subsequent renorm is a small
        correction rather than a competing force (Gao et al.).
        """
        if self.W_dec.grad is None:
            return
        # atoms are columns; component of grad along each atom direction.
        atoms = self.W_dec  # (D, n_leaf), unit columns (approx)
        grad = self.W_dec.grad
        parallel = (grad * atoms).sum(dim=0, keepdim=True) * atoms
        grad.sub_(parallel)

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        """Renormalise decoder columns to unit L2 norm. Call after each step."""
        if self.normalize_decoder:
            self.W_dec.copy_(F.normalize(self.W_dec, dim=0))
