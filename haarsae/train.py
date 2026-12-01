"""HaarSAE training loop (§3.4 + §4 protocol).

Each step computes the plain reconstruction MSE of the flat top-k SAE plus
``lambda_t * L_Haar`` on the post-ReLU (pre-top-k) activations, with ``lambda_t``
following the reverse-anneal schedule. After ``loss.backward()`` we remove the
decoder-parallel gradient component and renormalise decoder columns to unit
norm, exactly as in Gao et al. At the reverse-anneal endpoint ``lambda_T = 0``
the objective is the plain flat-SAE reconstruction loss.

The loop is deliberately explicit (no Lightning/accelerate) so a reader can
audit every term against the paper.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import Config
from .data import ActivationStore, load_split, compute_norm_scale
from .haar import haar_energy
from .sae import TopKSAE
from .schedule import LambdaSchedule
from .utils import load_checkpoint, save_checkpoint, set_seed, get_device


@dataclass
class History:
    steps: list[int] = field(default_factory=list)
    recon: list[float] = field(default_factory=list)
    haar: list[float] = field(default_factory=list)
    lam: list[float] = field(default_factory=list)
    checkpoints: list[str] = field(default_factory=list)


def reconstruction_loss(v: torch.Tensor, vhat: torch.Tensor) -> torch.Tensor:
    """Per-coordinate reconstruction MSE: mean over both batch and the D dims.

    The paper writes the reconstruction term as ``E||v - vhat||^2`` (eq. 3) and
    treats ``lambda`` as a single *dimensionless* knob, with the Haar proximity
    *dominating* the loss early at ``lambda=4``. That is only self-consistent if
    the reconstruction term is on the same per-element scale as ``L_Haar`` (which
    is averaged over both the ``n_leaf-1`` sibling comparisons and the batch). A
    sum over the D=384 coordinates would make ``L_recon`` ~D times larger, so
    ``lambda*L_Haar`` would be ~lambda/D ~ 1% of the gradient and the hierarchy
    would never form (empirically confirmed: summing over D reproduced the flat
    baseline's FVU *and* its near-zero sibling structure). We therefore average
    over D as well. This is scale-free w.r.t. FVU (a ratio) and restores the
    regime the paper describes. See docs/implementation_notes.md."""
    return ((v - vhat) ** 2).mean()


def build_store(cfg: Config, split: str, scale: float | None) -> tuple[ActivationStore, float]:
    """Load a split and (for train) compute the E||x||=sqrt(D) scale."""
    acts, labels = load_split(cfg.data.activations_dir, split)
    if cfg.data.normalize_norm and scale is None:
        scale = compute_norm_scale(acts)
    store = ActivationStore(acts, labels, scale=scale if cfg.data.normalize_norm else None)
    return store, (scale if scale is not None else 1.0)


def train(cfg: Config, device: torch.device | str | None = None) -> tuple[TopKSAE, History]:
    set_seed(cfg.train.seed)
    device = torch.device(device) if device is not None else get_device()

    # --- data (train scale computed on train, reused for val/eval) ----------
    train_store, scale = build_store(cfg, "train", scale=None)

    # --- model --------------------------------------------------------------
    model = TopKSAE(
        d=cfg.model.d,
        k=cfg.model.k,
        input_dim=cfg.model.input_dim,
        normalize_decoder=cfg.model.normalize_decoder,
        decoder_parallel_grad_removal=cfg.model.decoder_parallel_grad_removal,
        tie_init=cfg.model.tie_init,
    ).to(device)
    if cfg.train.init_ckpt:
        state = load_checkpoint(cfg.train.init_ckpt)["model_state"]
        model.load_state_dict(state)
    else:
        model.init_b_pre(train_store.mean().to(device))

    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )

    steps_per_epoch = max(1, train_store.n // cfg.train.batch_size)
    total_steps = cfg.train.epochs * steps_per_epoch
    schedule = LambdaSchedule(
        mode=cfg.lam.mode,
        lambda_0=cfg.lam.lambda_0,
        lambda_T=cfg.lam.lambda_T,
        total_steps=total_steps,
    )

    # Dead-latent bookkeeping (only used if AuxK is enabled).
    steps_since_fired = torch.zeros(model.n_leaf, dtype=torch.long, device=device)

    history = History()
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(cfg.train.seed)

    step = 0
    t0 = time.time()
    if cfg.train.init_ckpt:  # starting point, so the sweep includes epoch 0
        _save(model, cfg, scale, 0, 0, total_steps, out_dir / "epoch0000.pt")
    for epoch in range(cfg.train.epochs):
        model.train()
        for batch in train_store.iter_batches(
            cfg.train.batch_size, shuffle=True, device=device,
            drop_last=True, generator=gen,
        ):
            lam = schedule.value(step)

            out = model(batch)
            recon = reconstruction_loss(batch, out.recon)
            haar = haar_energy(out.act, cfg.lam.alpha)  # post-ReLU, pre-top-k profiles
            loss = recon + lam * haar

            if cfg.train.auxk_enabled:
                loss = loss + cfg.train.auxk_coef * _auxk_loss(
                    model, batch, out, steps_since_fired, cfg
                )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if model.decoder_parallel_grad_removal:
                model.remove_decoder_parallel_grad()
            opt.step()
            model.normalize_decoder_()

            # update dead-latent counters
            with torch.no_grad():
                steps_since_fired += 1
                fired = out.topk_indices.reshape(-1).unique()
                steps_since_fired[fired] = 0

            if step % cfg.train.log_every == 0:
                history.steps.append(step)
                history.recon.append(float(recon.item()))
                history.haar.append(float(haar.item()))
                history.lam.append(float(lam))
            step += 1

        if (epoch + 1) % cfg.train.checkpoint_every == 0 or (epoch + 1) == cfg.train.epochs:
            ckpt = out_dir / f"epoch{epoch + 1:04d}.pt"
            _save(model, cfg, scale, epoch + 1, step, total_steps, ckpt)
            history.checkpoints.append(str(ckpt))

    # Always write a `last.pt` pointer.
    _save(model, cfg, scale, cfg.train.epochs, step, total_steps, out_dir / "last.pt")
    history_path = out_dir / "history.pt"
    torch.save(history.__dict__, history_path)
    print(f"[train] done in {time.time() - t0:.1f}s, {step} steps -> {out_dir}")
    return model, history


def _save(model: TopKSAE, cfg: Config, scale: float, epoch: int, step: int,
          total_steps: int, path) -> None:
    save_checkpoint(
        path,
        {
            "model_state": model.state_dict(),
            "config": cfg.to_dict(),
            "norm_scale": scale,
            "epoch": epoch,
            "step": step,
            "total_steps": total_steps,
        },
    )


def _auxk_loss(
    model: TopKSAE,
    batch: torch.Tensor,
    out,
    steps_since_fired: torch.Tensor,
    cfg: Config,
) -> torch.Tensor:
    """Optional AuxK dead-latent loss (Gao et al.), default OFF.

    Reconstructs the residual ``e = v - vhat`` using the top-``auxk_k`` *dead*
    latents (those unfired for ``auxk_dead_steps`` steps). Recovers dead atoms;
    not used for the headline numbers (the paper states plain reconstruction).
    """
    dead = steps_since_fired >= cfg.train.auxk_dead_steps
    if dead.sum() == 0:
        return batch.new_zeros(())
    residual = (batch - out.recon).detach()
    t = out.act
    t_dead = t.masked_fill(~dead.unsqueeze(0), 0.0)
    kk = min(cfg.train.auxk_k, int(dead.sum().item()))
    vals, idx = torch.topk(t_dead, kk, dim=-1)
    z = torch.zeros_like(t)
    z.scatter_(-1, idx, vals)
    e_hat = F.linear(z, model.W_dec)  # no bias (reconstructing a residual)
    return ((residual - e_hat) ** 2).sum(dim=1).mean()
