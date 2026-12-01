"""Causal subtree-vs-random ablation selectivity (§4.5).

Ablating *all* active leaves inside the single dominant level-``h`` subtree is
compared with ablating the same number of active leaves chosen at random.

The dominant subtree is *by construction* the largest cluster of co-active
leaves, so a larger drop may be a property of correlation, not of HaarSAE's
*training*. The decisive test is therefore to run
this exact metric on the post-hoc-clustering control: if a flat SAE whose atoms
were merely *reordered* into correlation clusters shows the same selectivity,
then the result is about correlation, not the Haar tree.

Faithful to §4.5 we measure classification with a frozen linear 1000-way probe
on the ViT-S ``[CLS]`` token (a "raw CLS classifier"),
applied to the SAE reconstruction. We report, per level ``h`` (root-at-0):

  * ``acc_clean``  -- probe accuracy on the unablated SAE reconstruction;
  * ``drop_subtree`` / ``drop_random`` -- accuracy drop under the two ablations;
  * ``ratio`` -- ``drop_subtree / drop_random`` (the paper's 4.18x .. 9.53x);
  * ``atoms_ablated`` -- mean active leaves removed (matched across the two arms).

With ``matched_controls=True`` two further random controls match the subtree on
removed activation mass (``*_mass``) and on the norm of the removed decoded signal
(``*_norm``) instead of on atom count; ``capped_frac_*`` is the share of samples
where the rest of the top-k could not reach the target (all of it removed).
``ratio_uncapped_*`` repeats the comparison on the exactly-matched samples only;
that is the number to report, since capped samples favour the subtree arm.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..data import ActivationStore
from ..sae import TopKSAE
from .. import tree


@torch.no_grad()
def _accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return (logits.argmax(dim=1) == labels).float().mean().item()


def fit_linear_probe(
    train_store: ActivationStore,
    num_classes: int,
    *,
    device: torch.device | str = "cpu",
    epochs: int = 12,
    lr: float = 1e-3,
    batch_size: int = 4096,
    weight_decay: float = 0.0,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit a linear 1000-way probe on (normalised) activations -> (W, b).

    Matches the paper's §4.5 probe protocol (linear, AdamW, a few epochs). The
    same probe is reused to score every ablation arm, so only the *relative*
    drops matter and the probe need not be state of the art.
    """
    if train_store.labels is None:
        raise ValueError("probe needs labels in the activation cache")
    torch.manual_seed(seed)
    D = train_store.dim
    W = torch.zeros(num_classes, D, device=device, requires_grad=True)
    b = torch.zeros(num_classes, device=device, requires_grad=True)
    opt = torch.optim.AdamW([W, b], lr=lr, weight_decay=weight_decay)

    labels = train_store.labels.to(device)
    for _ in range(epochs):
        pos = 0
        # shuffle=False so labels line up with the contiguous batch slices
        for batch in train_store.iter_batches(batch_size, shuffle=False, device=device):
            bsz = batch.shape[0]
            lbl = labels[pos : pos + bsz]
            pos += bsz
            logits = F.linear(batch, W, b)
            loss = F.cross_entropy(logits, lbl)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return W.detach(), b.detach()


@torch.no_grad()
def _matched_removal(
    vals: torch.Tensor,       # (B, k) kept activation values (>= 0)
    dirs: torch.Tensor,       # (B, k, D) decoder atoms of the kept leaves
    eligible: torch.Tensor,   # (B, k) bool, atoms the control may remove
    order: torch.Tensor,      # (B, k) random removal order over positions
    target: torch.Tensor,     # (B,) amount to match
    by: str,                  # "mass" (sum of removed activations) | "norm" (||decoded removal||)
) -> tuple[torch.Tensor, torch.Tensor]:
    """Remove eligible atoms in random order until ``target`` is matched exactly.

    The last atom is removed fractionally so the match is exact; returns the
    per-atom removed fraction ``frac`` (B, k) in [0, 1] and a bool ``capped`` (B,)
    marking samples where removing every eligible atom still fell short.
    """
    B, k = vals.shape
    frac = torch.zeros_like(vals)
    got = torch.zeros(B, device=vals.device)
    r = torch.zeros(B, dirs.shape[-1], device=vals.device)  # decoded removal so far
    rows = torch.arange(B, device=vals.device)
    for j in range(k):
        p = order[:, j]
        v = vals[rows, p]
        ok = eligible[rows, p] & (got < target - 1e-9) & (v > 0)
        if by == "mass":
            f = ((target - got) / v.clamp(min=1e-12)).clamp(0, 1)
        else:
            w = v[:, None] * dirs[rows, p]                       # (B, D)
            a = (w * w).sum(1).clamp(min=1e-12)
            b = 2 * (r * w).sum(1)
            c = (r * r).sum(1) - target ** 2                     # < 0 while short
            f = ((-b + (b * b - 4 * a * c).clamp(min=0).sqrt()) / (2 * a)).clamp(0, 1)
        f = torch.where(ok, f, torch.zeros_like(f))
        frac[rows, p] = f
        if by == "mass":
            got = got + f * v
        else:
            r = r + f[:, None] * v[:, None] * dirs[rows, p]
            got = r.norm(dim=1)
    capped = got < target - 1e-4 * target.clamp(min=1.0)
    return frac, capped


@torch.no_grad()
def subtree_ablation_selectivity(
    model: TopKSAE,
    store: ActivationStore,
    probe: tuple[torch.Tensor, torch.Tensor],
    *,
    levels: list[int] | None = None,
    device: torch.device | str = "cpu",
    batch_size: int = 4096,
    seed: int = 0,
    matched_controls: bool = False,
) -> dict:
    """Subtree-vs-random ablation selectivity per level (§4.5).

    Returns ``{"acc_raw", "acc_clean_recon", "levels": {h: {...}}}``. ``acc_raw``
    is the probe on the raw activation (no SAE); ``acc_clean_recon`` is the probe
    on the unablated reconstruction (the paper's "SAE-reconstruction baseline").
    """
    if store.labels is None:
        raise ValueError("ablation metric needs labels in the activation cache")
    d = model.d
    if levels is None:
        # the paper's coarse->fine levels for the real d=13 run; a valid
        # coarse->fine spread for smaller d (smoke / tests).
        levels = [4, 6, 8, 10] if d >= 11 else sorted(
            {h for h in (max(1, d - 4), max(1, d - 3), max(1, d - 2), d - 1) if h >= 1}
        )
    W, b = probe
    W = W.to(device)
    b = b.to(device)
    labels = store.labels.to(device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    g_matched = torch.Generator(device="cpu").manual_seed(seed + 1)  # keeps g's stream unchanged

    # accumulators
    n_total = 0
    correct_raw = 0
    correct_clean = 0
    per_h = {
        h: {"correct_sub": 0, "correct_rand": 0, "atoms": 0.0, "n_active": 0,
            "correct_mass": 0, "correct_norm": 0, "capped_mass": 0, "capped_norm": 0,
            "atoms_mass": 0.0, "atoms_norm": 0.0}
        for h in levels
    }

    pos = 0
    for batch in store.iter_batches(batch_size, shuffle=False, device=device):
        bsz = batch.shape[0]
        lbl = labels[pos : pos + bsz]
        pos += bsz
        n_total += bsz

        out = model(batch)
        z = out.latents                  # (B, n_leaf) post-top-k code
        idx = out.topk_indices           # (B, k) active leaf indices
        vals = torch.gather(z, 1, idx)   # (B, k) kept activation values
        if matched_controls:
            dirs = model.W_dec.t()[idx]  # (B, k, D) atoms of the kept leaves

        correct_raw += (F.linear(batch, W, b).argmax(1) == lbl).sum().item()
        clean_logits = F.linear(out.recon, W, b)
        correct_clean += (clean_logits.argmax(1) == lbl).sum().item()

        for h in levels:
            n_sub = 1 << h
            sub_ids = tree.leaf_to_subtree_id(idx, d, h)  # (B, k)

            # dominant subtree per sample = most frequent subtree id among active
            onehot = torch.zeros(bsz, n_sub, device=device)
            onehot.scatter_add_(1, sub_ids, torch.ones_like(sub_ids, dtype=torch.float))
            dominant = onehot.argmax(dim=1)                       # (B,)
            mask_sub = sub_ids == dominant[:, None]               # (B, k)
            n_ablate = mask_sub.sum(dim=1)                        # (B,)

            # subtree ablation: zero the kept values inside the dominant subtree
            new_vals = vals * (~mask_sub)
            z_sub = z.clone().scatter_(1, idx, new_vals)
            sub_logits = F.linear(model.decode(z_sub), W, b)
            per_h[h]["correct_sub"] += (sub_logits.argmax(1) == lbl).sum().item()

            # random ablation: zero the same per-sample count of active leaves,
            # drawn from "the rest of the top-32" (§4.5 text) -- i.e. active leaves
            # NOT in the dominant subtree, so the two arms never remove the same
            # atom. We push dominant-subtree positions to the end of the random
            # ranking (+2 > any value in [0,1)) so they are selected last; with a
            # small dominant subtree (n_ablate << k) the picks are entirely from
            # the rest.
            rnd = torch.rand(bsz, model.k, generator=g).to(device)
            rnd = rnd + mask_sub.float() * 2.0
            order = rnd.argsort(dim=1)
            rank = torch.empty_like(order)
            rank.scatter_(1, order, torch.arange(model.k, device=device).expand(bsz, -1))
            mask_rand = rank < n_ablate[:, None]
            new_vals_r = vals * (~mask_rand)
            z_rand = z.clone().scatter_(1, idx, new_vals_r)
            rand_logits = F.linear(model.decode(z_rand), W, b)
            per_h[h]["correct_rand"] += (rand_logits.argmax(1) == lbl).sum().item()

            per_h[h]["atoms"] += float(n_ablate.sum().item())
            per_h[h]["n_active"] += bsz

            if matched_controls:
                # Magnitude-matched random controls: remove random
                # rest-of-top-k atoms until the removed activation mass, resp. the
                # norm of the removed decoded signal, equals the subtree's.
                removed = vals * mask_sub
                targets = {
                    "mass": removed.sum(1),
                    "norm": (removed.unsqueeze(-1) * dirs).sum(1).norm(dim=1),
                }
                ok_clean = clean_logits.argmax(1) == lbl
                ok_sub = sub_logits.argmax(1) == lbl
                for by, tgt in targets.items():
                    order = torch.rand(bsz, model.k, generator=g_matched).to(device).argsort(dim=1)
                    frac, capped = _matched_removal(vals, dirs, ~mask_sub, order, tgt, by)
                    z_m = z.clone().scatter_(1, idx, vals * (1 - frac))
                    ok_m = F.linear(model.decode(z_m), W, b).argmax(1) == lbl
                    rec = per_h[h]
                    rec[f"correct_{by}"] += ok_m.sum().item()
                    rec[f"capped_{by}"] += int(capped.sum().item())
                    rec[f"atoms_{by}"] += float(frac.sum().item())
                    # the same comparison restricted to samples where the match is exact
                    unc = ~capped
                    for key, ok in (("unc_n", unc), ("unc_clean", ok_clean & unc),
                                    ("unc_sub", ok_sub & unc), ("unc_m", ok_m & unc)):
                        rec[f"{key}_{by}"] = rec.get(f"{key}_{by}", 0) + int(ok.sum().item())

    acc_raw = correct_raw / n_total
    acc_clean = correct_clean / n_total
    levels_out: dict[int, dict[str, float]] = {}
    for h in levels:
        rec = per_h[h]
        acc_sub = rec["correct_sub"] / n_total
        acc_rand = rec["correct_rand"] / n_total
        drop_sub = acc_clean - acc_sub
        drop_rand = acc_clean - acc_rand
        levels_out[h] = {
            "sub_size": 1 << (d - h),
            "atoms_ablated": rec["atoms"] / rec["n_active"],
            "acc_subtree": acc_sub,
            "acc_random": acc_rand,
            "drop_subtree": drop_sub,
            "drop_random": drop_rand,
            "ratio": (drop_sub / drop_rand) if drop_rand > 1e-9 else float("inf"),
        }
        if matched_controls:
            for by in ("mass", "norm"):
                drop_m = acc_clean - rec[f"correct_{by}"] / n_total
                n_unc = max(rec.get(f"unc_n_{by}", 0), 1)
                du_sub = (rec.get(f"unc_clean_{by}", 0) - rec.get(f"unc_sub_{by}", 0)) / n_unc
                du_m = (rec.get(f"unc_clean_{by}", 0) - rec.get(f"unc_m_{by}", 0)) / n_unc
                levels_out[h].update({
                    f"drop_random_{by}": drop_m,
                    f"ratio_{by}": (drop_sub / drop_m) if drop_m > 1e-9 else float("inf"),
                    f"atoms_{by}": rec[f"atoms_{by}"] / rec["n_active"],
                    f"capped_frac_{by}": rec[f"capped_{by}"] / rec["n_active"],
                    # headline: exact-match samples only (capped ones bias toward the subtree)
                    f"drop_subtree_uncapped_{by}": du_sub,
                    f"drop_random_uncapped_{by}": du_m,
                    f"ratio_uncapped_{by}": (du_sub / du_m) if du_m > 1e-9 else float("inf"),
                })
    return {"acc_raw": acc_raw, "acc_clean_recon": acc_clean, "levels": levels_out}
