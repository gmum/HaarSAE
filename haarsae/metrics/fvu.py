"""Leaf-level reconstruction quality (§4.1).

FVU (fraction of variance unexplained). We report two conventions:

* ``fvu`` -- population FVU, the paper's definition:

      FVU = E||v - vhat||^2 / E||v - vbar||^2

  with ``vbar`` the mean activation over the evaluation set. The paper reports
  this on the 50,000-image held-out val embeddings.

* ``fvu_msae`` -- the per-sample variance-ratio used by MSAE
  (github.com/WolodjaZ/MSAE, arXiv:2502.20578; their ``metrics.explained_variance``,
  which despite its name returns FVU):

      fvu_msae = mean_i [ Var_feat(v_i - vhat_i) / Var_feat(v_i) ]

  where ``Var_feat`` is the variance across the feature axis of one sample. This
  column exists purely so a HaarSAE-vs-MSAE FVU comparison uses ONE identical
  formula on both models; the two conventions typically agree to a few percent.
"""

from __future__ import annotations

import torch

from ..data import ActivationStore
from ..sae import TopKSAE


@torch.no_grad()
def compute_fvu(
    model: TopKSAE,
    store: ActivationStore,
    *,
    device: torch.device | str = "cpu",
    batch_size: int = 4096,
) -> dict[str, float]:
    """Return {"fvu", "fvu_msae", "mse", "active_per_sample"} on ``store``.

    ``fvu`` is the paper's population FVU (``vbar`` = mean over the evaluation
    activations; matches FVU = 1 - R^2). ``fvu_msae`` is MSAE's per-sample
    variance-ratio formula, for a definition-matched cross-method comparison.
    """
    model.eval()
    vbar = store.mean().to(device)

    sq_err = 0.0      # sum ||v - vhat||^2
    sq_var = 0.0      # sum ||v - vbar||^2
    ratio_sum = 0.0   # sum_i Var_feat(v_i - vhat_i) / Var_feat(v_i)   (MSAE)
    n = 0
    for batch in store.iter_batches(batch_size, shuffle=False, device=device):
        out = model(batch)
        sq_err += torch.sum((batch - out.recon) ** 2).item()
        sq_var += torch.sum((batch - vbar) ** 2).item()
        # MSAE's metrics.explained_variance: per-sample variance across features.
        # The (N-1) Bessel term cancels in the ratio, so unbiased var is fine.
        ratio_sum += ((batch - out.recon).var(dim=-1) / batch.var(dim=-1)).sum().item()
        n += batch.shape[0]

    fvu = sq_err / sq_var if sq_var > 0 else float("nan")
    return {
        "fvu": fvu,
        "fvu_msae": ratio_sum / n if n > 0 else float("nan"),
        "mse": sq_err / n,
        "active_per_sample": float(model.k),
    }
