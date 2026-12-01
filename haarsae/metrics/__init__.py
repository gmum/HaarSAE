"""Evaluation metrics for the HaarSAE results.

§4.1-§4.3 (headline) and §4.5 (downstream: stability, causal ablation). The
§4.5 metrics are tree-assignment dependent and are run both on HaarSAE's fixed
tree and on the post-hoc-clustering control (see ``haarsae/cluster.py`` and
``scripts/decisive_control.py``).
"""

from .fvu import compute_fvu
from .sibling_corr import sibling_correlation_by_lca
from .clip_semantic import compute_class_means, clip_semantic_lift, kernel_semantic_lift
from .stability import stability_by_level
from .ablation import fit_linear_probe, subtree_ablation_selectivity
from .level_probe import (
    fit_and_eval_probe,
    raw_feature_fn,
    sae_level_feature_fn,
    matryoshka_prefix_feature_fn,
)

__all__ = [
    "compute_fvu",
    "sibling_correlation_by_lca",
    "compute_class_means",
    "clip_semantic_lift",
    "kernel_semantic_lift",
    "stability_by_level",
    "fit_linear_probe",
    "subtree_ablation_selectivity",
    "fit_and_eval_probe",
    "raw_feature_fn",
    "sae_level_feature_fn",
    "matryoshka_prefix_feature_fn",
]
