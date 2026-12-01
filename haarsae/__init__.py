"""HaarSAE: a flat top-k sparse autoencoder shaped into a hierarchical
feature geometry by a single Haar-wavelet proximity loss on activation
profiles, applied under a reverse-anneal schedule.

Code for "HaarSAE: A Concept Is a Neighbourhood, Not an Atom" (AAAI 2027).

The public surface mirrors the paper's structure:

    TopKSAE          -- the flat top-k SAE (§3.1), unchanged from Gao et al. 2024
    haar_energy      -- the Haar-wavelet proximity loss (§3.2, eq. 6)
    node_profiles    -- zero-parameter per-node readout (§3.3, eq. 8)
    LambdaSchedule   -- the reverse-anneal schedule (§3.4)
"""

from .sae import TopKSAE
from .haar import haar_energy, node_profiles
from .schedule import LambdaSchedule
from .config import Config, load_config
from .cluster import cluster_flat_sae, permute_atoms, balanced_binary_order, random_permutation
from .concept_pyramid import concept_pyramid
from . import htree

__all__ = [
    "TopKSAE",
    "haar_energy",
    "node_profiles",
    "LambdaSchedule",
    "Config",
    "load_config",
    "cluster_flat_sae",
    "permute_atoms",
    "balanced_binary_order",
    "random_permutation",
    "concept_pyramid",
    "htree",
]
