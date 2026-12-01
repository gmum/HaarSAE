# Results, controls and negative findings

This page covers results from after the paper was submitted, including controls
and tests where HaarSAE does not help. The numbers come from combined result
files. The per-seed files are not included in this repository.

**How to read the numbers**
- Unless noted, results are for ViT-S/16 over 5 seeds. "±" is a 95% t-interval.
  "Significant" means that the interval of the paired difference excludes 0.
- `haar_fixed`: HaarSAE with its own tree.
  `flat_clustered`: a flat SAE, clustered after training.
  `haar_clustered`: HaarSAE, clustered in the same way.
  `haar_random`: HaarSAE with its atoms in random order.
- **`haar_clustered` vs `flat_clustered` shows the effect of training**, because both
  get the same clustering.
- `h` is the tree level counted from the root; a level-h subtree holds 2^(13−h) atoms.
  `s` counts from the leaves, and `s = 0` compares sibling atoms.

## Summary

- **Training makes the dictionary easier to organise.** With the same clustering,
  HaarSAE has a higher CLIP lift and WordNet lift than a flat SAE at every level tested (s = 0–3).
- **HaarSAE's own tree captures local structure only.** Its semantic lift is strong
  for siblings, weaker one level up and close to zero after that. Above the lowest
  levels, a tree built by clustering is better.
- **The accuracy of a 256-feature probe does not come from the tree.** Random groups
  of the same atoms do slightly better with 256 and 1024 features. The tree helps
  only with fewer features (16 and 64).
- **In most downstream tests, HaarSAE does not clearly help.** In one (absorption),
  it does worse. Label propagation is a partial exception.

## Semantic lift with the same clustering

Centred CLIP lift between siblings (s = 0):

| Model | Dense code | Sparse code |
|---|---|---|
| `haar_fixed` | 0.621 ± 0.014 | 0.730 ± 0.006 |
| `flat_clustered` | 0.524 ± 0.004 | 0.517 ± 0.004 |
| `haar_clustered` | 0.607 ± 0.012 | 0.694 ± 0.006 |

`haar_clustered − flat_clustered` (all significant):

| Code | s=0 | s=1 | s=2 | s=3 |
|---|---|---|---|---|
| dense | +0.083 | +0.077 | +0.070 | +0.037 |
| sparse | +0.178 | +0.155 | +0.134 | +0.084 |

- On its own tree, HaarSAE's dense lift is 0.62, 0.39, 0.09 and about 0 for s = 0–3.
- About 14% of HaarSAE atoms (1,129 ± 102) never enter the top-32 on the validation
  set, against none for the flat SAE. The sparse lift leaves out pairs that include
  them, so **the dense and sparse values cover different atoms and cannot be
  compared directly**.
- Reconstruction is close but not identical: FVU is 0.210 for HaarSAE and 0.208 for the flat SAE.

**Without CLIP (WordNet Wu-Palmer similarity, sparse code):**

| Model | s=0 | s=1 | s=2 | s=3 |
|---|---|---|---|---|
| `haar_fixed` | 0.221 | 0.143 | 0.024 | 0.004 |
| `flat_clustered` | 0.155 | 0.161 | 0.159 | 0.165 |
| `haar_clustered` | 0.221 | 0.225 | 0.214 | 0.203 |

`haar_clustered` beats `flat_clustered` at every level in both codes, and every
difference is significant. `haar_fixed` beats `flat_clustered` only at s = 0
(+0.066 ± 0.002 in the sparse code). From s = 1 up, it is worse.

**ViT-B/16 (3 seeds):** only some of the results hold.
- **Sparse lift** is higher for `haar_clustered` at every level (+0.102, +0.087,
  +0.074, +0.024). **Dense lift** is significantly higher only at s = 0 (+0.058 ± 0.029) and s = 1.
- **Stability** is significantly better at h = 4–13, but not at h = 2–3.
- **Ablation:** no significant difference with the control used in the paper. With the
  stricter control in `paired_eval.py`, HaarSAE is better at h = 8 and 10 only.
- FVU is 0.215 for HaarSAE and 0.211 for the flat SAE.

## Probes with random grouping

Accuracy of a linear probe on subtree sums (dense code):

| Features | `haar_fixed` | `haar_random` | Flat SAE, original order | `flat_clustered` |
|---|---|---|---|---|
| 16 | 0.168 | 0.091 | 0.090 | 0.106 |
| 64 | 0.608 | 0.546 | 0.525 | 0.394 |
| 256 | 0.732 | 0.733 | 0.720 | 0.676 |
| 1024 | 0.773 | 0.780 | 0.774 | 0.765 |

- `haar_fixed − haar_random`: +0.077 ± 0.007 with 16 features, +0.061 ± 0.005 with
  64, −0.002 ± 0.001 with 256, and −0.007 with 1024 (interval below ±0.001). All four
  are significant.
- With 64 to 1024 features, `flat_clustered` does worse than random groups. **Comparing
  only with `flat_clustered` makes the tree look more useful than it is.**

## Ablation with matched controls

Accuracy drop from removing HaarSAE's most active subtree, divided by the drop from
removing random active atoms:

| h (atoms) | Same number of atoms | Same activation mass | Same decoded norm |
|---|---|---|---|
| 4 (512) | 3.49× | 4.60× | 2.70× |
| 6 (128) | 6.02× | 7.86× | 3.78× |
| 8 (32) | 7.86× | 9.82× | 4.07× |
| 10 (8) | 9.97× | 11.93× | 4.44× |

- The mass and norm columns leave out samples that cannot be matched: at most 0.7%
  for mass and 8.8–10.0% for norm. The first column includes every sample.
- Subtrees still matter more than random atoms. Matching the decoded norm lowers the
  ratio by 23% at h = 4 and by 55% at h = 10, so **part of the effect comes from the
  size of the removed signal**. This shows that atoms active together carry class
  evidence. It does not show that a subtree is a causal concept.
- With the same clustering and number of atoms, HaarSAE's ratio is higher than the
  flat SAE's at h = 8 and 10, not significantly different at h = 6, and **lower at h = 4**.
  On its own tree, HaarSAE's ratio is lower than `flat_clustered` at all four levels.

## Other datasets (no retraining)

**ImageNet-Sketch** has the same classes as ImageNet, in a different style.
- FVU is 0.382 for HaarSAE and 0.385 for the flat SAE.
- **HaarSAE's own tree** has a higher centred CLIP lift than a flat SAE clustered on
  the sketches (+0.025 ± 0.009). Sibling correlation is about the same.
- **With the same clustering**, HaarSAE's lift is higher by 0.068 ± 0.022.

**Places365** has 365 scene classes.
- FVU is 0.298 for HaarSAE and 0.296 for the flat SAE. 1,237 HaarSAE atoms never
  enter the top-32, against 58 for the flat SAE.
- **With the same clustering**, HaarSAE's sparse lift is higher at every level
  (+0.046 ± 0.009 at s = 0). Its dense lift is significantly higher only at s = 0 (+0.019 ± 0.010).
- **The ImageNet tree does not transfer well.** Against a flat SAE clustered on
  Places365, its dense lift is 0.060 lower at s = 0. Its sparse lift is 0.014 higher
  there, but it is worse above s = 1. Rebuild the tree for new data.

## Label propagation

We label 25% of the active atoms. Every other active atom takes its label from its
nearest labelled relative in the tree. An atom's correct label is its top class on
the target dataset. Except in the last row, the trees are built on ImageNet.

| Share of labels that are correct | Places365 | Sketch |
|---|---|---|
| `haar_fixed` | 0.072 | 0.098 |
| `flat_clustered` | 0.070 | 0.071 |
| `haar_clustered` | 0.109 | 0.136 |
| `haar_random` | 0.006 | 0.001 |
| `flat_clustered`, tree rebuilt on the target data | 0.096 | 0.080 |

- **This test did not meet the rule we set in advance.** `haar_fixed` had to beat both
  `flat_clustered` and `haar_random` on both datasets. On Places365, its gain over
  `flat_clustered` was not significant (+0.002 ± 0.002).
- With the same clustering, HaarSAE is better by 3.9 ± 0.2 points on Places365 and
  6.5 ± 0.5 points on Sketch. This is a **secondary analysis**, not the test we set in advance.
- Accuracy is low for every method.

## Tests where HaarSAE does not clearly help

For the last four tests, we set the success rule before seeing the results.

| Test | Result |
|---|---|
| Finding classifier errors, and agreement with WordNet categories | Clustering helps a lot. With the same clustering, HaarSAE is mostly the same or slightly worse. One check at coarse levels is slightly better. |
| Class erasure | Every method affects other classes by less than 1 point. With the same clustering, HaarSAE's accuracy drop on the target class is **smaller by 2.8–4.6 points** (a larger drop is better). HaarSAE's own tree does better than random order but worse than `flat_clustered`. |
| CUB-200 bird attributes | With the same clustering, there is no significant difference in finding attributes (average precision) or erasing them. Single subtrees detect attributes poorly in every method. We did not check for images shared by CUB and ImageNet. |
| Finding matching subtrees across seeds | **Rule not met.** HaarSAE's own tree is better for pairs of atoms (0.397 vs 0.337 for `flat_clustered`), but worse for groups of 4 (0.344 vs 0.377) and much worse for larger groups. |
| Merging each subtree into one atom | **Rule not met.** HaarSAE's own tree is slightly better for pairs. For groups of 4, its FVU is worse than `flat_clustered` (0.366 vs 0.363 with a refitted decoder). It keeps more class accuracy, but random groups keep almost as much. |
| Absorption of WordNet categories | **Rule not met: HaarSAE is worse.** Its main atom misses 68% of a category's images, against 62% for the flat SAE. Reading the whole subtree helps a little but does not close the gap. |
| Grouping similar decoder directions (meta-SAE) | Rule met, but **the effect is very small**: 0.5% of related pairs fall within the same 4-atom subtree, against 0.3% for `flat_clustered`. A flat SAE clustered by decoder direction does slightly better (0.6%), and the result reverses at larger scales. |

## Single-run results

Each result below comes from one training run per setting, so there is no
estimate of how much it varies.

**Level weighting in the Haar loss** (dense centred CLIP lift, `haar_fixed`):

| Weighting | Starting λ | FVU | Lift at s = 0 / 1 / 2 / 3 |
|---|---|---|---|
| α = 0 (eq. 6) | 4 | 0.2094 | 0.619 / 0.396 / 0.079 / 0.027 |
| α = 0.5 | 5.82 | 0.2099 | 0.412 / 0.241 / 0.073 / 0.021 |
| α = 1 | 17.34 | 0.2163 | about 0 at every level |

For α = 0.5 and α = 1, the starting λ was chosen to match the initial pull of
eq. 6. Giving coarse levels more weight does not carry the structure further up the tree.

**Persistence:** we trained for 800 more epochs without the Haar loss, restarting
the optimiser. The flat SAE got the same extra training.

| Extra epochs | 0 | 100 | 400 | 800 | Flat SAE, 800 |
|---|---|---|---|---|---|
| FVU | 0.2093 | 0.2085 | 0.2083 | 0.2081 | 0.2085 |
| Sibling correlation | 0.261 | 0.218 | 0.191 | 0.180 | 0.001 |
| Raw CLIP lift, s = 0 | 0.080 | 0.072 | 0.066 | 0.063 | −0.001 |

The structure weakens slowly and does not disappear within this time. This does not
show that it would last through longer training.

**Matryoshka SAE** (the version in this repository, FVU 0.226). Its centred CLIP
lift (dense code, s = 0) is 0.006 in its original order. After the same clustering,
it is 0.482. For comparison, the 5-seed means are 0.524 for `flat_clustered` and
0.607 for `haar_clustered`. The other models reconstruct better (FVU 0.208–0.210).
