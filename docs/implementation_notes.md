# Implementation notes

These choices affect the numbers or are easy to miss when reading the code.

## Model and training

- **Settings:** depth 13 (8192 atoms), k = 32, batch size 4096, AdamW with learning
  rate 1e-3 and no weight decay, 800 epochs, λ from 4 to 0 (`configs/default.yaml`).
- **Inputs** are scaled so that their mean norm is √D. The scale comes from the
  training set and is reused for validation (`haarsae/data.py`).
- **Initialisation:** the encoder starts as the transpose of the decoder. `b_pre`
  starts as the mean of the scaled training activations.
- **Decoder:** before each step, the part of the gradient parallel to each decoder
  column is removed. After the step, the columns are scaled back to unit norm (Gao et al. 2024).
- **Reconstruction loss:** the squared error is averaged over the batch *and* the
  input dimensions. If it were summed over the dimensions, it would be about D
  times larger than the Haar term. λ = 4 would then have almost no effect, and the
  tree would not form. FVU is a ratio, so this does not change how it is computed.
- **Haar loss:** it uses the activations after ReLU and before top-k
  (`haarsae/haar.py`). `lam.alpha` weights a pair whose children each hold `m`
  leaves by `m**alpha`. `alpha = 0` is eq. 6. `alpha = 1` gives the orthonormal Haar
  energy, which is the same for any ordering of the leaves, so it carries no
  information about the tree.
- **Schedule:** λ changes at every optimiser step and is exactly zero at the last
  one. Incomplete batches are dropped.
- **Dead atoms:** an optional AuxK loss (`--auxk`) is available. It is off by default.

## Activations

- **ViT:** `vit_small_patch16_224.augreg_in21k_ft_in1k` for ViT-S/16. We use the
  `[CLS]` token after the last block and the final LayerNorm.
- **ConvNeXt** has no `[CLS]` token. We use the pooled, normalised features just
  before the classifier (`forward_head(x, pre_logits=True)`).
- **CLIP:** the projected image embedding from `encode_image`.
- **Labels** follow torchvision's `ImageFolder` order (sorted WNIDs). The CLIP text
  embeddings must use the same order.

## Metrics

- **FVU:** `evaluate.py` reports two formulas. **Do not compare values from
  different formulas**, because they can differ by about a factor of two on CLIP features.
  - *Population:* total squared error divided by total variance.
  - *Per-sample:* the mean over samples of a variance ratio, as in
    [MSAE](https://github.com/WolodjaZ/MSAE). Use it for comparisons with MSAE.
- **Tree levels:** `h` counts from the root, so a level-h subtree holds 2^(13−h)
  atoms. `s` counts from the leaves, and `s = 0` compares sibling atoms. Some code
  and reports also use `h` to count from the leaves for CLIP lift. They say so.
- **Dense and sparse codes:** the dense code is taken after ReLU and before top-k.
  The sparse code is taken after top-k, and it is what the decoder uses.
  `evaluate.py` uses the dense code for sibling correlation and CLIP lift. Stability
  and ablation use the top-k activations. `paired_eval.py` computes CLIP lift and
  probes on both codes.
- **Atoms that never fire:** in the sparse code, an atom that never enters the
  top-k has no semantic centroid. Any pair that includes it is left out of the
  sparse lift. This affects HaarSAE more than the flat SAE.
- **CLIP lift:** CLIP text embeddings lie close together, which shrinks the raw
  lift. Subtracting their mean increases it several times. Both versions are
  reported. **Use the lift to compare models, not as an absolute score.** The
  WordNet lift in `paired_eval.py` needs neither CLIP nor centring.
- **Sibling correlation** is an exact Pearson correlation over the validation set,
  grouped by the depth of the lowest common ancestor.
- **Ablation:** a frozen linear classifier trained on the raw `[CLS]` token
  measures accuracy on the reconstruction. The random controls match the removed
  subtree by atom count, activation mass or decoded norm. Some samples cannot
  reach the mass or norm target (they are "capped"), so the `uncapped` ratios leave
  them out. **Do not compare `uncapped` ratios between models:** each model leaves
  out different samples. `decisive_control.py` and `paired_eval.py` use different
  random controls, so do not compare their ratios either.

## The clustering control

`haarsae/cluster.py` builds a balanced binary tree by repeatedly pairing the atoms
with the most similar activation profiles. Each parent's profile is the mean of its
children's. The atoms are then reordered to match the tree, which does not change
the reconstruction.

- Siblings are chosen by correlation, so **sibling correlation favours the clustered
  model**. CLIP lift, stability and ablation are fairer tests.
- In `decisive_control.py` and `paired_eval.py`, the clustering uses the evaluation
  data, which also favours the clustered models. Some follow-up scripts cluster on
  the ImageNet training set instead, and their headers say so.
- Pairing is greedy, not optimal. `clustering_ablation.py` tests stronger settings.

## Random seeds

Use `--seed` to set the training seed. Evaluation scripts use their own seed for
clustering, random controls and probes, where they have one.
