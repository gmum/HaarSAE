# HaarSAE: A Concept Is a Neighbourhood, Not an Atom

Andrzej Bedychaj, Adam Wróbel, Łukasz Struski, Marek Śmieja, Marcin Kurdziel, Jacek Tabor

AAAI 2027

HaarSAE is a standard top-k sparse autoencoder (SAE) trained with one extra loss.
Its atoms are the leaves of a fixed binary tree, and a Haar-wavelet loss pulls the
activation profiles of sibling atoms together. The loss weight starts high and
decreases to zero (λ: 4 → 0), so training ends on plain reconstruction. The
trained model is an ordinary top-k SAE: the encoder, decoder, sparsity rule and
inference code do not change.

The result is **semantic locality**: atoms close together in the tree tend to
respond to related classes. The effect is strongest between siblings and fades
within a few levels. It is not a learned parent-child concept hierarchy. See
[docs/results.md](docs/results.md) for results, controls and negative findings.

## Install

```bash
git clone https://github.com/ABedychaj/HaarSAE.git
cd HaarSAE
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

| Extra | Needed for |
|---|---|
| `extract` | extracting activations, CLIP text embeddings, scripts that read images |
| `wordnet` | WordNet similarity |
| `viz` | plots and figures |
| `dev` | tests |

The tests were run with Python 3.12 and CPU PyTorch 2.15.

## Quick check (CPU, no datasets needed)

```bash
pytest
python scripts/make_synthetic.py --out data/synth --d 6 --input-dim 32
python scripts/train_sae.py --config configs/smoke.yaml --activations-dir data/synth --out-dir runs/smoke --device cpu
python scripts/evaluate.py --ckpt runs/smoke/last.pt --activations-dir data/synth --device cpu --skip-clip
```

The synthetic data has a built-in hierarchy. This checks that the code runs. It
does not reproduce any result from the paper.

## Use it in your own code

```python
import torch
from haarsae import TopKSAE, haar_energy

x = torch.randn(64, 384)                    # a batch of activations
sae = TopKSAE(d=13, k=32, input_dim=384)    # 2**13 = 8192 atoms
out = sae(x)
lam = 4.0                                   # decrease to 0 during training
loss = ((x - out.recon) ** 2).mean() + lam * haar_energy(out.act)
```

`out.act` holds the activations before top-k, and `out.latents` is the sparse
code. `haarsae/train.py` has the full training loop.

## Run the experiments

[docs/reproduce.md](docs/reproduce.md) covers the data, training, evaluation and
follow-up experiments. [docs/implementation_notes.md](docs/implementation_notes.md)
explains choices that affect the numbers, such as the FVU formula and the
centring of CLIP text embeddings.

Please note:
- Datasets, cached activations and checkpoints are not included.
- Not every table and figure in the paper has a script here.
- Absolute values depend on the activation cache and the seed, so small
  differences are expected.

## Layout

```
haarsae/    model, Haar loss, schedule, training, clustering, metrics
configs/    training configurations
scripts/    data preparation, training, evaluation, follow-up experiments
tests/      tests (CPU, synthetic data)
docs/       how to run, implementation notes, results
```

## Citation

```bibtex
@inproceedings{bedychaj2027haarsae,
  title     = {{HaarSAE}: A Concept Is a Neighbourhood, Not an Atom},
  author    = {Bedychaj, Andrzej and Wr{\'o}bel, Adam and Struski, {\L}ukasz and
               {\'S}mieja, Marek and Kurdziel, Marcin and Tabor, Jacek},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Licence

The code is released under the [MIT licence](LICENSE). Datasets and pretrained
models have their own licences.
