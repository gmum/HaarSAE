# Running the experiments

Run every command from the repository root. Except for the CPU quick check in the
README, these steps need the datasets, and training needs a GPU. Set the paths first:

```bash
export IMAGENET_DIR=/path/to/imagenet     # contains train/ and val/, one folder per WNID
export DATA_ROOT=$PWD/data
export ACT_DIR=$DATA_ROOT/imagenet_vit_s
export RUNS_DIR=$PWD/runs
pip install -e ".[extract,wordnet,viz,dev]"
```

ImageNet-1k needs a free account at <https://image-net.org/>. You also need
`imagenet_class_index.json`, the standard torchvision/Keras file that maps class
indices to WNIDs and names. Put it in `$DATA_ROOT`.

## 1. Cache the activations

```bash
python scripts/extract_activations.py --imagenet-dir $IMAGENET_DIR --out $ACT_DIR \
    --split both --batch-size 512 --num-workers 8
python scripts/extract_clip_text.py --imagenet-dir $IMAGENET_DIR \
    --wnid-map $DATA_ROOT/imagenet_class_index.json --out $ACT_DIR/clip_text.pt \
    --clip-model ViT-B-32 --pretrained openai
```

The default backbone is ViT-S/16. For another backbone, set `--backbone` and
`--model`, use a separate output folder, and train with the matching config in
`configs/`. `scripts/extract_activations.py` has examples.

## 2. Train

```bash
for s in 1990 37 42 46 65; do
  python scripts/train_sae.py --config configs/default.yaml --activations-dir $ACT_DIR \
      --out-dir $RUNS_DIR/haarsae_reverse_s$s --seed $s --device cuda
  python scripts/train_sae.py --config configs/flat_baseline.yaml --activations-dir $ACT_DIR \
      --out-dir $RUNS_DIR/flat_baseline_s$s --seed $s --device cuda
done
```

These are the five ViT-S seeds used in `docs/results.md`. Other schedules:
- `configs/fixed_lambda3.yaml`: constant λ = 3
- `configs/forward_anneal.yaml`: λ from 0 to 4
- For other schedules, use `--lambda-mode {reverse,forward,fixed}`, `--lambda0` and `--lambdaT`.

To compare schedules, save each run as `$RUNS_DIR/sched_<name>` and evaluate it. Then run
`python scripts/aggregate_schedule.py --runs-dir $RUNS_DIR`.

## 3. Evaluate

The commands below use one seed:

```bash
H=$RUNS_DIR/haarsae_reverse_s1990; F=$RUNS_DIR/flat_baseline_s1990

# FVU, sibling correlation, CLIP lift
python scripts/evaluate.py --ckpt $H/last.pt --activations-dir $ACT_DIR \
    --clip $ACT_DIR/clip_text.pt --device cuda
# The same metrics at each saved checkpoint
python scripts/lambda_sweep.py --run $H --activations-dir $ACT_DIR \
    --clip $ACT_DIR/clip_text.pt --device cuda
# Atoms that never enter the top-k
python scripts/dead_atoms.py --ckpt $H/last.pt --activations-dir $ACT_DIR --split val --device cuda
# The control: HaarSAE, the flat SAE, and both after clustering
python scripts/decisive_control.py --haar $H/last.pt --flat $F/last.pt \
    --activations-dir $ACT_DIR --clip $ACT_DIR/clip_text.pt --device cuda --out $H
# Dense and sparse codes, matched ablation, and probes with random grouping
python scripts/paired_eval.py --haar $H/last.pt --flat $F/last.pt \
    --activations-dir $ACT_DIR --clip $ACT_DIR/clip_text.pt --null-arms --device cuda --out $H
# Stronger clustering settings
python scripts/clustering_ablation.py --haar $H/last.pt --flat $F/last.pt \
    --activations-dir $ACT_DIR --clip $ACT_DIR/clip_text.pt --device cuda --out $H
```

Once every seed has been evaluated, combine the results. This gives means, 95%
intervals and paired differences:

```bash
python scripts/aggregate_seeds.py $RUNS_DIR/haarsae_reverse_s*/paired_eval.json --out $RUNS_DIR/paired_multiseed
python scripts/aggregate_seeds.py $RUNS_DIR/haarsae_reverse_s*/decisive_control.json --out $RUNS_DIR/control_multiseed
```

The combined file is always named `decisive_control_multiseed.md`.
`scripts/aggregate_clip_levels.py` and `scripts/aggregate_backbone_comparison.py`
combine the `evaluate.py` results by tree level and by backbone.

## 4. Matryoshka baselines

Matryoshka SAE from this repository:

```bash
python scripts/train_matryoshka.py --config configs/matryoshka.yaml \
    --activations-dir $ACT_DIR --out-dir $RUNS_DIR/matryoshka --device cuda
python scripts/compare_matryoshka.py --haar $H/last.pt --matryoshka $RUNS_DIR/matryoshka/last.pt \
    --flat $F/last.pt --activations-dir $ACT_DIR --device cuda --out $H
```

External [MSAE](https://github.com/WolodjaZ/MSAE) (Zaigrajew et al. 2025):

```bash
python scripts/pt_to_msae_npy.py --pt-dir $ACT_DIR --out-dir $DATA_ROOT/msae_npy \
    --dataset imagenet --tag "ViT-S~16"
```

Train with the MSAE code: model `MSAE_RW`, 8192 latents, and 32 as the smallest
value in the nesting list. Then evaluate the checkpoint:

```bash
python scripts/score_msae_binary_tree.py --pth /path/to/msae.pth --activations-dir $ACT_DIR \
    --k 32 --expect-cos <cosine similarity reported by MSAE> --out $RUNS_DIR/msae
python scripts/score_msae_granularity.py --pth /path/to/msae.pth --activations-dir $ACT_DIR \
    --k 32 --out $RUNS_DIR/msae
```

`pt_to_msae_npy.py` puts the dataset sizes in its output file names. Pass those
names to the MSAE training script.

## 5. Follow-up experiments

None of these retrain the SAEs, except level weighting and persistence. To repeat
a script over several seeds, give each run its own `--out` folder, then combine
the JSON files with `aggregate_seeds.py`.

**WordNet similarity** (used by several scripts):

```bash
python -m nltk.downloader -d $DATA_ROOT/nltk_data wordnet
NLTK_DATA=$DATA_ROOT/nltk_data python scripts/wordnet_similarity.py \
    --wnid-map $DATA_ROOT/imagenet_class_index.json --out $DATA_ROOT/wordnet_wup.json
python scripts/paired_eval.py --haar $H/last.pt --flat $F/last.pt --activations-dir $ACT_DIR \
    --clip $ACT_DIR/clip_text.pt --wordnet $DATA_ROOT/wordnet_wup.json \
    --skip-ablation --skip-probe --device cuda --out $RUNS_DIR/wordnet_s1990
```

**ImageNet-Sketch and Places365:**

```bash
bash scripts/fetch_imagenet_sketch.sh     # about 8 GB; checks the classes against $IMAGENET_DIR/train
bash scripts/fetch_places365.sh

SK=$DATA_ROOT/sketch_vit_s; PL=$DATA_ROOT/places_vit_s
python scripts/extract_activations.py --imagenet-dir $DATA_ROOT/imagenet_sketch --out $SK --split val
python scripts/extract_activations.py --imagenet-dir $DATA_ROOT/places365/root --out $PL --split val
ln -sfn $ACT_DIR/train.pt $SK/train.pt && ln -sfn $ACT_DIR/clip_text.pt $SK/clip_text.pt
ln -sfn $ACT_DIR/train.pt $PL/train.pt
python scripts/extract_clip_text.py --imagenet-dir $DATA_ROOT/places365/root \
    --wnid-map $DATA_ROOT/places365/class_index.json --out $PL/clip_text.pt \
    --clip-model ViT-B-32 --pretrained openai

python scripts/decisive_control.py --haar $H/last.pt --flat $F/last.pt --activations-dir $SK \
    --clip $SK/clip_text.pt --device cuda --out $RUNS_DIR/sketch_s1990
python scripts/paired_eval.py --haar $H/last.pt --flat $F/last.pt --activations-dir $PL \
    --clip $PL/clip_text.pt --sibling --skip-probe --skip-ablation --device cuda --out $RUNS_DIR/places_s1990
```

For Places365, `train.pt` is the ImageNet file. The probe and ablation need labels
from the same classes, so skip both there, as above.

**Label propagation, class erasure, error localisation, sibling merging, absorption and meta-SAE:**

```bash
WN=$DATA_ROOT/wordnet_wup.json; OUT=$RUNS_DIR/followup_s1990
python scripts/label_propagation.py --haar $H/last.pt --flat $F/last.pt --activations-dir $PL --device cuda --out $OUT/places
python scripts/label_propagation.py --haar $H/last.pt --flat $F/last.pt --activations-dir $SK --wordnet $WN --device cuda --out $OUT/sketch
python scripts/concept_erasure.py   --haar $H/last.pt --flat $F/last.pt --activations-dir $ACT_DIR --device cuda --out $OUT
python scripts/downstream_eval.py   --haar $H/last.pt --flat $F/last.pt --activations-dir $ACT_DIR --wordnet $WN --device cuda --out $OUT
python scripts/sibling_merge.py     --haar $H/last.pt --flat $F/last.pt --activations-dir $ACT_DIR --device cuda --out $OUT
python scripts/absorption_repair.py --haar $H/last.pt --flat $F/last.pt --activations-dir $ACT_DIR --wordnet $WN --device cuda --out $OUT
python scripts/meta_sae.py          --haar $H/last.pt --flat $F/last.pt --activations-dir $ACT_DIR --device cuda --out $OUT
```

**Cross-seed reproducibility** (takes all seeds at once):

```bash
python scripts/seed_reproducibility.py --haar $RUNS_DIR/haarsae_reverse_s{1990,37,42,46,65}/last.pt \
    --flat $RUNS_DIR/flat_baseline_s{1990,37,42,46,65}/last.pt \
    --activations-dir $ACT_DIR --device cuda --out $RUNS_DIR/seed_reproducibility
```

**CUB-200-2011 attributes:**

```bash
bash scripts/fetch_cub.sh
python scripts/extract_activations.py --imagenet-dir $DATA_ROOT/cub/root --out $DATA_ROOT/cub_vit_s --split val
python scripts/cub_attributes.py --haar $H/last.pt --flat $F/last.pt --activations-dir $DATA_ROOT/cub_vit_s \
    --cub-dir $DATA_ROOT/cub/CUB_200_2011 --image-root $DATA_ROOT/cub/root/val --device cuda --out $RUNS_DIR/cub_s1990
```

**Level weighting:** copy `configs/default.yaml`, add `alpha: 0.5` or `alpha: 1.0`
under `lam:`, and train. A larger alpha makes the loss smaller. To find the
starting λ that gives the same initial pull, run:

```bash
python scripts/haar_alpha_scale.py --config configs/default.yaml --activations-dir $ACT_DIR \
    --seed 1990 --alphas 0.5 1.0 --ckpts $H/epoch0040.pt $H/last.pt --out $RUNS_DIR/alpha_scale.json
```

Then pass that value to `train_sae.py` with `--lambda0`.

**Persistence:** continue training from the final checkpoint for 800 epochs
without the Haar loss. Checkpoints do not store the optimiser state, so the
optimiser restarts. For the flat SAE, use `configs/flat_baseline.yaml` and `$F`.

```bash
python scripts/train_sae.py --config configs/default.yaml --activations-dir $ACT_DIR \
    --init-ckpt $H/last.pt --lambda-mode fixed --lambda0 0 --epochs 800 --checkpoint-every 20 \
    --out-dir ${H}_cont800 --device cuda
python scripts/lambda_sweep.py --run ${H}_cont800 --activations-dir $ACT_DIR \
    --clip $ACT_DIR/clip_text.pt --device cuda
```

## 6. Figures

`scripts/visualize.py` has three modes: `cross-class` (class activity on the
H-tree), `top9` (top images for selected atoms) and `pyramid` (a subtree with
images and class names). Its header has examples. `top9` and `pyramid` need the
ImageNet validation images.

## SLURM example

Replace the account and partition names with your own:

```bash
#!/bin/bash
#SBATCH --job-name=haarsae-train
#SBATCH --account=<account>
#SBATCH --partition=<gpu-partition>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00

source .venv/bin/activate
python scripts/train_sae.py --config configs/default.yaml --activations-dir $ACT_DIR \
    --out-dir $RUNS_DIR/haarsae_reverse_s1990 --seed 1990 --device cuda
```
