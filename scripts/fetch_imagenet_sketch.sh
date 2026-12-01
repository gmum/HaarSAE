#!/bin/bash
# Download ImageNet-Sketch (Wang et al. 2019; 50,889 sketches, 50 per ImageNet
# class) and lay it out as $DATA_ROOT/imagenet_sketch/val/<wnid>/ for
# extract_activations.py. DATA_ROOT defaults to ./data.
#
# Usage (from repo root):  IMAGENET_DIR=/path/to/imagenet bash scripts/fetch_imagenet_sketch.sh
#   SKETCH_URL : override the archive URL (default: Hugging Face mirror, ~8 GB)

set -euo pipefail
DATA_ROOT="$(mkdir -p "${DATA_ROOT:-data}" && cd "${DATA_ROOT:-data}" && pwd)"
: "${IMAGENET_DIR:?set IMAGENET_DIR to the ImageNet folder that contains train/}"

SKETCH_URL="${SKETCH_URL:-https://huggingface.co/datasets/songweig/imagenet_sketch/resolve/main/data/ImageNet-Sketch.zip}"
DEST="$DATA_ROOT/imagenet_sketch"
mkdir -p "$DEST"
ZIP="$DEST/ImageNet-Sketch.zip"

SKETCH_BYTES="${SKETCH_BYTES:-7593573012}"   # size listed by the HF mirror
# -C - resumes a partial download; re-run until the size matches.
size=$(stat -c %s "$ZIP" 2>/dev/null || echo 0)
[ "$size" = "$SKETCH_BYTES" ] || curl -L --fail -C - -o "$ZIP" "$SKETCH_URL"
size=$(stat -c %s "$ZIP")
[ "$size" = "$SKETCH_BYTES" ] || { echo "zip is $size bytes, expected $SKETCH_BYTES: re-run to resume (head -c 300 $ZIP shows an error page if any)"; exit 1; }
if [ ! -d "$DEST/raw" ]; then  # extract to a temp dir so a failed unzip is retried
    rm -rf "$DEST/raw.tmp" && mkdir -p "$DEST/raw.tmp"
    python3 -m zipfile -e "$ZIP" "$DEST/raw.tmp" && mv "$DEST/raw.tmp" "$DEST/raw"
fi

# The archive's top folder name varies between mirrors: find the dir holding the WNID folders.
root=$(find "$DEST/raw" -maxdepth 3 -type d -name n01440764 -printf '%h\n' | head -1)
[ -n "$root" ] || { echo "no WNID folders found under $DEST/raw"; exit 1; }
# Labels are ImageFolder indices (sorted WNIDs): they match ImageNet only if the class sets match.
# Compare against train/ (always one folder per class) BEFORE exposing val/.
rm -f "$DEST/val"
n=$(ls "$root" | wc -l)
if diff <(ls "$root") <(ls "$IMAGENET_DIR/train") >/dev/null; then
    ln -sfn "$root" "$DEST/val"
    echo "ok: $n classes, WNIDs identical to ImageNet train -> $DEST/val"
else
    echo "WNID mismatch vs $IMAGENET_DIR/train ($n classes): labels would be misaligned"
    diff <(ls "$root") <(ls "$IMAGENET_DIR/train") | head -5; exit 1
fi
echo "zip can be removed once extraction is checked: rm $ZIP"
