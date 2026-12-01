#!/bin/bash
# CUB-200-2011 (11,788 bird images, 200 species, 312 binary attributes) laid out for
# extract_activations.py (--split val) and scripts/cub_attributes.py:
#   $DATA_ROOT/cub/CUB_200_2011/{images/,images.txt,image_class_labels.txt,attributes/}
#   $DATA_ROOT/cub/root/val -> CUB_200_2011/images   (ImageFolder, one dir per species)
# DATA_ROOT defaults to ./data. CUB_URL overrides the archive location.

set -euo pipefail
DATA_ROOT="$(mkdir -p "${DATA_ROOT:-data}" && cd "${DATA_ROOT:-data}" && pwd)"
CUB_URL="${CUB_URL:-https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1}"
D="$DATA_ROOT/cub"; mkdir -p "$D"; cd "$D"

if [ ! -f CUB_200_2011.tgz.done ]; then
    curl -L --fail -C - -o CUB_200_2011.tgz "$CUB_URL"
    gzip -t CUB_200_2011.tgz || { echo "not a gzip archive: check CUB_URL"; rm -f CUB_200_2011.tgz; exit 1; }
    touch CUB_200_2011.tgz.done
fi
if [ ! -d CUB_200_2011 ]; then
    rm -rf _x && mkdir _x && tar -xzf CUB_200_2011.tgz -C _x
    mv "$(dirname "$(find _x -name images.txt | head -1)")" CUB_200_2011 && rm -rf _x
fi
for f in images.txt image_class_labels.txt; do [ -f "CUB_200_2011/$f" ] || { echo "missing $f"; exit 1; }; done
find CUB_200_2011 -name image_attribute_labels.txt | grep -q . || { echo "missing attribute labels"; exit 1; }
mkdir -p root && ln -sfn "$D/CUB_200_2011/images" root/val
echo "ok: $(ls root/val/ | wc -l) species, $(wc -l < CUB_200_2011/images.txt) images -> $D/root/val"
