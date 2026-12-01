#!/bin/bash
# Places365-Standard validation set (36,500 scene images, 365 classes, no ImageNet
# classes) laid out for extract_activations.py / extract_clip_text.py:
#   $DATA_ROOT/places365/root/{val,train}/<000..364>/*.jpg   (train -> val symlink,
#   only so extract_clip_text.py finds the class list)
#   $DATA_ROOT/places365/class_index.json  {"0": ["000", "airfield"], ...}
# DATA_ROOT defaults to ./data.
#   VAL_URL / LIST_URL override the archive locations.

set -euo pipefail
DATA_ROOT="$(mkdir -p "${DATA_ROOT:-data}" && cd "${DATA_ROOT:-data}" && pwd)"
VAL_URL="${VAL_URL:-http://data.csail.mit.edu/places/places365/val_256.tar}"
LIST_URL="${LIST_URL:-http://data.csail.mit.edu/places/places365/filelist_places365-standard.tar}"
D="$DATA_ROOT/places365"; mkdir -p "$D"; cd "$D"

[ -f val_256.tar.done ] || { curl -L --fail -C - -o val_256.tar "$VAL_URL" && touch val_256.tar.done; }
[ -f filelist.tar ] || curl -L --fail -o filelist.tar "$LIST_URL"
[ -d val_256 ] || tar -xf val_256.tar
tar -xf filelist.tar places365_val.txt categories_places365.txt

python3 - <<'PY'
import json, os
cats = [l.split()[0] for l in open("categories_places365.txt")]          # "/a/airfield"
names = [c[3:].replace("/", " ").replace("_", " ") for c in cats]        # "airfield"
json.dump({str(i): ["%03d" % i, n] for i, n in enumerate(names)}, open("class_index.json", "w"))
for i in range(len(cats)):
    os.makedirs("root/val/%03d" % i, exist_ok=True)
n = 0
for line in open("places365_val.txt"):
    f, c = line.split()
    dst = "root/val/%03d/%s" % (int(c), f)
    if not os.path.lexists(dst):
        os.symlink(os.path.abspath("val_256/" + f), dst)
    n += 1
print("linked %d images into %d classes" % (n, len(cats)))
PY
ln -sfn val root/train
echo "ok -> $D/root (ImageFolder), $D/class_index.json"
