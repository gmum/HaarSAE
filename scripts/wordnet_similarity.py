#!/usr/bin/env python3
"""Class-by-class WordNet similarity for the 1000 ImageNet classes.

A CLIP-free semantic kernel for the sibling lift: ImageNet
classes are WordNet noun synsets (WNID n<offset>), so any two classes have a
Wu-Palmer similarity in [0, 1] from the hypernym hierarchy alone.

Needs only the standard library and nltk, e.g.:
    python3 -m pip install --user nltk
    python3 -m nltk.downloader -d $DATA_ROOT/nltk_data wordnet
    NLTK_DATA=$DATA_ROOT/nltk_data python3 scripts/wordnet_similarity.py \
        --wnid-map $DATA_ROOT/imagenet_class_index.json --out $DATA_ROOT/wordnet_wup.json

Rows follow label order: torchvision ImageFolder indices = sorted WNIDs, the
same order extract_activations.py and extract_clip_text.py use.
"""

import argparse
import json


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wnid-map", required=True,
                   help='imagenet_class_index.json ({"0": ["n01440764", "tench"], ...})')
    p.add_argument("--out", required=True)
    p.add_argument("--skip-sim", action="store_true",
                   help="only write the hypernym paths ('ancestors'), not the similarity matrix")
    args = p.parse_args()

    from nltk.corpus import wordnet as wn

    with open(args.wnid_map) as fh:
        wnids = sorted(v[0] for v in json.load(fh).values())
    syns = [wn.synset_from_pos_and_offset("n", int(w[1:])) for w in wnids]
    n = len(syns)
    # hypernym path root -> synset (first path), for WordNet supercategories at any depth
    ancestors = [[x.name() for x in s.hypernym_paths()[0]] for s in syns]
    if args.skip_sim:
        with open(args.out, "w") as fh:
            json.dump({"wnids": wnids, "ancestors": ancestors}, fh)
        print("[wordnet] wrote ancestors only:", args.out)
        return
    sim = [[0.0] * n for _ in range(n)]
    for i in range(n):
        sim[i][i] = 1.0
        for j in range(i + 1, n):
            sim[i][j] = sim[j][i] = round(syns[i].wup_similarity(syns[j]) or 0.0, 4)
        if i % 100 == 0:
            print("[wordnet] row %d/%d" % (i, n), flush=True)

    off = [x for i in range(n) for j, x in enumerate(sim[i]) if j != i]
    print("[wordnet] %d classes, mean off-diagonal Wu-Palmer %.3f" % (n, sum(off) / len(off)))
    with open(args.out, "w") as fh:
        json.dump({"wnids": wnids, "sim": sim, "ancestors": ancestors}, fh)
    print("[wordnet] wrote", args.out)


if __name__ == "__main__":
    main()
