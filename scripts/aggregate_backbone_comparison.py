#!/usr/bin/env python
"""Three-way backbone comparison: flat SAE vs Matryoshka vs HaarSAE.

Reads the flat (lambda=0) and HaarSAE eval.json for each tested backbone and
builds a reconstruction table (flat / MSAE / HaarSAE, MSAE-formula FVU so it is
comparable to MSAE) plus a structure table (flat vs HaarSAE sibling + CLIP lift).
The MSAE column defaults to the MSAE_RW k=32 numbers measured with the
external MSAE code (override with --msae-csv key,fvu_msae).

Reuses aggregate_seeds.extract_metrics.

Usage:
    python scripts/aggregate_backbone_comparison.py --runs-dir runs
    python scripts/aggregate_backbone_comparison.py --self-check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval_metrics import extract_metrics

# key, display label, flat run dir, HaarSAE run dir(s). The run dir may be a
# tuple of candidates tried in order (ViT-S HaarSAE lives under the seed sweep's
# haarsae_reverse_seed0 if the original single-seed haarsae_reverse is absent).
BACKBONES = [
    ("vits", "ViT-S/16 (sup)", "flat_baseline", ("haarsae_reverse", "haarsae_reverse_seed0")),
    ("b16", "CLIP ViT-B/16", "flat_baseline_clip_vit_b16", "haarsae_clip_vit_b16"),
    ("l14", "CLIP ViT-L/14", "flat_baseline_clip_vit_l14", "haarsae_clip_vit_l14"),
    ("cs", "ConvNeXt-S", "flat_baseline_convnext_small", "haarsae_convnext_small"),
    ("cb", "ConvNeXt-B", "flat_baseline_convnext_base", "haarsae_convnext_base"),
    ("cl", "ConvNeXt-L", "flat_baseline_convnext_large", "haarsae_convnext_large"),
]

# MSAE_RW FVU (MSAE formula) at k=32 (reverse weighting, RW, for every backbone),
# as in the Matryoshka column of the paper's Table S7.
DEFAULT_MSAE = {"vits": 0.2215, "b16": 0.1473, "l14": 0.1787,
                "cs": 0.1438, "cb": 0.1432, "cl": 0.1636}


def _first(metrics: dict, prefix: str):
    for key, val in metrics.items():
        if key.startswith(prefix):
            return val
    return None


def read_metrics(runs_dir: str, run) -> dict | None:
    """run is a run-dir name or a tuple of candidate names (first existing wins)."""
    candidates = [run] if isinstance(run, str) else list(run)
    for name in candidates:
        path = Path(runs_dir) / name / "eval.json"
        if path.exists():
            return extract_metrics(json.loads(path.read_text()))
    return None


def build_rows(runs_dir: str, msae: dict) -> list[dict]:
    rows = []
    for key, label, flat_run, haar_run in BACKBONES:
        flat = read_metrics(runs_dir, flat_run)
        haar = read_metrics(runs_dir, haar_run)
        if flat is None and haar is None:
            continue
        rows.append({
            "key": key, "label": label,
            "flat_fvu_msae": (flat or {}).get("FVU (MSAE formula)"),
            "flat_fvu_pop": (flat or {}).get("FVU (population)"),
            "flat_sibling": _first(flat or {}, "sibling ReLU"),
            "flat_clip": _first(flat or {}, "CLIP ReLU lift"),
            "msae_fvu_msae": msae.get(key),
            "haar_fvu_msae": (haar or {}).get("FVU (MSAE formula)"),
            "haar_fvu_pop": (haar or {}).get("FVU (population)"),
            "haar_sibling": _first(haar or {}, "sibling ReLU"),
            "haar_clip": _first(haar or {}, "CLIP ReLU lift"),
        })
    return rows


def _f(x, signed: bool = False) -> str:
    if x is None:
        return "n/a"
    return f"{x:+.4f}" if signed else f"{x:.4f}"


def md_report(rows: list[dict]) -> str:
    recon = [
        "# Backbone comparison: flat SAE vs Matryoshka vs HaarSAE\n",
        "## Reconstruction — FVU at k=32 (MSAE formula, lower better)\n",
        "MSAE column = MSAE_RW (external MSAE code).\n",
        "| Backbone | flat SAE (lambda=0) | MSAE | HaarSAE | flat FVU (pop) | HaarSAE FVU (pop) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        recon.append(f"| {r['label']} | {_f(r['flat_fvu_msae'])} | {_f(r['msae_fvu_msae'])} | "
                     f"{_f(r['haar_fvu_msae'])} | {_f(r['flat_fvu_pop'])} | {_f(r['haar_fvu_pop'])} |")
    struct = [
        "\n## Structure — flat SAE vs HaarSAE (MSAE has none: flat nested list)\n",
        "Sibling ReLU at LCA depth d-1, CLIP ReLU lift at h=0 (centered).\n",
        "| Backbone | flat sibling | HaarSAE sibling | flat CLIP | HaarSAE CLIP |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        struct.append(f"| {r['label']} | {_f(r['flat_sibling'], True)} | {_f(r['haar_sibling'], True)} | "
                      f"{_f(r['flat_clip'], True)} | {_f(r['haar_clip'], True)} |")
    return "\n".join(recon + struct) + "\n"


def load_msae_csv(path: str | None) -> dict:
    msae = dict(DEFAULT_MSAE)
    if path:
        for line in Path(path).read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or line.lower().startswith("backbone"):
                continue
            key, val = line.split(",")[:2]
            msae[key.strip()] = float(val)
    return msae


def run(runs_dir: str, msae_csv: str | None, out: str | None) -> dict:
    rows = build_rows(runs_dir, load_msae_csv(msae_csv))
    if not rows:
        raise SystemExit(f"no flat/HaarSAE eval.json found under {runs_dir}/ — run the baselines first")
    md = md_report(rows)
    print(md)
    out_dir = Path(out) if out else Path("analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "backbone_flat_comparison.md").write_text(md)
    with open(out_dir / "backbone_flat_comparison.json", "w") as fh:
        json.dump(rows, fh, indent=2)
    print(f"[agg] wrote {out_dir/'backbone_flat_comparison.md'} and .json")
    return {"rows": rows}


def self_check() -> None:
    msae = load_msae_csv(None)
    assert msae["b16"] == 0.1473 and msae["cl"] == 0.1636, msae
    # override via CSV text written to a temp path
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as fh:
        fh.write("backbone,fvu_msae\nb16,0.9\n# comment\n")
        tmp = fh.name
    assert load_msae_csv(tmp)["b16"] == 0.9, "CSV override failed"
    assert load_msae_csv(tmp)["l14"] == 0.1787, "non-overridden key kept default"
    # _first is depth-agnostic
    m = {"sibling ReLU (LCA 12)": 0.29, "CLIP ReLU lift (h=0, centered)": 0.28}
    assert _first(m, "sibling ReLU") == 0.29 and _first(m, "CLIP ReLU lift") == 0.28
    assert _f(None) == "n/a" and _f(0.5) == "0.5000" and _f(0.5, True) == "+0.5000"
    print("self-check OK")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--msae-csv", default=None, help="key,fvu_msae rows to override the MSAE column")
    p.add_argument("--out", default=None)
    p.add_argument("--self-check", action="store_true")
    args = p.parse_args()
    if args.self_check:
        self_check()
        return
    run(args.runs_dir, args.msae_csv, args.out)


if __name__ == "__main__":
    main()
