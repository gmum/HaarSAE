#!/usr/bin/env python
"""Compare lambda schedules: is reverse-anneal lambda_0=4->0 ideal?

Reads the schedule-ablation runs (runs/sched_*/eval.json), tabulates FVU + structure per schedule, and marks
the "ideal" one: the schedule with the most retained structure among those whose
FVU stays within eps of the flat (lambda=0) baseline. If that is rev4, lambda_0=4
is the knee.

Reuses aggregate_seeds.extract_metrics for the FVU/sibling/CLIP extraction.

Usage:
    python scripts/aggregate_schedule.py --runs-dir runs
    python scripts/aggregate_schedule.py --self-check
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

from eval_metrics import extract_metrics


def parse_schedule(label: str) -> tuple[str, float]:
    """'fixed3' -> ('fixed', 3.0); 'rev8' -> ('reverse', 8.0)."""
    if label.startswith("fixed"):
        return "fixed", float(label[len("fixed"):])
    if label.startswith("rev"):
        return "reverse", float(label[len("rev"):])
    return "?", float("nan")


def _first(metrics: dict, prefix: str):
    """Value of the first metric key starting with prefix (depth-agnostic)."""
    for key, val in metrics.items():
        if key.startswith(prefix):
            return val
    return None


def to_row(label: str, metrics: dict) -> dict:
    mode, lam0 = parse_schedule(label)
    return {
        "label": label, "mode": mode, "lambda0": lam0,
        "fvu": metrics.get("FVU (population)"),
        "sibling": _first(metrics, "sibling ReLU"),
        "clip": _first(metrics, "CLIP ReLU lift"),
    }


def rank_ideal(rows: list[dict], eps: float) -> tuple[str | None, float | None]:
    """Ideal schedule = max sibling structure among runs whose FVU is within eps
    of the flat (fixed, lambda_0=0) baseline. Returns (winner_label, baseline_fvu).

    Sibling ReLU is the ranking metric: it is what the Haar loss directly shapes
    and the paper's headline structure number. Structure is only meaningful at
    baseline-level reconstruction, hence the FVU band."""
    flat = next((r for r in rows if r["mode"] == "fixed" and r["lambda0"] == 0.0), None)
    base_fvu = flat["fvu"] if flat else None
    if base_fvu is None:
        return None, None
    band = [r for r in rows if r["fvu"] is not None and r["fvu"] <= base_fvu + eps
            and r["sibling"] is not None]
    if not band:
        return None, base_fvu
    winner = max(band, key=lambda r: r["sibling"])
    return winner["label"], base_fvu


def md_report(rows: list[dict], winner: str | None, base_fvu: float | None, eps: float) -> str:
    rows = sorted(rows, key=lambda r: (r["mode"], r["lambda0"]))
    lines = [
        "# Schedule-starting-point ablation: is reverse-anneal lambda_0=4->0 ideal?\n",
        f"Flat (lambda=0) baseline FVU = "
        f"{base_fvu:.4f}; FVU band = baseline + {eps:.3f}. "
        f"Ideal = most sibling structure inside the band.\n"
        if base_fvu is not None else "No flat (lambda=0) run found.\n",
        f"**Ideal schedule: `{winner}`**\n" if winner else "",
        "| schedule | mode | lambda_0 | FVU | sibling ReLU | CLIP lift | in FVU band | ideal |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        in_band = (base_fvu is not None and r["fvu"] is not None
                   and r["fvu"] <= base_fvu + eps)
        lines.append(
            f"| {r['label']} | {r['mode']} | {r['lambda0']:g} | "
            f"{_fmt(r['fvu'])} | {_fmt(r['sibling'], signed=True)} | "
            f"{_fmt(r['clip'], signed=True)} | {'yes' if in_band else 'no'} | "
            f"{'**<-**' if r['label'] == winner else ''} |"
        )
    return "\n".join(lines) + "\n"


def _fmt(x, signed: bool = False) -> str:
    if x is None:
        return "n/a"
    return f"{x:+.4f}" if signed else f"{x:.4f}"


def run(runs_dir: str, pattern: str, eps: float, out: str | None) -> dict:
    paths = sorted(glob.glob(str(Path(runs_dir) / pattern / "eval.json")))
    if not paths:
        raise SystemExit(f"no eval.json under {runs_dir}/{pattern}/ — run the ablation first")
    rows = []
    for p in paths:
        label = Path(p).parent.name.replace("sched_", "")
        with open(p) as fh:
            rows.append(to_row(label, extract_metrics(json.load(fh))))
    winner, base_fvu = rank_ideal(rows, eps)
    md = md_report(rows, winner, base_fvu, eps)
    print(md)
    out_dir = Path(out) if out else Path("analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "schedule_ablation.md").write_text(md)
    with open(out_dir / "schedule_ablation.json", "w") as fh:
        json.dump({"winner": winner, "baseline_fvu": base_fvu, "eps": eps, "rows": rows}, fh, indent=2)
    print(f"[agg] wrote {out_dir/'schedule_ablation.md'} and {out_dir/'schedule_ablation.json'}")
    return {"winner": winner, "rows": rows}


def self_check() -> None:
    assert parse_schedule("fixed0") == ("fixed", 0.0)
    assert parse_schedule("rev16") == ("reverse", 16.0)
    # flat FVU 0.207; rev1..rev16 rise in structure but rev8/rev16 drift out of the
    # FVU band. rev4 has the most structure inside the band -> ideal.
    rows = [
        {"label": "fixed0", "mode": "fixed", "lambda0": 0.0, "fvu": 0.207, "sibling": 0.001, "clip": 0.00},
        {"label": "fixed3", "mode": "fixed", "lambda0": 3.0, "fvu": 0.223, "sibling": 0.578, "clip": 0.35},
        {"label": "rev1", "mode": "reverse", "lambda0": 1.0, "fvu": 0.208, "sibling": 0.15, "clip": 0.12},
        {"label": "rev2", "mode": "reverse", "lambda0": 2.0, "fvu": 0.208, "sibling": 0.24, "clip": 0.22},
        {"label": "rev4", "mode": "reverse", "lambda0": 4.0, "fvu": 0.209, "sibling": 0.292, "clip": 0.284},
        {"label": "rev8", "mode": "reverse", "lambda0": 8.0, "fvu": 0.216, "sibling": 0.34, "clip": 0.30},
        {"label": "rev16", "mode": "reverse", "lambda0": 16.0, "fvu": 0.230, "sibling": 0.40, "clip": 0.33},
    ]
    winner, base = rank_ideal(rows, eps=0.005)
    assert base == 0.207, base
    # rev8 (0.216) and rev16 (0.230) and fixed3 (0.223) are outside 0.207+0.005=0.212.
    assert winner == "rev4", winner
    # tighter band would still exclude the higher-FVU high-structure runs
    assert rank_ideal(rows, eps=0.001)[0] == "rev2", "eps=0.001 band excludes rev4(0.209)"
    print("self-check OK")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--glob", dest="pattern", default="sched_*")
    p.add_argument("--eps", type=float, default=0.001,
                   help="FVU band above the flat baseline (default 0.001 = the paper's "
                        "threshold; the ideal lambda_0 is the largest "
                        "start still inside this band)")
    p.add_argument("--out", default=None)
    p.add_argument("--self-check", action="store_true")
    args = p.parse_args()
    if args.self_check:
        self_check()
        return
    run(args.runs_dir, args.pattern, args.eps, args.out)


if __name__ == "__main__":
    main()
