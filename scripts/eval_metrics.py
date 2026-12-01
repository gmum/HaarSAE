#!/usr/bin/env python
"""Shared extractor: pull the headline metrics out of an evaluate.py eval.json.

Used by aggregate_schedule.py and aggregate_backbone_comparison.py. Kept in its
own module so those aggregators do not depend on any particular seed-aggregation
script (the decisive-control multi-seed aggregator lives in aggregate_seeds.py
and reads a different artifact).
"""

from __future__ import annotations


def extract_metrics(report: dict) -> dict[str, float]:
    """FVU (population + MSAE formula), sibling correlation at LCA depth d-1, and
    CLIP lift at h=0 (centered) from one evaluate.py eval.json report."""
    out: dict[str, float] = {}
    fvu = report.get("fvu", {})
    out["FVU (population)"] = fvu.get("fvu")
    out["FVU (MSAE formula)"] = fvu.get("fvu_msae")

    sib = report.get("sibling_corr", {})
    if sib:
        d1 = str(max(int(h) for h in sib))  # leaf-adjacent siblings = LCA depth d-1
        out[f"sibling ReLU (LCA {d1})"] = sib[d1].get("relu")
        out[f"sibling signed (LCA {d1})"] = sib[d1].get("signed")

    clip = report.get("clip_lift_centered") or report.get("clip_lift") or {}
    if "0" in clip:
        out["CLIP ReLU lift (h=0, centered)"] = clip["0"].get("relu_lift")
        out["CLIP signed lift (h=0, centered)"] = clip["0"].get("signed_lift")
    return out
