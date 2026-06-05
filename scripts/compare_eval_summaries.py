#!/usr/bin/env python3
"""Compare two summary.txt files produced by eval/global_human/launch.py.

Prints a side-by-side table (baseline / optimized / Δ) with an arrow showing
whether each delta is an improvement (↓ for "lower is better" metrics,
↑ for "higher is better"). N/A values are passed through.

Usage:
    python scripts/compare_eval_summaries.py \\
        /work/.../<ts>_smoke_ab/baseline/summary.txt \\
        /work/.../<ts>_smoke_ab/optimized/summary.txt
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path


# ---------------------------------------------------------------------------
# Section-aware parser. Mirrors `_parse_sample_summary` in launch.py except
# the section keys we read from the *top-level* summary.txt are the same as
# those in per-sample summaries (same get_summary_log generator).
# ---------------------------------------------------------------------------

_SECTIONS = [
    ("Camera Coordinate Metrics", {
        "PVE": "ca_pve",
        "PA-PVE": "pa_pve",
        "Metric-PVE": "me_pve",
        "MPJPE": "ca_mpjpe",
        "PA-MPJPE": "pa_mpjpe",
        "Metric-MPJPE": "me_mpjpe",
        "Root-Error": "rt_error",
    }),
    ("Global Coordinate Metrics", {
        "W-MPJPE": "wa2_mpjpe",
        "WA-MPJPE": "waa_mpjpe",
        "RTE": "rte",
        "Scaled-RTE": "rte_scaled",
        "Jitter": "jitter",
        "Foot-Sliding": "fs",
    }),
    ("Self-Penetration Metrics", {
        "N-Collisions": "sp_n_collisions",
        "Buffer-Used (%)": "sp_frac_buffer_filled",
        "N-Faces-Coll": "sp_n_faces_colliding",
        "Faces-Coll (%)": "sp_frac_faces_colliding",
    }),
    ("Human-Human Penetration Metrics", {
        "N-Collisions": "ip_n_collisions",
        "Buffer-Used (%)": "ip_frac_buffer_filled",
        "N-Faces-Coll": "ip_n_faces_colliding",
        "Faces-Coll (%)": "ip_frac_faces_colliding",
    }),
    ("Human-Human SDF Penetration", {
        "Total Depth (mm)": "hh_sdf_total_depth_mm",
        "Intersection Ratio %": "hh_sdf_intersection_ratio",
    }),
    ("Detection Metrics", {
        "Precision": "precision",
        "Recall": "recall",
        "F1-Score": "f1_score",
    }),
]

# Which metric keys are "higher is better"; everything else (errors,
# penetrations) is "lower is better".
HIGHER_IS_BETTER = {"precision", "recall", "f1_score"}

# Pretty display order (key -> display label, unit). Empty unit -> printed bare.
DISPLAY = {
    "ca_pve":      ("PVE",          "mm"),
    "pa_pve":      ("PA-PVE",       "mm"),
    "me_pve":      ("Metric-PVE",   "mm"),
    "ca_mpjpe":    ("MPJPE",        "mm"),
    "pa_mpjpe":    ("PA-MPJPE",     "mm"),
    "me_mpjpe":    ("Metric-MPJPE", "mm"),
    "rt_error":    ("Root-Error",   "mm"),
    "wa2_mpjpe":   ("W-MPJPE",      "cm"),
    "waa_mpjpe":   ("WA-MPJPE",     "cm"),
    "rte":         ("RTE",          "cm"),
    "rte_scaled":  ("Scaled-RTE",   ""),
    "jitter":      ("Jitter",       ""),
    "fs":          ("Foot-Sliding", ""),
    "sp_n_collisions":         ("Selfpen N-Collisions",   ""),
    "sp_frac_buffer_filled":   ("Selfpen Buffer-Used",    "%"),
    "sp_n_faces_colliding":    ("Selfpen N-Faces-Coll",   ""),
    "sp_frac_faces_colliding": ("Selfpen Faces-Coll",     "%"),
    "ip_n_collisions":         ("Humhum N-Collisions",    ""),
    "ip_frac_buffer_filled":   ("Humhum Buffer-Used",     "%"),
    "ip_n_faces_colliding":    ("Humhum N-Faces-Coll",    ""),
    "ip_frac_faces_colliding": ("Humhum Faces-Coll",      "%"),
    "hh_sdf_total_depth_mm":   ("Humhum-SDF Total Depth", "mm"),
    "hh_sdf_intersection_ratio": ("Humhum-SDF Ratio",     "%"),
    "precision":   ("Precision",    "%"),
    "recall":      ("Recall",       "%"),
    "f1_score":    ("F1",           "%"),
}


def parse_summary(path: Path) -> dict[str, float | None]:
    """Parse a summary.txt, returning {metric_key: value or None for N/A}.

    Section-aware: identifies which section a `  LABEL: VALUE` line belongs
    to by scanning for the section header substring, then maps LABEL via
    that section's label->key dict. Robust to the duplicate "N-Collisions"
    labels in Self-Penetration vs. Human-Human Penetration sections.
    """
    values: dict[str, float | None] = {}
    current_map: dict[str, str] | None = None

    line_re = re.compile(r"^\s+([A-Za-z][A-Za-z0-9 \-/()%.]*?):\s+(\S+)\s*$")

    with open(path) as f:
        for raw in f:
            line = raw.rstrip("\n")
            stripped = line.strip()
            # Section detection: header lines are not indented and contain a
            # known section substring.
            new_map = None
            for needle, label_map in _SECTIONS:
                if needle in stripped and not line.startswith("  "):
                    new_map = label_map
                    break
            if new_map is not None:
                current_map = new_map
                continue
            if current_map is None:
                continue
            m = line_re.match(line)
            if not m:
                continue
            label, raw_val = m.group(1).strip(), m.group(2).strip()
            key = current_map.get(label)
            if key is None:
                continue
            try:
                values[key] = float(raw_val)
            except ValueError:
                values[key] = None  # "N/A"
    return values


def fmt_val(v: float | None, unit: str) -> str:
    if v is None:
        return "  N/A"
    if unit == "%":
        return f"{v:7.3f}"
    return f"{v:7.3f}"


def fmt_delta(baseline: float | None, optimized: float | None, key: str) -> str:
    if baseline is None or optimized is None:
        return "    --"
    delta = optimized - baseline
    higher_better = key in HIGHER_IS_BETTER
    improved = (delta > 0) if higher_better else (delta < 0)
    arrow = "↑" if delta > 0 else ("↓" if delta < 0 else "·")
    marker = "✓" if improved else (" " if delta == 0 else "✗")
    return f"{delta:+7.3f} {arrow} {marker}"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline", type=Path, help="baseline summary.txt")
    parser.add_argument("optimized", type=Path, help="optimized summary.txt")
    args = parser.parse_args()

    b = parse_summary(args.baseline)
    o = parse_summary(args.optimized)

    print(f"\nBaseline:  {args.baseline}")
    print(f"Optimized: {args.optimized}\n")
    print(f"{'Metric':<28} {'Unit':<5} {'Baseline':>9} {'Optimized':>10} {'Δ':>14}")
    print("-" * 74)

    last_group = None
    for key, (label, unit) in DISPLAY.items():
        # Group separator: blank line between Camera / Global / Penetration /
        # Detection clusters. Pick a coarse grouping from the key prefix.
        if key.startswith(("sp_", "ip_", "hh_sdf")):
            group = "pen"
        elif key in ("precision", "recall", "f1_score"):
            group = "det"
        elif key in ("wa2_mpjpe", "waa_mpjpe", "rte", "rte_scaled", "jitter", "fs"):
            group = "global"
        else:
            group = "camera"
        if last_group is not None and group != last_group:
            print()
        last_group = group

        bv, ov = b.get(key), o.get(key)
        # If neither run has the metric, skip it (e.g. video-only seq has no
        # Global Coordinate metrics).
        if bv is None and ov is None:
            continue
        print(f"{label:<28} {unit:<5} {fmt_val(bv, unit):>9} {fmt_val(ov, unit):>10} {fmt_delta(bv, ov, key):>14}")
    print()


if __name__ == "__main__":
    main()
