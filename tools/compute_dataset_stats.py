#!/usr/bin/env python3
"""
Compute PGO sample30 dataset statistics for paper Section 4.1.

Outputs per-domain counts, per-class duration statistics, domain-label
joint distribution, and a formatted LaTeX dataset table.

Usage:
    python tools/compute_dataset_stats.py
    python tools/compute_dataset_stats.py --sample 10     # for sample10
    python tools/compute_dataset_stats.py --latex          # output LaTeX table only
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

SOURCE_DOMAINS = ["source_filtered", "source_other", "source_b2", "source_discarded"]
DIFFICULTY_DOMAINS = ["difficulty_easy", "difficulty_medium", "difficulty_hard", "difficulty_background"]
DURATION_DOMAINS = ["duration_short", "duration_medium", "duration_long"]

CLASS_NAMES = ["down", "put grounding rod", "take grounding rod", "up", "verification"]


def load_annotation(sample: str) -> dict:
    path = DATA_DIR / f"pgo_sample{sample}" / "annotations" / f"pgo_sample{sample}.json"
    if not path.exists():
        print(f"ERROR: {path} not found", file=sys.stderr)
        sys.exit(1)
    with open(path) as f:
        return json.load(f)


def compute_stats(db: dict):
    """Compute comprehensive dataset statistics."""
    database = db["database"]
    stats = {
        "total_videos": len(database),
        "total_instances": 0,
        "source_domains": defaultdict(int),
        "difficulty_domains": defaultdict(int),
        "duration_domains": defaultdict(int),
        "per_class": defaultdict(lambda: {"count": 0, "durations": [], "source_domains": defaultdict(int)}),
        "per_split": defaultdict(int),
        "durations_all": [],
    }

    for vid, info in database.items():
        subset = info.get("subset", "unknown")
        stats["per_split"][subset] += 1

        dom = info.get("domain", "unknown")
        stats["source_domains"][dom] += 1

        diff = info.get("difficulty_domain", "unknown")
        stats["difficulty_domains"][diff] += 1

        dur_dom = info.get("duration_domain", "unknown")
        stats["duration_domains"][dur_dom] += 1

        duration = info.get("duration", 0)
        stats["durations_all"].append(duration)

        for ann in info.get("annotations", []):
            label = ann.get("label", "unknown")
            seg = ann.get("segment", [0, 0])
            ann_dur = seg[1] - seg[0]
            stats["total_instances"] += 1
            stats["per_class"][label]["count"] += 1
            stats["per_class"][label]["durations"].append(ann_dur)
            stats["per_class"][label]["source_domains"][dom] += 1

    return stats


def print_stats(stats: dict) -> None:
    """Pretty-print dataset statistics."""
    print("=" * 60)
    print("  PGO Sample30 Dataset Statistics")
    print("=" * 60)
    print(f"  Total videos:          {stats['total_videos']}")
    print(f"  Total action instances:{stats['total_instances']}")
    print(f"  Mean video duration:   {np.mean(stats['durations_all']):.1f}s")
    print(f"  Median video duration: {np.median(stats['durations_all']):.1f}s")
    print()

    print("── Split Distribution ──")
    for split in ["training", "validation", "testing"]:
        print(f"  {split:12s}: {stats['per_split'].get(split, 0)}")
    print()

    print("── Source Domain Distribution ──")
    for dom in SOURCE_DOMAINS:
        print(f"  {dom:20s}: {stats['source_domains'].get(dom, 0)}")
    print()

    print("── Difficulty Domain Distribution ──")
    for dom in DIFFICULTY_DOMAINS:
        print(f"  {dom:25s}: {stats['difficulty_domains'].get(dom, 0)}")
    print()

    print("── Duration Domain Distribution ──")
    for dom in DURATION_DOMAINS:
        print(f"  {dom:20s}: {stats['duration_domains'].get(dom, 0)}")
    print()

    print("── Per-Class Statistics ──")
    print(f"  {'Class':<22s} {'Count':>6s} {'Mean Dur':>9s} {'Median Dur':>10s}")
    print(f"  {'-'*22} {'-'*6} {'-'*9} {'-'*10}")
    for cls in CLASS_NAMES:
        info = stats["per_class"].get(cls, {})
        durs = info.get("durations", [])
        mean_dur = np.mean(durs) if durs else 0
        med_dur = np.median(durs) if durs else 0
        print(f"  {cls:<22s} {info.get('count', 0):>6d} {mean_dur:>8.1f}s {med_dur:>9.1f}s")
    print()

    print("── Per-Class × Source Domain Matrix ──")
    header = f"  {'Class':<22s}"
    for dom in SOURCE_DOMAINS:
        header += f" {dom.replace('source_', ''):>10s}"
    print(header)
    for cls in CLASS_NAMES:
        info = stats["per_class"].get(cls, {})
        row = f"  {cls:<22s}"
        for dom in SOURCE_DOMAINS:
            row += f" {info.get('source_domains', {}).get(dom, 0):>10d}"
        print(row)


def generate_latex_stats(stats: dict) -> str:
    """Generate a LaTeX table for the dataset section."""
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"  \centering")
    lines.append(r"  \caption{PGO dataset statistics (sample30).}")
    lines.append(r"  \label{tab:dataset}")
    lines.append(r"  \begin{tabular}{lrrrrr}")
    lines.append(r"    \toprule")
    lines.append(r"    & \multicolumn{5}{c}{Source Domain} \\")
    lines.append(r"    \cmidrule(lr){2-6}")
    src_short = [d.replace("source_", "") for d in SOURCE_DOMAINS]
    lines.append(r"    Action Class & " + " & ".join(src_short) + r" & Total \\")
    lines.append(r"    \midrule")
    for cls in CLASS_NAMES:
        info = stats["per_class"].get(cls, {})
        counts = [str(info.get("source_domains", {}).get(d, 0)) for d in SOURCE_DOMAINS]
        total = info.get("count", 0)
        lines.append(r"    " + cls + r" & " + " & ".join(counts) + f" & {total} \\\\")
    lines.append(r"    \midrule")
    dom_totals = [str(stats["source_domains"].get(d, 0)) for d in SOURCE_DOMAINS]
    lines.append(r"    Total videos & " + " & ".join(dom_totals) + f" & {stats['total_videos']} \\\\")
    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Compute PGO dataset statistics")
    parser.add_argument("--sample", type=str, default="30", help="Sample ratio: 10 or 30")
    parser.add_argument("--latex", action="store_true", help="Output LaTeX table only")
    args = parser.parse_args()

    db = load_annotation(args.sample)
    stats = compute_stats(db)

    if args.latex:
        print(generate_latex_stats(stats))
    else:
        print_stats(stats)
        print()
        print("── LaTeX Table ──")
        print(generate_latex_stats(stats))


if __name__ == "__main__":
    main()
