#!/usr/bin/env python3
"""Master script: generate all paper figures in one pass.

Usage:
    python tools/plot/plot_all.py                           # all plots
    python tools/plot/plot_all.py --results results.json     # from a specific results file
    python tools/plot/plot_all.py --output-dir logs/figs    # custom output dir
    python tools/plot/plot_all.py --skip tsne,confusion     # skip heavy plots
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = ROOT / "logs" / "pgo_streamlined" / "results_summary.json"


def load_results(path: Path) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Generate all DRTAD paper figures")
    parser.add_argument("--results", type=str, default="",
                        help="Path to results_summary.json (default: logs/pgo_streamlined/results_summary.json)")
    parser.add_argument("--output-dir", type=str, default="logs/pgo_streamlined/plots",
                        help="Output directory for plots")
    parser.add_argument("--skip", type=str, default="",
                        help="Comma-separated plots to skip: source_dg,ablation,per_class,training,tsne,confusion,difficulty")
    args = parser.parse_args()

    results_path = Path(args.results) if args.results else DEFAULT_RESULTS
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not results_path.exists():
        print(f"[plot_all] Results file not found: {results_path}")
        print("[plot_all] Run experiments first, then: python tools/aggregate_results.py")
        print("[plot_all] Attempting to aggregate now...")
        # Try running aggregate_results.py first
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "tools" / "aggregate_results.py"),
                        "--output-dir", str(results_path.parent)])

    if not results_path.exists():
        print("[plot_all] Still no results file. Cannot generate plots.")
        sys.exit(1)

    rows = load_results(results_path)
    if not rows:
        print("[plot_all] Empty results. Cannot generate plots.")
        sys.exit(1)

    skip = set(x.strip() for x in args.skip.split(",") if x.strip())

    plots = [
        ("source_dg", "fig_source_dg_bars.png", "plot_source_dg", "Source DG bar chart (Fig 3)"),
        ("ablation", "fig_ablation_waterfall.png", "plot_ablation", "Ablation waterfall (Fig 4)"),
        ("per_class", "fig_per_class_radar.png", "plot_per_class", "Per-class radar (Fig 5)"),
        ("training", "fig_training_curves.png", "plot_training", "Training curves (Fig 8)"),
        ("tsne", "fig_tsne_features.png", "plot_tsne", "tSNE features (Fig 6)"),
        ("confusion", "fig_domain_confusion.png", "plot_domain_confusion", "Domain confusion (Fig 7)"),
        ("difficulty", "fig_difficulty_dg.png", "plot_difficulty", "Difficulty DG (Fig 9)"),
    ]

    generated = 0
    failed = 0

    for key, filename, module_name, desc in plots:
        if key in skip:
            print(f"[plot_all] SKIP  {desc}")
            continue

        out_path = output_dir / filename
        print(f"[plot_all] GEN   {desc} → {out_path}")

        try:
            mod = __import__(f"tools.plot.{module_name}", fromlist=["plot_fn"])
            # Map module name to function name
            fn_map = {
                "plot_source_dg": "plot_source_dg_bars",
                "plot_ablation": "plot_ablation_waterfall",
                "plot_per_class": "plot_per_class_radar",
                "plot_training": "plot_training_curves",
                "plot_tsne": "plot_tsne",
                "plot_domain_confusion": "plot_domain_confusion",
                "plot_difficulty": "plot_difficulty_dg",
            }
            fn = getattr(mod, fn_map[module_name])
            fn(rows, out_path)
            generated += 1
        except Exception as e:
            print(f"[plot_all] FAIL  {desc}: {e}")
            failed += 1

    print(f"\n[plot_all] Done. Generated: {generated}, Failed: {failed}, Skipped: {len(skip)}")
    print(f"[plot_all] Output directory: {output_dir}")


if __name__ == "__main__":
    main()
