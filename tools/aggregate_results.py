#!/usr/bin/env python3
"""
Aggregate results from the 20 streamlined DRTAD PGO experiments.

Reads result_detection.json from each experiment's output dir,
produces summary tables (JSON/CSV/MD), and generates paper charts.

Usage:
    python tools/aggregate_results.py                    # aggregate all 20 exps
    python tools/aggregate_results.py --plot             # aggregate + generate charts
    python tools/aggregate_results.py --exps 1,5,11      # specific experiments only
    python tools/aggregate_results.py --output-dir logs/my_run  # custom output dir
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from collections import defaultdict


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_EXPS_DIR = ROOT / "exps" / "pgo"

# ── experiment manifest (mirrors train_pgo_streamlined.sh) ──────────────
MANIFEST = [
    ("E01_AF_src_b2",              "actionformer_pgo_sample30_source_b2",              "ActionFormer",     "source",       "source_b2",        "4.3_Main"),
    ("E02_AF_src_filtered",        "actionformer_pgo_sample30_source_filtered",        "ActionFormer",     "source",       "source_filtered",  "4.3_Main"),
    ("E03_AF_src_other",           "actionformer_pgo_sample30_source_other",           "ActionFormer",     "source",       "source_other",     "4.3_Main"),
    ("E04_AF_src_discarded",       "actionformer_pgo_sample30_source_discarded",       "ActionFormer",     "source",       "source_discarded", "4.3_Main"),
    ("E05_GDTAD_src_b2",           "gdtad_actionformer_pgo_sample30_source_b2",         "GDTADActionFormer","source",       "source_b2",        "4.3_Main"),
    ("E06_GDTAD_src_filtered",     "gdtad_actionformer_pgo_sample30_source_filtered",   "GDTADActionFormer","source",       "source_filtered",  "4.3_Main"),
    ("E07_GDTAD_src_other",        "gdtad_actionformer_pgo_sample30_source_other",      "GDTADActionFormer","source",       "source_other",     "4.3_Main"),
    ("E08_GDTAD_src_discarded",    "gdtad_actionformer_pgo_sample30_source_discarded",  "GDTADActionFormer","source",       "source_discarded", "4.3_Main"),
    ("E09_CSCAN-T_src_b2",         "cscan_transformer_pgo_sample30_source_b2",          "CSCANTransformer", "source",       "source_b2",        "4.3_Main"),
    ("E10_CSCAN-M_src_b2",         "cscan_mamba2_pgo_sample30_source_b2",               "CSCANMamba2",      "source",       "source_b2",        "4.3_Main"),
    ("E11_no_align",               "gdtad_actionformer_no_align_pgo_sample30_source_b2",  "GDTAD_no_align",   "source",       "source_b2",        "4.4_Ablation"),
    ("E12_no_aug",                 "gdtad_actionformer_no_aug_pgo_sample30_source_b2",    "GDTAD_no_aug",     "source",       "source_b2",        "4.4_Ablation"),
    ("E13_no_basis",               "gdtad_actionformer_no_basis_reg_pgo_sample30_source_b2","GDTAD_no_basis",  "source",       "source_b2",        "4.4_Ablation"),
    ("E14_no_dad",                 "gdtad_actionformer_no_dad_pgo_sample30_source_b2",    "GDTAD_no_dad",     "source",       "source_b2",        "4.4_Ablation"),
    ("E15_bases8",                 "gdtad_actionformer_bases8_pgo_sample30_source_b2",    "GDTAD_K8",         "source",       "source_b2",        "4.4_Ablation"),
    ("E16_AF_diff_hard",           "actionformer_pgo_sample30_difficulty_hard",          "ActionFormer",     "difficulty",   "difficulty_hard",  "4.5_DiffDG"),
    ("E17_GDTAD_diff_hard",        "gdtad_actionformer_pgo_sample30_difficulty_hard",    "GDTADActionFormer","difficulty",   "difficulty_hard",  "4.5_DiffDG"),
    ("E18_AF_diff_easy",           "actionformer_pgo_sample30_difficulty_easy",          "ActionFormer",     "difficulty",   "difficulty_easy",  "4.5_DiffDG"),
    ("E19_GDTAD_diff_easy",        "gdtad_actionformer_pgo_sample30_difficulty_easy",    "GDTADActionFormer","difficulty",   "difficulty_easy",  "4.5_DiffDG"),
    ("E20_domw1",                  "gdtad_actionformer_domw1_pgo_sample30_source_b2",    "GDTAD_domw1",      "source",       "source_b2",        "4.6_Sensitivity"),
]

TIOU_THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]
CLASS_NAMES = ["down", "put grounding rod", "take grounding rod", "up", "verification"]


def load_result(work_dir: str, exps_dir: Path = DEFAULT_EXPS_DIR) -> dict | None:
    """Load result_detection.json from an experiment work dir."""
    result_path = exps_dir / work_dir / "outputs" / "result_detection.json"
    if not result_path.exists():
        return None
    with open(result_path) as f:
        return json.load(f)


def parse_mAP(result: dict) -> dict[str, float]:
    """Extract per-tIoU mAP and Avg mAP from result dict."""
    maps = {}
    if "mAP" in result:
        for t in TIOU_THRESHOLDS:
            key = str(t)
            if key in result["mAP"]:
                maps[f"mAP@{t}"] = float(result["mAP"][key])
        maps["Avg_mAP"] = float(result["mAP"].get("Avg_mAP", result["mAP"].get("average", 0)))
    return maps


def parse_per_class(result: dict) -> dict[str, dict[str, float]]:
    """Extract per-class AP at each tIoU."""
    per_class = {}
    if "per_class" in result:
        for cls_name, aps in result["per_class"].items():
            per_class[cls_name] = {str(t): float(aps.get(str(t), 0)) for t in TIOU_THRESHOLDS}
    return per_class


def aggregate(exps_filter: list[int] | None = None, exps_dir: Path = DEFAULT_EXPS_DIR) -> list[dict]:
    """Collect results for all (or filtered) experiments."""
    rows = []
    for i, (label, work_dir, model, group, domain, section) in enumerate(MANIFEST):
        exp_num = i + 1
        if exps_filter and exp_num not in exps_filter:
            continue

        result = load_result(work_dir, exps_dir)
        row = {
            "exp_num": exp_num,
            "label": label,
            "work_dir": work_dir,
            "model": model,
            "group": group,
            "domain": domain,
            "section": section,
            "status": "ok" if result else "missing",
        }
        if result:
            row.update(parse_mAP(result))
            row["per_class"] = parse_per_class(result)
        rows.append(row)
    return rows


def write_summary_json(rows: list[dict], path: Path) -> None:
    with open(path, "w") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False, default=str)
    print(f"[aggregate] JSON summary written to {path}")


def write_summary_csv(rows: list[dict], path: Path) -> None:
    flat_rows = []
    for r in rows:
        fr = {k: v for k, v in r.items() if k != "per_class"}
        flat_rows.append(fr)
    if flat_rows:
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=flat_rows[0].keys())
            writer.writeheader()
            writer.writerows(flat_rows)
    print(f"[aggregate] CSV summary written to {path}")


def write_summary_md(rows: list[dict], path: Path) -> None:
    """Generate a markdown summary suitable for paper drafting."""
    lines = []
    lines.append("# DRTAD PGO Experiment Results")
    lines.append("")
    lines.append(f"*Auto-generated at {Path.cwd()}*")
    lines.append("")

    # ── Main Results Table (source domain DG) ──
    lines.append("## Main Results: Source Domain Leave-One-Out")
    lines.append("")
    source_rows = [r for r in rows if r["group"] == "source" and r["section"] == "4.3_Main"]
    domains_sorted = ["source_b2", "source_filtered", "source_other", "source_discarded"]
    models_sorted = ["ActionFormer", "GDTADActionFormer", "CSCANTransformer", "CSCANMamba2"]

    # Header
    header = "| Model | " + " | ".join(domains_sorted) + " |"
    lines.append(header)
    lines.append("|" + "---|" * (len(domains_sorted) + 1))

    for model in models_sorted:
        cells = [model]
        for dom in domains_sorted:
            match = [r for r in source_rows if r["model"] == model and r["domain"] == dom]
            if match and match[0].get("Avg_mAP") is not None:
                cells.append(f"{match[0]['Avg_mAP']:.4f}")
            else:
                cells.append("—")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    # ── Ablation Table ──
    lines.append("## Ablation Study (on source_b2)")
    lines.append("")
    ablation_rows = [r for r in rows if r["section"] == "4.4_Ablation"]
    # Add full GDTAD as reference
    full_gdtad = [r for r in rows if r["label"] == "E05_GDTAD_src_b2"]
    ablation_labels = ["E05_GDTAD_src_b2", "E11_no_align", "E12_no_aug", "E13_no_basis", "E14_no_dad", "E15_bases8"]
    ablation_names = {
        "E05_GDTAD_src_b2": "GDTAD (full)",
        "E11_no_align": "w/o L_align",
        "E12_no_aug": "w/o L_aug",
        "E13_no_basis": "w/o basis reg",
        "E14_no_dad": "w/o DAD",
        "E15_bases8": "K=8 bases",
    }

    lines.append("| Variant | Avg mAP | Δ |")
    lines.append("|---|---|---|")
    full_map = None
    for r in rows:
        if r["label"] == "E05_GDTAD_src_b2" and r.get("Avg_mAP") is not None:
            full_map = r["Avg_mAP"]
            break

    for al in ablation_labels:
        name = ablation_names.get(al, al)
        match = [r for r in rows if r["label"] == al]
        if match and match[0].get("Avg_mAP") is not None:
            v = match[0]["Avg_mAP"]
            delta = f"{v - full_map:+.4f}" if full_map is not None else "—"
            lines.append(f"| {name} | {v:.4f} | {delta} |")
        else:
            lines.append(f"| {name} | — | — |")
    lines.append("")

    # ── Difficulty DG Table ──
    lines.append("## Cross-Domain: Difficulty Generalization")
    lines.append("")
    diff_rows = [r for r in rows if r["section"] == "4.5_DiffDG"]
    lines.append("| Method | difficulty_hard | difficulty_easy |")
    lines.append("|---|---|---|")
    for model in ["ActionFormer", "GDTADActionFormer"]:
        hard = [r for r in diff_rows if r["model"] == model and r["domain"] == "difficulty_hard"]
        easy = [r for r in diff_rows if r["model"] == model and r["domain"] == "difficulty_easy"]
        h_str = f"{hard[0]['Avg_mAP']:.4f}" if hard and hard[0].get("Avg_mAP") is not None else "—"
        e_str = f"{easy[0]['Avg_mAP']:.4f}" if easy and easy[0].get("Avg_mAP") is not None else "—"
        lines.append(f"| {model} | {h_str} | {e_str} |")
    lines.append("")

    # ── Parameter Sensitivity ──
    lines.append("## Parameter Sensitivity: λ_dom")
    lines.append("")
    sens_rows = [r for r in rows if r["label"] in ("E05_GDTAD_src_b2", "E20_domw1")]
    lines.append("| λ_dom | Avg mAP |")
    lines.append("|---|---|")
    for r in sens_rows:
        name = "0.5" if "GDTAD_src_b2" in r["label"] else "1.0"
        v = f"{r['Avg_mAP']:.4f}" if r.get("Avg_mAP") is not None else "—"
        lines.append(f"| {name} | {v} |")
    lines.append("")

    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"[aggregate] Markdown summary written to {path}")


def generate_plots(rows: list[dict], output_dir: Path, exps_dir: Path = DEFAULT_EXPS_DIR) -> None:
    """Generate paper charts by delegating to tools/plot/ modules."""
    try:
        from tools.plot import (
            plot_source_dg_bars,
            plot_ablation_waterfall,
            plot_per_class_radar,
            plot_training_curves,
        )
    except ImportError as e:
        print(f"[aggregate] Cannot import plot modules: {e}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    plot_source_dg_bars(rows, output_dir / "fig_source_dg_bars.png")
    plot_ablation_waterfall(rows, output_dir / "fig_ablation_waterfall.png")
    plot_per_class_radar(rows, output_dir / "fig_per_class_radar.png")
    plot_training_curves(rows, output_dir / "fig_training_curves.png", exps_dir=exps_dir)

    # Also generate the advanced plots if dependencies are available
    try:
        from tools.plot.plot_tsne import plot_tsne
        plot_tsne(rows, output_dir / "fig_tsne_features.png")
    except Exception as e:
        print(f"[aggregate] tSNE plot skipped: {e}")

    try:
        from tools.plot.plot_domain_confusion import plot_domain_confusion
        plot_domain_confusion(rows, output_dir / "fig_domain_confusion.png")
    except Exception as e:
        print(f"[aggregate] Domain confusion plot skipped: {e}")

    try:
        from tools.plot.plot_difficulty import plot_difficulty_dg
        plot_difficulty_dg(rows, output_dir / "fig_difficulty_dg.png")
    except Exception as e:
        print(f"[aggregate] Difficulty DG plot skipped: {e}")

    print(f"[aggregate] Plots written to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Aggregate DRTAD PGO experiment results")
    parser.add_argument("--exps", type=str, default="", help="Comma-separated experiment numbers, e.g. 1,5,11")
    parser.add_argument("--exps-root", type=str, default="exps/pgo", help="Experiment root containing work dirs")
    parser.add_argument("--output-dir", type=str, default="logs/pgo_streamlined", help="Output directory for summaries")
    parser.add_argument("--plot", action="store_true", help="Generate paper charts (requires matplotlib)")
    args = parser.parse_args()

    exps_filter = None
    if args.exps:
        exps_filter = [int(x.strip()) for x in args.exps.split(",") if x.strip()]

    exps_dir = Path(args.exps_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = aggregate(exps_filter, exps_dir)
    if not rows:
        print("[aggregate] No results found. Run experiments first.")
        sys.exit(1)

    ok = sum(1 for r in rows if r["status"] == "ok")
    missing = sum(1 for r in rows if r["status"] == "missing")
    print(f"[aggregate] Collected {ok} results, {missing} missing")

    write_summary_json(rows, output_dir / "results_summary.json")
    write_summary_csv(rows, output_dir / "results_summary.csv")
    write_summary_md(rows, output_dir / "results_summary.md")

    if args.plot:
        plot_dir = output_dir / "plots"
        generate_plots(rows, plot_dir, exps_dir=exps_dir)


if __name__ == "__main__":
    main()
