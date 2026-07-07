#!/usr/bin/env python3
"""
Generate LaTeX-ready result tables from results_summary.json.

Usage:
    python tools/generate_latex_tables.py                          # print all tables
    python tools/generate_latex_tables.py --results results.json    # from specific file
    python tools/generate_latex_tables.py --table main             # main results only
    python tools/generate_latex_tables.py --table ablation         # ablation only
    python tools/generate_latex_tables.py --output tables.tex      # write to file
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "logs" / "pgo_streamlined" / "results_summary.json"

SOURCE_DOMAINS = ["source_b2", "source_filtered", "source_other", "source_discarded"]
DOMAIN_LABELS = {
    "source_b2": "B2",
    "source_filtered": "Filtered",
    "source_other": "Other",
    "source_discarded": "Discarded",
}
TIOU_THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]


def load_results(path: Path) -> list[dict]:
    if not path.exists():
        print(f"ERROR: {path} not found. Run aggregate_results.py first.", file=sys.stderr)
        sys.exit(1)
    with open(path) as f:
        return json.load(f)


def _get_map(rows: list[dict], model: str, domain: str) -> str:
    for r in rows:
        if r.get("model") == model and r.get("domain") == domain:
            if r.get("Avg_mAP") is not None:
                return f"{r['Avg_mAP'] * 100:.2f}"
    return "—"


def _get_map_by_label(rows: list[dict], label: str) -> str:
    for r in rows:
        if r.get("label") == label:
            if r.get("Avg_mAP") is not None:
                return f"{r['Avg_mAP'] * 100:.2f}"
    return "—"


def generate_main_table(rows: list[dict]) -> str:
    """Table 1: Main Results — Source Domain Leave-One-Out."""
    models = [
        ("ActionFormer", "ActionFormer"),
        ("GDTADActionFormer", "GDTAD (Ours)"),
        ("CSCANTransformer", "CSCAN-T"),
        ("CSCANMamba2", "CSCAN-M"),
    ]

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"  \centering")
    lines.append(r"  \caption{Main results: source domain leave-one-out on PGO.}")
    lines.append(r"  \label{tab:main}")
    lines.append(r"  \begin{tabular}{l" + "c" * len(SOURCE_DOMAINS) + "c}")
    lines.append(r"    \toprule")
    lines.append(r"    Method & " + " & ".join(DOMAIN_LABELS[d] for d in SOURCE_DOMAINS) + r" & Avg. \\")
    lines.append(r"    \midrule")

    for model_key, model_name in models:
        vals = [_get_map(rows, model_key, d) for d in SOURCE_DOMAINS]
        numeric = [float(v) for v in vals if v != "—"]
        avg = f"{sum(numeric)/len(numeric):.2f}" if numeric else "—"
        # Bold best in each column
        lines.append(r"    " + model_name + r" & " + " & ".join(vals) + f" & {avg} \\\\")

    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def generate_main_detailed_table(rows: list[dict]) -> str:
    """Table 1 (detailed): per-tIoU mAP for ActionFormer vs GDTAD on each domain."""
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"  \centering")
    lines.append(r"  \caption{Per-tIoU mAP on source domain generalization.}")
    lines.append(r"  \label{tab:main_detailed}")
    lines.append(r"  \begin{tabular}{ll" + "c" * len(TIOU_THRESHOLDS) + "c}")
    lines.append(r"    \toprule")
    lines.append(r"    Domain & Method & " + " & ".join(f"@{t}" for t in TIOU_THRESHOLDS) + r" & Avg. \\")
    lines.append(r"    \midrule")

    for dom in SOURCE_DOMAINS:
        dom_label = DOMAIN_LABELS[dom]
        first = True
        for model_key, model_name in [("ActionFormer", "AF"), ("GDTADActionFormer", "GDTAD")]:
            match = [r for r in rows if r.get("model") == model_key and r.get("domain") == dom]
            if match and match[0].get("status") == "ok":
                r = match[0]
                tious = [f"{r.get(f'mAP@{t}', 0) * 100:.2f}" for t in TIOU_THRESHOLDS]
                avg = f"{r.get('Avg_mAP', 0) * 100:.2f}"
                label = dom_label if first else ""
                lines.append(r"    " + label + r" & " + model_name + r" & " + " & ".join(tious) + f" & {avg} \\\\")
                first = False

    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def generate_ablation_table(rows: list[dict]) -> str:
    """Table 2: Ablation Study."""
    ablations = [
        ("E05_GDTAD_src_b2", "GDTAD (full)"),
        ("E11_no_align", "w/o $\\mathcal{L}_{\\text{align}}$"),
        ("E12_no_aug", "w/o $\\mathcal{L}_{\\text{aug}}$"),
        ("E13_no_basis", "w/o basis reg."),
        ("E14_no_dad", "w/o DAD"),
        ("E15_bases8", "$K=8$ bases"),
    ]

    full_val = None
    for r in rows:
        if r.get("label") == "E05_GDTAD_src_b2" and r.get("Avg_mAP") is not None:
            full_val = r["Avg_mAP"] * 100
            break

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"  \centering")
    lines.append(r"  \caption{Ablation study on PGO source\_b2.}")
    lines.append(r"  \label{tab:ablation}")
    lines.append(r"  \begin{tabular}{lcc}")
    lines.append(r"    \toprule")
    lines.append(r"    Variant & Avg mAP (\%) & $\\Delta$ \\")
    lines.append(r"    \midrule")

    for label, name in ablations:
        v_str = _get_map_by_label(rows, label)
        if v_str != "—" and full_val is not None:
            delta = float(v_str) - full_val
            delta_str = f"${delta:+.2f}$"
            if delta < 0:
                delta_str = f"\\textcolor{{red}}{{{delta_str}}}"
        else:
            delta_str = "—"
        lines.append(r"    " + name + r" & " + v_str + r" & " + delta_str + r" \\")

    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def generate_difficulty_table(rows: list[dict]) -> str:
    """Table 3: Difficulty Domain Generalization."""
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"  \centering")
    lines.append(r"  \caption{Cross-domain generalization: difficulty on PGO.}")
    lines.append(r"  \label{tab:difficulty}")
    lines.append(r"  \begin{tabular}{lcc}")
    lines.append(r"    \toprule")
    lines.append(r"    Method & Hard & Easy \\")
    lines.append(r"    \midrule")

    for model_key, model_name in [("ActionFormer", "ActionFormer"), ("GDTADActionFormer", "GDTAD (Ours)")]:
        hard = _get_map(rows, model_key, "difficulty_hard")
        easy = _get_map(rows, model_key, "difficulty_easy")
        lines.append(r"    " + model_name + r" & " + hard + r" & " + easy + r" \\")

    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def generate_sensitivity_table(rows: list[dict]) -> str:
    """Table: Parameter sensitivity (lambda_dom)."""
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"  \centering")
    lines.append(r"  \caption{Parameter sensitivity: $\\lambda_{\\text{dom}}$ on PGO source\_b2.}")
    lines.append(r"  \label{tab:sensitivity}")
    lines.append(r"  \begin{tabular}{lc}")
    lines.append(r"    \toprule")
    lines.append(r"    $\\lambda_{\\text{dom}}$ & Avg mAP (\%) \\")
    lines.append(r"    \midrule")

    for label, lam in [("E05_GDTAD_src_b2", 0.5), ("E20_domw1", 1.0)]:
        v = _get_map_by_label(rows, label)
        lines.append(r"    " + str(lam) + r" & " + v + r" \\")

    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Generate LaTeX result tables")
    parser.add_argument("--results", type=str, default="", help="Path to results_summary.json")
    parser.add_argument("--table", type=str, default="all",
                        choices=["all", "main", "main_detailed", "ablation", "difficulty", "sensitivity"],
                        help="Which table(s) to generate")
    parser.add_argument("--output", type=str, default="", help="Write to file instead of stdout")
    args = parser.parse_args()

    results_path = Path(args.results) if args.results else DEFAULT_RESULTS
    rows = load_results(results_path)

    generators = {
        "main": generate_main_table,
        "main_detailed": generate_main_detailed_table,
        "ablation": generate_ablation_table,
        "difficulty": generate_difficulty_table,
        "sensitivity": generate_sensitivity_table,
    }

    if args.table == "all":
        output_parts = []
        for name, gen in generators.items():
            try:
                output_parts.append(f"% ── {name} ──")
                output_parts.append(gen(rows))
                output_parts.append("")
            except Exception as e:
                output_parts.append(f"% ERROR generating {name}: {e}")
                output_parts.append("")
        output = "\n".join(output_parts)
    else:
        try:
            output = generators[args.table](rows)
        except Exception as e:
            print(f"ERROR: {e}", file=sys.stderr)
            sys.exit(1)

    if args.output:
        with open(args.output, "w") as f:
            f.write(output)
        print(f"LaTeX tables written to {args.output}")
    else:
        print(output)


if __name__ == "__main__":
    main()
