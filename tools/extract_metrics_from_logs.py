#!/usr/bin/env python3
"""
Extract mAP metrics from training log files and update result_detection.json.
This avoids the multiprocessing issues with the evaluator.
"""
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPS_DIR = ROOT / "exps" / "pgo"

MANIFEST = [
    ("E01_AF_src_b2",              "actionformer_pgo_sample30_source_b2"),
    ("E02_AF_src_filtered",        "actionformer_pgo_sample30_source_filtered"),
    ("E03_AF_src_other",           "actionformer_pgo_sample30_source_other"),
    ("E04_AF_src_discarded",       "actionformer_pgo_sample30_source_discarded"),
    ("E05_GDTAD_src_b2",           "gdtad_actionformer_pgo_sample30_source_b2"),
    ("E06_GDTAD_src_filtered",     "gdtad_actionformer_pgo_sample30_source_filtered"),
    ("E07_GDTAD_src_other",        "gdtad_actionformer_pgo_sample30_source_other"),
    ("E08_GDTAD_src_discarded",    "gdtad_actionformer_pgo_sample30_source_discarded"),
    ("E09_CSCAN-T_src_b2",         "cscan_transformer_pgo_sample30_source_b2"),
    ("E10_CSCAN-M_src_b2",         "cscan_mamba2_pgo_sample30_source_b2"),
    ("E11_no_align",               "gdtad_actionformer_no_align_pgo_sample30_source_b2"),
    ("E12_no_aug",                 "gdtad_actionformer_no_aug_pgo_sample30_source_b2"),
    ("E13_no_basis",               "gdtad_actionformer_no_basis_reg_pgo_sample30_source_b2"),
    ("E14_no_dad",                 "gdtad_actionformer_no_dad_pgo_sample30_source_b2"),
    ("E15_bases8",                 "gdtad_actionformer_bases8_pgo_sample30_source_b2"),
    ("E16_AF_diff_hard",           "actionformer_pgo_sample30_difficulty_hard"),
    ("E17_GDTAD_diff_hard",        "gdtad_actionformer_pgo_sample30_difficulty_hard"),
    ("E18_AF_diff_easy",           "actionformer_pgo_sample30_difficulty_easy"),
    ("E19_GDTAD_diff_easy",        "gdtad_actionformer_pgo_sample30_difficulty_easy"),
    ("E20_domw1",                  "gdtad_actionformer_domw1_pgo_sample30_source_b2"),
]


def find_log_file(label: str) -> Path | None:
    """Find the training log file for an experiment.
    Searches all train_* directories under logs/pgo_streamlined/, newest first.
    Returns the first log that contains evaluation metrics (not just an error)."""
    logs_root = ROOT / "logs" / "pgo_streamlined"
    if not logs_root.exists():
        return None

    # Collect all train_* dirs, sorted newest first
    train_dirs = sorted(
        [d for d in logs_root.iterdir() if d.is_dir() and d.name.startswith("train")],
        key=lambda d: d.name, reverse=True
    )

    # Also include the run_* directory if it exists (master pipeline output)
    run_dirs = sorted(
        [d for d in logs_root.iterdir() if d.is_dir() and d.name.startswith("run")],
        key=lambda d: d.name, reverse=True
    )

    # Check each dir for the log file, prefer successful logs (contain "Average-mAP")
    for d in train_dirs + run_dirs:
        log_path = d / f"{label}.log"
        if log_path.exists():
            # Quick check: does it contain evaluation results?
            with open(log_path) as f:
                head = f.read(4096)
            if "Average-mAP" in head:
                return log_path

    # Fallback: return any log file for this experiment
    for d in train_dirs + run_dirs:
        log_path = d / f"{label}.log"
        if log_path.exists():
            return log_path

    return None


def parse_log(log_path: Path) -> dict | None:
    """Parse training log for mAP metrics."""
    with open(log_path) as f:
        content = f.read()

    result = {"mAP": {}}

    # Parse per-tIoU mAP: "mAP at tIoU 0.30 is 1.38%"
    tiou_pattern = re.compile(r"mAP at tIoU (\d+\.\d+) is (\d+\.\d+)%")
    for match in tiou_pattern.finditer(content):
        tiou = match.group(1)
        mAP_pct = float(match.group(2))
        # Normalize key: "0.30" -> "0.3"
        tiou_normalized = str(float(tiou))
        result["mAP"][tiou_normalized] = mAP_pct / 100.0  # Convert percentage to decimal

    # Parse Average-mAP: "Average-mAP:  0.03 (%)"
    avg_pattern = re.compile(r"Average-mAP:\s+([\d.]+)\s+\(%\)")
    avg_match = avg_pattern.search(content)
    if avg_match:
        avg_pct = float(avg_match.group(1))
        result["mAP"]["average"] = avg_pct / 100.0
        result["mAP"]["Avg_mAP"] = avg_pct / 100.0

    # Parse per-class mAP: "Average mAPs of all classes are [...]"
    perclass_pattern = re.compile(r"Average mAPs of all classes are \[([^\]]+)\]")
    pc_match = perclass_pattern.search(content)
    if pc_match:
        values = [float(x.strip()) for x in pc_match.group(1).split()]
        class_names = ["down", "put grounding rod", "take grounding rod", "up", "verification"]
        result["per_class"] = {}
        for i, v in enumerate(values):
            if i < len(class_names):
                cls = class_names[i]
                result["per_class"][cls] = {str(t): v / 100.0 for t in [0.3, 0.4, 0.5, 0.6, 0.7]}

    if not result["mAP"]:
        return None
    return result


def main():
    ok = 0
    for label, work_dir in MANIFEST:
        log_path = find_log_file(label)
        result_path = EXPS_DIR / work_dir / "outputs" / "result_detection.json"

        if not log_path:
            print(f"  ❌ {label}: no log file found")
            continue

        metrics = parse_log(log_path)
        if metrics is None:
            print(f"  ❌ {label}: couldn't parse metrics from log")
            continue

        # Load existing predictions and add metrics
        if result_path.exists():
            with open(result_path) as f:
                predictions = json.load(f)
        else:
            predictions = {}

        predictions.update(metrics)

        with open(result_path, "w") as f:
            json.dump(predictions, f, indent=2, ensure_ascii=False, default=str)

        avg = metrics["mAP"].get("Avg_mAP", 0)
        print(f"  ✅ {label}: Avg_mAP={avg:.6f}")
        ok += 1

    print(f"\nUpdated {ok}/20 result files with metrics")


if __name__ == "__main__":
    main()
