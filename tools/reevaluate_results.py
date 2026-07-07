#!/usr/bin/env python3
"""
Re-evaluate all 20 experiments from raw predictions in result_detection.json.
Saves metrics back to result_detection.json so aggregate_results.py can read them.

Usage: python tools/reevaluate_results.py
"""
import json
import os
import sys
from pathlib import Path

# Add tadlib to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tadlib.core.config import load_config
from tadlib.evaluations import build_evaluator

EXPS_DIR = ROOT / "exps" / "pgo"
CONFIG_DIR = ROOT / "configs" / "temp" / "pgo" / "generated"

MANIFEST = [
    ("E01_AF_src_b2",              "actionformer_pgo_sample30_source_b2",              "actionformer_pgo_sample30_source_b2.yaml"),
    ("E02_AF_src_filtered",        "actionformer_pgo_sample30_source_filtered",        "actionformer_pgo_sample30_source_filtered.yaml"),
    ("E03_AF_src_other",           "actionformer_pgo_sample30_source_other",           "actionformer_pgo_sample30_source_other.yaml"),
    ("E04_AF_src_discarded",       "actionformer_pgo_sample30_source_discarded",       "actionformer_pgo_sample30_source_discarded.yaml"),
    ("E05_GDTAD_src_b2",           "gdtad_actionformer_pgo_sample30_source_b2",         "gdtad_actionformer_pgo_sample30_source_b2.yaml"),
    ("E06_GDTAD_src_filtered",     "gdtad_actionformer_pgo_sample30_source_filtered",   "gdtad_actionformer_pgo_sample30_source_filtered.yaml"),
    ("E07_GDTAD_src_other",        "gdtad_actionformer_pgo_sample30_source_other",      "gdtad_actionformer_pgo_sample30_source_other.yaml"),
    ("E08_GDTAD_src_discarded",    "gdtad_actionformer_pgo_sample30_source_discarded",  "gdtad_actionformer_pgo_sample30_source_discarded.yaml"),
    ("E09_CSCAN-T_src_b2",         "cscan_transformer_pgo_sample30_source_b2",          "cscan_transformer_pgo_sample30_source_b2.yaml"),
    ("E10_CSCAN-M_src_b2",         "cscan_mamba2_pgo_sample30_source_b2",               "cscan_mamba2_pgo_sample30_source_b2.yaml"),
    ("E11_no_align",               "gdtad_actionformer_no_align_pgo_sample30_source_b2",  "gdtad_actionformer_no_align_pgo_sample30_source_b2.yaml"),
    ("E12_no_aug",                 "gdtad_actionformer_no_aug_pgo_sample30_source_b2",    "gdtad_actionformer_no_aug_pgo_sample30_source_b2.yaml"),
    ("E13_no_basis",               "gdtad_actionformer_no_basis_reg_pgo_sample30_source_b2","gdtad_actionformer_no_basis_reg_pgo_sample30_source_b2.yaml"),
    ("E14_no_dad",                 "gdtad_actionformer_no_dad_pgo_sample30_source_b2",    "gdtad_actionformer_no_dad_pgo_sample30_source_b2.yaml"),
    ("E15_bases8",                 "gdtad_actionformer_bases8_pgo_sample30_source_b2",    "gdtad_actionformer_bases8_pgo_sample30_source_b2.yaml"),
    ("E16_AF_diff_hard",           "actionformer_pgo_sample30_difficulty_hard",          "actionformer_pgo_sample30_difficulty_hard.yaml"),
    ("E17_GDTAD_diff_hard",        "gdtad_actionformer_pgo_sample30_difficulty_hard",    "gdtad_actionformer_pgo_sample30_difficulty_hard.yaml"),
    ("E18_AF_diff_easy",           "actionformer_pgo_sample30_difficulty_easy",          "actionformer_pgo_sample30_difficulty_easy.yaml"),
    ("E19_GDTAD_diff_easy",        "gdtad_actionformer_pgo_sample30_difficulty_easy",    "gdtad_actionformer_pgo_sample30_difficulty_easy.yaml"),
    ("E20_domw1",                  "gdtad_actionformer_domw1_pgo_sample30_source_b2",    "gdtad_actionformer_domw1_pgo_sample30_source_b2.yaml"),
]


def main():
    for label, work_dir, config_file in MANIFEST:
        result_path = EXPS_DIR / work_dir / "outputs" / "result_detection.json"
        config_path = CONFIG_DIR / config_file

        if not result_path.exists():
            print(f"  ❌ {label}: no result_detection.json")
            continue
        if not config_path.exists():
            print(f"  ❌ {label}: no config file {config_file}")
            continue

        # Load raw predictions
        with open(result_path) as f:
            predictions = json.load(f)

        # Load config to get evaluation settings
        cfg = load_config(str(config_path))
        eval_cfg = dict(cfg["dataset"]["evaluation"])
        eval_cfg["prediction_filename"] = predictions

        try:
            evaluator = build_evaluator(eval_cfg)
            metrics = evaluator.evaluate()

            # Build mAP data from evaluator attributes
            mAP_data = {}
            mAP_data["mAP"] = {}
            for tiou, mAP_val in zip(evaluator.tiou_thresholds, evaluator.mAPs):
                mAP_data["mAP"][str(tiou)] = float(mAP_val)
            mAP_data["mAP"]["average"] = float(evaluator.average_mAP)
            mAP_data["mAP"]["Avg_mAP"] = float(evaluator.average_mAP)

            # Per-class AP
            mAP_data["per_class"] = {}
            for cls_name, cidx in evaluator.activity_index.items():
                mAP_data["per_class"][cls_name] = {
                    str(t): float(evaluator.ap[i, cidx])
                    for i, t in enumerate(evaluator.tiou_thresholds)
                }

            # Save updated result file
            predictions.update(mAP_data)
            with open(result_path, "w") as f:
                json.dump(predictions, f, indent=2, ensure_ascii=False, default=str)

            avg_mAP = float(evaluator.average_mAP)
            print(f"  ✅ {label}: Avg_mAP={avg_mAP:.6f}  mAPs={[f'{v:.4f}' for v in evaluator.mAPs]}")
            print(f"     activity_index: {evaluator.activity_index}")

        except Exception as e:
            import traceback
            print(f"  ❌ {label}: evaluation error: {e}")
            traceback.print_exc()


if __name__ == "__main__":
    main()
