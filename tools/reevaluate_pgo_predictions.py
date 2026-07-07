#!/usr/bin/env python3
"""Recompute PGO mAP from existing predictions on fixed annotations.

This does not run model inference. Existing prediction segments were converted
to seconds with the old annotation FPS, so this script maps them back onto the
fixed processed-clip time axis before evaluating.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tadlib.evaluations.mAP import mAP

MANIFEST = [
    ("E01_AF_src_b2", "actionformer_pgo_sample30_source_b2", "ActionFormer", "source", "source_b2"),
    ("E02_AF_src_filtered", "actionformer_pgo_sample30_source_filtered", "ActionFormer", "source", "source_filtered"),
    ("E03_AF_src_other", "actionformer_pgo_sample30_source_other", "ActionFormer", "source", "source_other"),
    ("E04_AF_src_discarded", "actionformer_pgo_sample30_source_discarded", "ActionFormer", "source", "source_discarded"),
    ("E05_GDTAD_src_b2", "gdtad_actionformer_pgo_sample30_source_b2", "GDTADActionFormer", "source", "source_b2"),
    ("E06_GDTAD_src_filtered", "gdtad_actionformer_pgo_sample30_source_filtered", "GDTADActionFormer", "source", "source_filtered"),
    ("E07_GDTAD_src_other", "gdtad_actionformer_pgo_sample30_source_other", "GDTADActionFormer", "source", "source_other"),
    ("E08_GDTAD_src_discarded", "gdtad_actionformer_pgo_sample30_source_discarded", "GDTADActionFormer", "source", "source_discarded"),
    ("E09_CSCAN-T_src_b2", "cscan_transformer_pgo_sample30_source_b2", "CSCANTransformer", "source", "source_b2"),
    ("E10_CSCAN-M_src_b2", "cscan_mamba2_pgo_sample30_source_b2", "CSCANMamba2", "source", "source_b2"),
    ("E11_no_align", "gdtad_actionformer_no_align_pgo_sample30_source_b2", "GDTAD_no_align", "source", "source_b2"),
    ("E12_no_aug", "gdtad_actionformer_no_aug_pgo_sample30_source_b2", "GDTAD_no_aug", "source", "source_b2"),
    ("E13_no_basis", "gdtad_actionformer_no_basis_reg_pgo_sample30_source_b2", "GDTAD_no_basis", "source", "source_b2"),
    ("E14_no_dad", "gdtad_actionformer_no_dad_pgo_sample30_source_b2", "GDTAD_no_dad", "source", "source_b2"),
    ("E15_bases8", "gdtad_actionformer_bases8_pgo_sample30_source_b2", "GDTAD_K8", "source", "source_b2"),
    ("E16_AF_diff_hard", "actionformer_pgo_sample30_difficulty_hard", "ActionFormer", "difficulty", "difficulty_hard"),
    ("E17_GDTAD_diff_hard", "gdtad_actionformer_pgo_sample30_difficulty_hard", "GDTADActionFormer", "difficulty", "difficulty_hard"),
    ("E18_AF_diff_easy", "actionformer_pgo_sample30_difficulty_easy", "ActionFormer", "difficulty", "difficulty_easy"),
    ("E19_GDTAD_diff_easy", "gdtad_actionformer_pgo_sample30_difficulty_easy", "GDTADActionFormer", "difficulty", "difficulty_easy"),
    ("E20_domw1", "gdtad_actionformer_domw1_pgo_sample30_source_b2", "GDTAD_domw1", "source", "source_b2"),
]

TIOU_THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-exps-root", type=Path, default=ROOT / "exps" / "pgo")
    parser.add_argument("--new-exps-root", type=Path, default=ROOT / "exps" / "pgo_reeval_norm")
    parser.add_argument(
        "--old-config-dir",
        type=Path,
        default=ROOT / "configs" / "temp" / "pgo" / "generated",
    )
    parser.add_argument(
        "--new-annotation-root",
        default="data/pgo_sample30_reeval_norm/annotations",
        help="Fixed annotation directory path relative to the TADLib root.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "logs" / "pgo_reeval_norm" / "recomputed_metrics",
    )
    parser.add_argument("--exps", default="", help="Comma-separated experiment numbers, e.g. 1,5,11")
    parser.add_argument("--save-transformed-predictions", action="store_true", default=True)
    return parser.parse_args()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


def load_yaml(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def transform_predictions(predictions: dict[str, Any], old_anno: dict[str, Any], new_anno: dict[str, Any]):
    old_db = old_anno["database"]
    new_db = new_anno["database"]
    transformed = {"results": {}}
    stats = {
        "input_predictions": 0,
        "output_predictions": 0,
        "missing_video": 0,
        "invalid_after_transform": 0,
    }

    for video_id, items in predictions.get("results", {}).items():
        if video_id not in old_db or video_id not in new_db:
            stats["missing_video"] += len(items)
            continue

        old_fps = float(old_db[video_id].get("fps") or 0.0)
        new_fps = float(new_db[video_id].get("fps") or 0.0)
        if old_fps <= 0.0 or new_fps <= 0.0:
            scale = 1.0
        else:
            scale = old_fps / new_fps
        duration = float(new_db[video_id]["duration"])

        new_items = []
        for item in items:
            stats["input_predictions"] += 1
            start, end = item["segment"]
            start = clamp(float(start) * scale, 0.0, duration)
            end = clamp(float(end) * scale, 0.0, duration)
            if end <= start:
                stats["invalid_after_transform"] += 1
                continue
            new_item = dict(item)
            new_item["segment"] = [round(start, 4), round(end, 4)]
            new_items.append(new_item)
            stats["output_predictions"] += 1

        transformed["results"][video_id] = new_items

    return transformed, stats


def evaluate_prediction(prediction: dict[str, Any], anno_path: Path):
    evaluator = mAP(
        ground_truth_filename=str(anno_path),
        prediction_filename=prediction,
        subset="testing",
        tiou_thresholds=TIOU_THRESHOLDS,
        thread=1,
    )
    metrics = evaluator.evaluate()
    maps = {str(t): float(metrics[f"mAP@{t}"]) for t in TIOU_THRESHOLDS}
    maps["average"] = float(metrics["average_mAP"])
    maps["Avg_mAP"] = float(metrics["average_mAP"])
    return maps, int(len(evaluator.ground_truth)), int(len(evaluator.prediction))


def write_summary(rows: list[dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "results_summary.json", rows)

    fieldnames = [
        "exp_num",
        "label",
        "work_dir",
        "model",
        "group",
        "domain",
        "status",
        "Avg_mAP",
        "mAP@0.3",
        "mAP@0.4",
        "mAP@0.5",
        "mAP@0.6",
        "mAP@0.7",
        "gt_instances",
        "predictions",
        "note",
    ]
    with (output_dir / "results_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})

    lines = [
        "# PGO Re-evaluation Results",
        "",
        "| Exp | Label | Model | Domain | Status | Avg mAP | mAP@0.3 | mAP@0.5 | mAP@0.7 | Note |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        avg = f"{row['Avg_mAP']:.4f}" if row.get("Avg_mAP") is not None else "-"
        m03 = f"{row['mAP@0.3']:.4f}" if row.get("mAP@0.3") is not None else "-"
        m05 = f"{row['mAP@0.5']:.4f}" if row.get("mAP@0.5") is not None else "-"
        m07 = f"{row['mAP@0.7']:.4f}" if row.get("mAP@0.7") is not None else "-"
        lines.append(
            f"| {row['exp_num']} | {row['label']} | {row['model']} | {row['domain']} | "
            f"{row['status']} | {avg} | {m03} | {m05} | {m07} | {row.get('note', '')} |"
        )
    (output_dir / "results_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    exps_filter = None
    if args.exps:
        exps_filter = {int(x.strip()) for x in args.exps.split(",") if x.strip()}

    rows = []
    for idx, (label, work_dir, model, group, domain) in enumerate(MANIFEST, start=1):
        if exps_filter and idx not in exps_filter:
            continue

        row: dict[str, Any] = {
            "exp_num": idx,
            "label": label,
            "work_dir": work_dir,
            "model": model,
            "group": group,
            "domain": domain,
            "status": "missing",
            "note": "",
        }

        pred_path = args.old_exps_root / work_dir / "outputs" / "result_detection.json"
        old_config_path = args.old_config_dir / f"{work_dir}.yaml"
        try:
            cfg = load_yaml(old_config_path)
            old_anno_path = ROOT / cfg["dataset"]["common"]["anno_file"]
            new_anno_path = ROOT / args.new_annotation_root / Path(cfg["dataset"]["common"]["anno_file"]).name
            old_anno = load_json(old_anno_path)
            new_anno = load_json(new_anno_path)
            predictions = load_json(pred_path)
            transformed, transform_stats = transform_predictions(predictions, old_anno, new_anno)
            maps, gt_count, pred_count = evaluate_prediction(transformed, new_anno_path)

            result = {
                **transformed,
                "mAP": maps,
                "reeval": {
                    "old_annotation": str(old_anno_path.relative_to(ROOT)),
                    "new_annotation": str(new_anno_path.relative_to(ROOT)),
                    "transform": "segment_seconds * old_fps / new_fps, clipped to fixed duration",
                    "stats": transform_stats,
                },
            }
            if args.save_transformed_predictions:
                out_path = args.new_exps_root / work_dir / "outputs" / "result_detection.json"
                write_json(out_path, result)

            for t in TIOU_THRESHOLDS:
                row[f"mAP@{t}"] = maps[str(t)]
            row["Avg_mAP"] = maps["Avg_mAP"]
            row["gt_instances"] = gt_count
            row["predictions"] = pred_count
            row["status"] = "ok"
            row["note"] = f"transformed {transform_stats['output_predictions']}/{transform_stats['input_predictions']} predictions"
            print(f"{idx:02d} {label}: Avg_mAP={maps['Avg_mAP']:.6f}")
        except Exception as exc:
            row["status"] = "error"
            row["note"] = f"{type(exc).__name__}: {exc}"
            print(f"{idx:02d} {label}: ERROR {row['note']}")

        rows.append(row)

    write_summary(rows, args.output_dir)
    print(f"Summary written to {args.output_dir}")


if __name__ == "__main__":
    main()
