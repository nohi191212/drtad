#!/usr/bin/env python3
"""Create configs for PGO re-evaluation with fixed annotations.

The generated configs keep the original model definitions and checkpoint
compatibility, but redirect annotations and outputs so the original experiment
directories remain untouched.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]

MANIFEST = [
    ("E01_AF_src_b2", "actionformer_pgo_sample30_source_b2"),
    ("E02_AF_src_filtered", "actionformer_pgo_sample30_source_filtered"),
    ("E03_AF_src_other", "actionformer_pgo_sample30_source_other"),
    ("E04_AF_src_discarded", "actionformer_pgo_sample30_source_discarded"),
    ("E05_GDTAD_src_b2", "gdtad_actionformer_pgo_sample30_source_b2"),
    ("E06_GDTAD_src_filtered", "gdtad_actionformer_pgo_sample30_source_filtered"),
    ("E07_GDTAD_src_other", "gdtad_actionformer_pgo_sample30_source_other"),
    ("E08_GDTAD_src_discarded", "gdtad_actionformer_pgo_sample30_source_discarded"),
    ("E09_CSCAN-T_src_b2", "cscan_transformer_pgo_sample30_source_b2"),
    ("E10_CSCAN-M_src_b2", "cscan_mamba2_pgo_sample30_source_b2"),
    ("E11_no_align", "gdtad_actionformer_no_align_pgo_sample30_source_b2"),
    ("E12_no_aug", "gdtad_actionformer_no_aug_pgo_sample30_source_b2"),
    ("E13_no_basis", "gdtad_actionformer_no_basis_reg_pgo_sample30_source_b2"),
    ("E14_no_dad", "gdtad_actionformer_no_dad_pgo_sample30_source_b2"),
    ("E15_bases8", "gdtad_actionformer_bases8_pgo_sample30_source_b2"),
    ("E16_AF_diff_hard", "actionformer_pgo_sample30_difficulty_hard"),
    ("E17_GDTAD_diff_hard", "gdtad_actionformer_pgo_sample30_difficulty_hard"),
    ("E18_AF_diff_easy", "actionformer_pgo_sample30_difficulty_easy"),
    ("E19_GDTAD_diff_easy", "gdtad_actionformer_pgo_sample30_difficulty_easy"),
    ("E20_domw1", "gdtad_actionformer_domw1_pgo_sample30_source_b2"),
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-config-dir",
        type=Path,
        default=ROOT / "configs" / "temp" / "pgo" / "generated",
    )
    parser.add_argument(
        "--output-config-dir",
        type=Path,
        default=ROOT / "configs" / "temp" / "pgo" / "reeval_norm",
    )
    parser.add_argument(
        "--annotation-root",
        default="data/pgo_sample30_reeval_norm/annotations",
        help="Annotation directory path as it should appear inside configs.",
    )
    parser.add_argument("--work-root", default="exps/pgo_reeval_norm")
    parser.add_argument("--eval-thread", type=int, default=1)
    return parser.parse_args()


def load_yaml(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def dump_yaml(data, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=False)


def main():
    args = parse_args()
    args.output_config_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for label, work_dir in MANIFEST:
        source_path = args.source_config_dir / f"{work_dir}.yaml"
        cfg = load_yaml(source_path)

        old_anno = Path(cfg["dataset"]["common"]["anno_file"])
        new_anno = str(Path(args.annotation_root) / old_anno.name)
        new_work_dir = str(Path(args.work_root) / work_dir)

        cfg["dataset"]["common"]["anno_file"] = new_anno
        cfg.setdefault("dataset", {}).setdefault("evaluation", {})["thread"] = args.eval_thread
        cfg["work_dir"] = new_work_dir

        output_path = args.output_config_dir / source_path.name
        dump_yaml(cfg, output_path)
        rows.append(
            {
                "label": label,
                "work_dir": work_dir,
                "config": str(output_path.relative_to(ROOT)),
                "original_config": str(source_path.relative_to(ROOT)),
                "anno_file": new_anno,
                "reeval_work_dir": new_work_dir,
            }
        )

    manifest_path = args.output_config_dir / "manifest.tsv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "label",
                "work_dir",
                "config",
                "original_config",
                "anno_file",
                "reeval_work_dir",
            ],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Generated {len(rows)} re-evaluation configs under {args.output_config_dir}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
