#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import argparse
import collections
import copy
import csv
import json
import hashlib


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SAMPLES = ("10", "30")
SPLIT_KEYS = ("domain", "difficulty_domain", "duration_domain")
VAL_RATIO = 0.15


def parse_args():
    parser = argparse.ArgumentParser(description="Generate PGO domain split annotations.")
    parser.add_argument(
        "--dataset",
        action="append",
        default=None,
        help=(
            "Dataset spec '<dataset_dir>:<annotation_stem>', e.g. "
            "'pgo_sample30_reeval_norm:pgo_sample30'. Can be repeated. "
            "Defaults to pgo_sample10:pgo_sample10 and pgo_sample30:pgo_sample30."
        ),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Manifest output path. Defaults to data/pgo_split_manifest.tsv.",
    )
    return parser.parse_args()


def dataset_specs(specs: list[str] | None):
    if not specs:
        return [(f"pgo_sample{sample}", f"pgo_sample{sample}") for sample in SAMPLES]

    parsed = []
    for spec in specs:
        if ":" in spec:
            dataset_dir, stem = spec.split(":", 1)
        else:
            dataset_dir = spec
            stem = spec
        if not dataset_dir or not stem:
            raise ValueError(f"invalid dataset spec: {spec!r}")
        parsed.append((dataset_dir, stem))
    return parsed


def load_annotation(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_annotation(data, path: Path):
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def assign_train_or_val(group_id: str, val_ratio: float = VAL_RATIO):
    digest = hashlib.md5(group_id.encode("utf-8")).hexdigest()
    score = int(digest[:8], 16) / 0xFFFFFFFF
    return "validation" if score < val_ratio else "training"


def build_domain_split(full_data: dict, split_key: str, split_value: str):
    split_data = copy.deepcopy(full_data)
    database = {}
    for video_id, video_info in full_data["database"].items():
        if split_key not in video_info:
            continue

        item = copy.deepcopy(video_info)
        if item.get(split_key) == split_value:
            item["subset"] = "testing"
        else:
            stable_group_id = item.get("source_video_id", video_id)
            item["subset"] = assign_train_or_val(stable_group_id)
        database[video_id] = item

    split_data["database"] = database
    return split_data


def main():
    args = parse_args()
    manifest_rows = []
    for dataset_dir_name, stem in dataset_specs(args.dataset):
        anno_dir = DATA_DIR / dataset_dir_name / "annotations"
        full_path = anno_dir / f"{stem}.json"
        full_data = load_annotation(full_path)
        database = full_data["database"]

        for split_key in SPLIT_KEYS:
            counter = collections.Counter(video_info.get(split_key, "missing") for video_info in database.values())
            for split_value, count in sorted(counter.items()):
                if split_value == "missing":
                    continue
                split_data = build_domain_split(full_data, split_key, split_value)
                subset_counter = collections.Counter(item["subset"] for item in split_data["database"].values())
                output_path = anno_dir / f"{stem}_{split_value}.json"
                dump_annotation(split_data, output_path)
                manifest_rows.append(
                    {
                        "dataset": dataset_dir_name,
                        "stem": stem,
                        "split_key": split_key,
                        "split_value": split_value,
                        "num_videos": count,
                        "train_videos": subset_counter.get("training", 0),
                        "val_videos": subset_counter.get("validation", 0),
                        "test_videos": subset_counter.get("testing", 0),
                        "output_file": str(output_path.relative_to(ROOT)),
                    }
                )

    manifest_path = args.manifest or DATA_DIR / "pgo_split_manifest.tsv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "stem",
                "split_key",
                "split_value",
                "num_videos",
                "train_videos",
                "val_videos",
                "test_videos",
                "output_file",
            ],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Generated {len(manifest_rows)} split files. Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
