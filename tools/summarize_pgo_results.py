#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import csv
import json
import re
import yaml


ROOT = Path(__file__).resolve().parents[1]
EXPS_DIR = ROOT / "exps" / "pgo"
OUTPUT_DIR = ROOT / "logs" / "pgo_matrix"

BEST_CKPT_RE = re.compile(r"epoch_(?P<epoch>\d+)_(?P<map>\d+\.\d+)\.pth$")
TRAIN_FINISH_RE = re.compile(r"best epoch (?P<epoch>\d+) with (?P<map>\d+(?:\.\d+)?) mAP")
TRAIN_ITER_RE = re.compile(
    r"\[Train\]: \[(?P<epoch>\d+)\]\[(?P<iter>\d+)/(?P<total>\d+)\]\s+Loss=(?P<loss>\d+\.\d+)"
)


def read_yaml(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_best_checkpoint(ckpt_dir: Path):
    best_map = None
    best_epoch = None
    best_path = None
    if not ckpt_dir.exists():
        return best_epoch, best_map, best_path

    for path in ckpt_dir.glob("epoch_*.pth"):
        match = BEST_CKPT_RE.match(path.name)
        if not match:
            continue
        epoch = int(match.group("epoch"))
        score = float(match.group("map"))
        if best_map is None or score > best_map:
            best_map = score
            best_epoch = epoch
            best_path = path
    return best_epoch, best_map, best_path


def parse_training_log(log_path: Path):
    if not log_path.exists():
        return None, None, None, None

    best_epoch = None
    best_map = None
    last_line = None
    latest_iter = None
    with log_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            last_line = line.strip()
            match = TRAIN_FINISH_RE.search(line)
            if match:
                best_epoch = int(match.group("epoch"))
                best_map = float(match.group("map"))
            iter_match = TRAIN_ITER_RE.search(line)
            if iter_match:
                latest_iter = {
                    "epoch": int(iter_match.group("epoch")),
                    "iter": int(iter_match.group("iter")),
                    "total": int(iter_match.group("total")),
                    "loss": float(iter_match.group("loss")),
                }
    return best_epoch, best_map, last_line, latest_iter


def summarize_experiment(exp_dir: Path):
    config_path = exp_dir / "config.yaml"
    if not config_path.exists():
        return None

    cfg = read_yaml(config_path)
    log_path = exp_dir / "outputs" / "log.json"
    ckpt_dir = exp_dir / "checkpoint"

    ckpt_epoch, ckpt_map, ckpt_path = parse_best_checkpoint(ckpt_dir)
    log_epoch, log_map, last_line, latest_iter = parse_training_log(log_path)

    model_type = cfg.get("model", {}).get("type", "unknown")
    anno_file = cfg.get("dataset", {}).get("common", {}).get("anno_file", "")
    batch_size = cfg.get("loader", {}).get("train", {}).get("batch_size")
    max_epoch = cfg.get("train", {}).get("scheduler", {}).get("max_epoch")
    status = "not_started"
    if latest_iter is not None:
        status = "running"
    if ckpt_path is not None or log_map is not None:
        status = "finished_or_evaled"

    return {
        "experiment": exp_dir.name,
        "model_type": model_type,
        "anno_file": anno_file,
        "batch_size": batch_size,
        "max_epoch": max_epoch,
        "status": status,
        "latest_train_epoch": latest_iter["epoch"] if latest_iter else None,
        "latest_train_iter": latest_iter["iter"] if latest_iter else None,
        "latest_train_total_iter": latest_iter["total"] if latest_iter else None,
        "latest_train_loss": latest_iter["loss"] if latest_iter else None,
        "best_epoch_from_ckpt": ckpt_epoch,
        "best_map_from_ckpt": ckpt_map,
        "best_epoch_from_log": log_epoch,
        "best_map_from_log": log_map,
        "best_ckpt": str(ckpt_path.relative_to(ROOT)) if ckpt_path else "",
        "log_file": str(log_path.relative_to(ROOT)) if log_path.exists() else "",
        "last_log_line": last_line or "",
    }


def build_markdown(rows):
    headers = [
        "experiment",
        "model_type",
        "status",
        "batch_size",
        "max_epoch",
        "latest_train_epoch",
        "latest_train_iter",
        "latest_train_total_iter",
        "latest_train_loss",
        "best_epoch_from_ckpt",
        "best_map_from_ckpt",
        "anno_file",
    ]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        values = [str(row.get(h, "")) for h in headers]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def main():
    rows = []
    for exp_dir in sorted(EXPS_DIR.iterdir()) if EXPS_DIR.exists() else []:
        if not exp_dir.is_dir():
            continue
        row = summarize_experiment(exp_dir)
        if row is not None:
            rows.append(row)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "pgo_results_summary.csv"
    md_path = OUTPUT_DIR / "pgo_results_summary.md"
    json_path = OUTPUT_DIR / "pgo_results_summary.json"

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)

    with md_path.open("w", encoding="utf-8") as f:
        f.write(build_markdown(rows))

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print(f"Summarized {len(rows)} experiments.")
    print(csv_path)
    print(md_path)
    print(json_path)


if __name__ == "__main__":
    main()
