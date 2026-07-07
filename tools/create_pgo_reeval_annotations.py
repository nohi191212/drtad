#!/usr/bin/env python3
"""Create fixed PGO annotations for checkpoint-only re-evaluation.

This preserves the original sample30 video set and split assignments, then
fixes the temporal metadata and action segments to the processed clip time
axis. It is intended for re-evaluating existing checkpoints without retraining.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2


ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-json",
        type=Path,
        default=PROJECT_ROOT / "data" / "PGO-segment-24k-processed.json",
    )
    parser.add_argument(
        "--source-annotation-dir",
        type=Path,
        default=ROOT / "data" / "pgo_sample30" / "annotations",
    )
    parser.add_argument(
        "--output-annotation-dir",
        type=Path,
        default=ROOT / "data" / "pgo_sample30_reeval_norm" / "annotations",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=ROOT / "data" / "pgo_sample30_reeval_norm" / "metadata" / "reeval_norm_summary.json",
    )
    return parser.parse_args()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def duration_domain(duration: float) -> str:
    if duration < 30:
        return "duration_short"
    if duration < 90:
        return "duration_medium"
    return "duration_long"


def fallback_duration(inst: dict[str, Any], video_info: dict[str, Any]) -> float:
    if video_info.get("duration") is not None:
        return float(video_info["duration"])
    if inst.get("total_duration") is not None:
        return float(inst["total_duration"])
    extract = inst.get("extract_segment") or [0.0, 0.0]
    return max(0.0, float(extract[1]) - float(extract[0]))


def probe_video(path: Path, fallback: float, fallback_fps: float = 25.0) -> tuple[float, int, float]:
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    if fps <= 1e-6:
        fps = fallback_fps
    duration = frames / fps if frames > 0 else fallback
    if duration <= 1e-6:
        duration = fallback
    if frames <= 0:
        frames = int(round(duration * fps))
    return float(duration), int(frames), float(fps)


def clip_local_segment(inst: dict[str, Any], duration: float) -> list[float]:
    norm = inst.get("gt_segment_normalized") or []
    if len(norm) == 2:
        start = max(0.0, min(duration, float(norm[0]) * duration))
        end = max(0.0, min(duration, float(norm[1]) * duration))
        if end > start:
            return [round(start, 4), round(end, 4)]

    gt = inst.get("gt_segment") or []
    extract = inst.get("extract_segment") or [0.0, duration]
    if len(gt) != 2:
        return []
    start = max(0.0, min(duration, float(gt[0]) - float(extract[0])))
    end = max(0.0, min(duration, float(gt[1]) - float(extract[0])))
    if end <= start:
        return []
    return [round(start, 4), round(end, 4)]


def raw_index(raw_json: Path) -> dict[str, dict[str, Any]]:
    data = load_json(raw_json)
    rows = data.get("instances", data if isinstance(data, list) else [])
    return {row["clip_name"]: row for row in rows if row.get("clip_name")}


def fix_database(data: dict[str, Any], raw_by_clip: dict[str, dict[str, Any]], video_cache: dict[str, tuple[float, int, float]]):
    stats = {
        "videos": 0,
        "action_annotations": 0,
        "missing_raw": 0,
        "missing_path": 0,
        "invalid_segments": 0,
    }

    for video_id, video_info in data["database"].items():
        stats["videos"] += 1
        inst = raw_by_clip.get(video_id)
        if inst is None:
            stats["missing_raw"] += 1
            continue

        fallback = fallback_duration(inst, video_info)
        fallback_fps = float(video_info.get("fps") or 25.0)
        path = Path(video_info.get("path") or "")
        if path.exists():
            cache_key = str(path)
            if cache_key not in video_cache:
                video_cache[cache_key] = probe_video(path, fallback, fallback_fps)
            duration, frame, fps = video_cache[cache_key]
        else:
            stats["missing_path"] += 1
            duration = fallback
            fps = fallback_fps
            frame = int(round(duration * fps))

        video_info["duration"] = round(duration, 4)
        video_info["frame"] = int(frame)
        video_info["fps"] = round(fps, 4)
        video_info["duration_domain"] = duration_domain(duration)

        annotations = video_info.get("annotations") or []
        if not annotations:
            continue

        fixed_segment = clip_local_segment(inst, duration)
        if not fixed_segment:
            stats["invalid_segments"] += len(annotations)
            video_info["annotations"] = []
            continue

        for anno in annotations:
            anno["segment"] = fixed_segment
            stats["action_annotations"] += 1

    return stats


def main():
    args = parse_args()
    raw_by_clip = raw_index(args.raw_json)
    args.output_annotation_dir.mkdir(parents=True, exist_ok=True)

    category_path = args.source_annotation_dir / "category_idx.txt"
    if category_path.exists():
        (args.output_annotation_dir / "category_idx.txt").write_text(
            category_path.read_text(encoding="utf-8"),
            encoding="utf-8",
        )

    video_cache: dict[str, tuple[float, int, float]] = {}
    summary = {"files": {}, "video_probe_cache_size": 0}
    for source_path in sorted(args.source_annotation_dir.glob("pgo_sample30*.json")):
        data = load_json(source_path)
        stats = fix_database(data, raw_by_clip, video_cache)
        output_path = args.output_annotation_dir / source_path.name
        write_json(output_path, data)
        summary["files"][source_path.name] = stats

    summary["video_probe_cache_size"] = len(video_cache)
    write_json(args.summary, summary)
    print(f"Wrote fixed annotations to {args.output_annotation_dir}")
    print(f"Summary: {args.summary}")


if __name__ == "__main__":
    main()
