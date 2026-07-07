#!/usr/bin/env python
import argparse
import json
import os
from collections import Counter

import numpy as np


def read_video_ids(video_list):
    if not video_list:
        return []
    ids = []
    with open(video_list, "r", encoding="utf-8") as f:
        for line in f:
            path = line.strip()
            if not path:
                continue
            ids.append(os.path.splitext(os.path.basename(path))[0])
    return ids


def main():
    parser = argparse.ArgumentParser(description="Validate PGO feature coverage.")
    parser.add_argument("--anno", default="data/pgo_sample30/annotations/pgo_sample30.json")
    parser.add_argument("--feature-dir", default="data/pgo_sample30/mae_features_vit_b_fullid")
    parser.add_argument("--videos", default="data/pgo_sample30/videos.txt")
    parser.add_argument("--expected-dim", type=int, default=1536)
    parser.add_argument("--sample", type=int, default=8)
    parser.add_argument("--write-missing-videos", default=None)
    args = parser.parse_args()

    with open(args.anno, "r", encoding="utf-8") as f:
        anno = json.load(f)
    database = anno["database"]
    anno_ids = list(database.keys())
    video_ids = read_video_ids(args.videos)

    if not os.path.isdir(args.feature_dir):
        print(f"feature_dir_missing: {args.feature_dir}")
        return 2

    feature_ids = sorted(
        os.path.splitext(name)[0]
        for name in os.listdir(args.feature_dir)
        if name.endswith(".npy")
    )
    feature_set = set(feature_ids)
    anno_set = set(anno_ids)
    video_set = set(video_ids)

    missing_from_anno = sorted(anno_set - feature_set)
    extra_vs_anno = sorted(feature_set - anno_set)
    missing_from_videos = sorted(video_set - feature_set) if video_ids else []

    print(f"annotation_videos: {len(anno_ids)}")
    print(f"listed_videos: {len(video_ids)}")
    print(f"feature_files: {len(feature_ids)}")
    print(f"missing_annotation_features: {len(missing_from_anno)}")
    print(f"extra_features_vs_annotation: {len(extra_vs_anno)}")
    print(f"missing_listed_video_features: {len(missing_from_videos)}")

    if missing_from_anno:
        subsets = Counter(database[vid].get("subset", "unknown") for vid in missing_from_anno)
        print(f"missing_annotation_subsets: {dict(sorted(subsets.items()))}")
        print("first_missing_annotation_features:")
        for vid in missing_from_anno[: args.sample]:
            print(f"  {vid}")

    if args.write_missing_videos:
        path_by_id = {}
        if args.videos:
            with open(args.videos, "r", encoding="utf-8") as f:
                for line in f:
                    path = line.strip()
                    if path:
                        path_by_id[os.path.splitext(os.path.basename(path))[0]] = path
        with open(args.write_missing_videos, "w", encoding="utf-8") as f:
            for vid in missing_from_anno:
                if vid in path_by_id:
                    f.write(path_by_id[vid] + "\n")
        print(f"wrote_missing_video_list: {args.write_missing_videos}")

    bad_shapes = []
    for vid in feature_ids[: args.sample]:
        arr = np.load(os.path.join(args.feature_dir, vid + ".npy"), mmap_mode="r")
        if len(arr.shape) != 2 or arr.shape[1] != args.expected_dim:
            bad_shapes.append((vid, tuple(arr.shape)))
        print(f"sample_shape: {vid} {tuple(arr.shape)}")

    if bad_shapes:
        print("bad_feature_shapes:")
        for vid, shape in bad_shapes:
            print(f"  {vid}: {shape}")
        return 3

    return 1 if missing_from_anno else 0


if __name__ == "__main__":
    raise SystemExit(main())
