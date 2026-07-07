#!/usr/bin/env python
import argparse
import json
import os
import shutil
from collections import defaultdict


def old_extractor_id(video_id):
    return (video_id + ".mp4").split(".")[0]


def link_or_copy(src, dst, mode):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        return "exists"
    if mode == "symlink":
        os.symlink(os.path.relpath(src, os.path.dirname(dst)), dst)
    elif mode == "hardlink":
        os.link(src, dst)
    else:
        shutil.copy2(src, dst)
    return "created"


def main():
    parser = argparse.ArgumentParser(
        description="Recover full-id PGO feature names from the old decimal-truncated feature directory."
    )
    parser.add_argument("--anno", default="data/pgo_sample30/annotations/pgo_sample30.json")
    parser.add_argument("--old-dir", default="data/pgo_sample30/mae_features_vit_b")
    parser.add_argument("--new-dir", default="data/pgo_sample30/mae_features_vit_b_fullid")
    parser.add_argument("--mode", choices=["symlink", "hardlink", "copy"], default="symlink")
    args = parser.parse_args()

    with open(args.anno, "r", encoding="utf-8") as f:
        database = json.load(f)["database"]

    old_features = {
        os.path.splitext(name)[0]: os.path.join(args.old_dir, name)
        for name in os.listdir(args.old_dir)
        if name.endswith(".npy")
    }

    trunc_to_ids = defaultdict(list)
    for video_id in database:
        trunc_to_ids[old_extractor_id(video_id)].append(video_id)

    created = 0
    existed = 0
    missing = []
    ambiguous = []

    for trunc_id, video_ids in trunc_to_ids.items():
        if len(video_ids) != 1:
            ambiguous.extend(video_ids)
            continue
        if trunc_id not in old_features:
            missing.extend(video_ids)
            continue
        dst = os.path.join(args.new_dir, video_ids[0] + ".npy")
        status = link_or_copy(old_features[trunc_id], dst, args.mode)
        created += int(status == "created")
        existed += int(status == "exists")

    print(f"created: {created}")
    print(f"already_existed: {existed}")
    print(f"missing_after_recovery: {len(missing)}")
    print(f"ambiguous_skipped: {len(ambiguous)}")
    if missing:
        print("first_missing:")
        for video_id in missing[:12]:
            print(f"  {video_id}")
    if ambiguous:
        print("first_ambiguous:")
        for video_id in ambiguous[:12]:
            print(f"  {video_id}")

    return 0 if not ambiguous else 1


if __name__ == "__main__":
    raise SystemExit(main())
