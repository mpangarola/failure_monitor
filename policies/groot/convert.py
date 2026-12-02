"""FR3 LeRobot dataset (policies/pi05/convert.py) -> GR00T-flavored LeRobot v2 (meta/modality.json): state and action as
absolute [xyz, 6D rotation (first two rows), width], videos hard-linked under observation.images.<camera>.

    python -m policies.groot.convert demos/lerobot/fr3/bench7nd_train demos/groot/bench7nd_train
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from policies.cartesian import rotation_6d
from policies.common import CAMERAS

VIDEOS = {"image": "front", "wrist_image": "wrist", "external_image": "external"}  # LeRobot key -> GR00T camera
NAMES = ["x", "y", "z", "r11", "r12", "r13", "r21", "r22", "r23"]


def xyz_rot6d_width(rows):
    """(N, 8) [xyz, xyzw, width] -> (N, 10) [xyz, 6D rotation, width]."""
    rows = np.stack(rows).astype(np.float64)
    return np.concatenate((rows[:, :3], rotation_6d(rows[:, 3:7]), rows[:, 7:8]), axis=1).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="FR3 LeRobot dataset root (with meta/info.json)")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists")
    info = json.loads((args.source / "meta/info.json").read_text())
    cameras = [key for key in CAMERAS if key in info["features"]]
    if cameras != list(CAMERAS):
        parser.error(f"expected the cameras {list(CAMERAS)}, found {cameras}")
    (args.out / "meta").mkdir(parents=True)
    for name in ("tasks.jsonl", "episodes.jsonl"):
        shutil.copy2(args.source / "meta" / name, args.out / "meta" / name)
    for parquet in sorted((args.source / "data").rglob("*.parquet")):
        frame = pd.read_parquet(parquet)
        frame["observation.state"] = list(xyz_rot6d_width(frame.pop("state")))
        frame["action"] = list(xyz_rot6d_width(frame.pop("actions")))
        destination = args.out / parquet.relative_to(args.source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(destination)
    for key, camera in VIDEOS.items():
        for video in sorted((args.source / "videos").glob(f"chunk-*/{key}/*.mp4")):
            destination = args.out / "videos" / video.parent.parent.name / f"observation.images.{camera}" / video.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.link(video, destination)
    features = {name: value for name, value in info["features"].items() if name not in (*CAMERAS, "state", "actions")}
    features.update({f"observation.images.{camera}": info["features"][key] for key, camera in VIDEOS.items()})
    features["observation.state"] = {"dtype": "float32", "shape": [10], "names": NAMES + ["gripper_width_m"]}
    features["action"] = {"dtype": "float32", "shape": [10], "names": NAMES + ["gripper_target_m"]}
    (args.out / "meta/info.json").write_text(json.dumps(dict(info, features=features), indent=4))
    split = {"eef_9d": {"start": 0, "end": 9}, "gripper": {"start": 9, "end": 10}}
    modality = {"state": split, "action": split,
                "video": {camera: {"original_key": f"observation.images.{camera}"} for camera in VIDEOS.values()},
                "annotation": {"human.task_description": {"original_key": "task_index"}}}
    (args.out / "meta/modality.json").write_text(json.dumps(modality, indent=4))
    print(f"wrote {args.out}: {info['total_episodes']} episodes, {info['total_frames']} frames")


if __name__ == "__main__":
    main()
