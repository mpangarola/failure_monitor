"""Convert the 10 Hz Oopsie export of FR3 demos to Cartesian LeRobot splits."""

import argparse
import functools
import hashlib
import json
import shutil
from pathlib import Path

import h5py
import imageio.v3 as iio
import numpy as np
import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset
from lerobot.common.datasets.video_utils import encode_video_frames

from policies.cartesian import canonical_quaternion

lerobot_dataset.encode_video_frames = functools.partial(encode_video_frames, vcodec="h264", crf=10)
# LeRobot key -> export video; external_image (the opposite camera, export name external_left) only when recorded.
CAMERAS = {"image": "front", "wrist_image": "wrist", "external_image": "external_left"}


def motion_start(targets, gripper, min_idle=7, tolerance=1e-4):
    command = np.concatenate((targets, gripper), axis=-1)
    changed = np.flatnonzero(np.max(np.abs(np.diff(command, axis=0)), axis=-1) >= tolerance)
    if not len(changed):
        return 0
    first_change = int(changed[0]) + 1
    return first_change - 1 if first_change >= min_idle else 0


def read_episode(path):
    with h5py.File(path) as episode:
        if episode.attrs.get("schema") != "oopsiedata_format_v1":
            raise ValueError(f"{path}: expected an Oopsie export")
        profile = json.loads(episode.attrs["robot_profile"])
        if profile["controller"] != "pd_ee_target_pose":
            raise ValueError(f"{path}: expected pd_ee_target_pose demos")
        state_pose = np.asarray(episode["observations/robot_states/cartesian_position"], dtype=np.float32)
        measured_width = np.asarray(episode["observations/robot_states/gripper_position"], dtype=np.float32)
        target_pose = np.asarray(episode["actions/cartesian_position"], dtype=np.float32)
        target_width = np.asarray(episode["actions/gripper_position"], dtype=np.float32)
        if not (len(state_pose) == len(measured_width) == len(target_pose) == len(target_width)):
            raise ValueError(f"{path}: state/action lengths differ")
        if len(state_pose) < 2 or not all(np.isfinite(x).all() for x in (state_pose, measured_width, target_pose, target_width)):
            raise ValueError(f"{path}: empty or nonfinite states/actions")
        for quaternions in (state_pose[:, 3:7], target_pose[:, 3:7]):
            if not np.allclose(np.linalg.norm(quaternions, axis=1), 1.0, atol=1e-3):
                raise ValueError(f"{path}: invalid quaternion")
        state_pose[:, 3:7] = canonical_quaternion(state_pose[:, 3:7])
        state = np.concatenate((state_pose, measured_width), axis=1)
        actions = np.concatenate((target_pose, target_width), axis=1)
        start = motion_start(target_pose, target_width)
        if start and (np.any(np.abs(measured_width[:start+1] - target_width[:start+1]) > 1e-4)
                      or np.ptp(measured_width[:start+1]) > 1e-4):
            start = 0
        videos = {}
        for camera in ("front", "wrist", "external_left"):
            if camera == "external_left" and camera not in episode["observations/video_paths"]:
                continue
            raw = episode[f"observations/video_paths/{camera}"][()]
            videos[camera] = path.parent / Path(raw.decode() if isinstance(raw, bytes) else str(raw)).name
        prompt = str(episode.attrs["language_instruction"])
        annotation = episode["episode_annotations/scripted"].attrs
        if float(annotation["success"]) < 0.5:
            raise ValueError(f"{path}: episode is not successful")
        return {
            "path": path,
            "seed": int(path.stem.split("_")[-1]),
            "fps": int(profile["control_freq"]),
            "prompt": prompt,
            "state": state[start:],
            "actions": actions[start:],
            "videos": videos,
            "start": start,
            "frames": len(state) - start,
        }


def assign_splits(rows, seed):
    rows.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['seed']}".encode()).digest())
    held = max(1, round(0.1 * len(rows))) if len(rows) >= 5 else 0
    for index, row in enumerate(rows):
        row["split"] = "test" if index < held else "validation" if index < 2 * held else "train"
    return rows


def convert_split(rows, repo_id, *, push_to_hub=False, overwrite=False):
    output_path = HF_LEROBOT_HOME / repo_id
    if output_path.exists():
        if not overwrite:
            raise FileExistsError(f"{output_path} exists; use --overwrite to replace this split")
        shutil.rmtree(output_path)
    first = rows[0]
    external = {"external_left" in row["videos"] for row in rows}
    if len(external) > 1:
        raise ValueError(f"{repo_id}: some episodes have the external_left camera and some do not")
    cameras = {key: camera for key, camera in CAMERAS.items() if camera != "external_left" or external == {True}}
    height, width = iio.imread(first["videos"]["front"], index=0).shape[:2]
    image = {"dtype": "video", "shape": (height, width, 3), "names": ["height", "width", "channel"]}
    dataset = LeRobotDataset.create(
        repo_id=repo_id, robot_type="franka_research_3", fps=first["fps"],
        features={
            **{key: image for key in cameras},
            "state": {"dtype": "float32", "shape": (8,), "names": ["x", "y", "z", "qx", "qy", "qz", "qw", "gripper_width_m"]},
            "actions": {"dtype": "float32", "shape": (8,), "names": ["x", "y", "z", "qx", "qy", "qz", "qw", "gripper_target_m"]},
        },
        image_writer_threads=8, image_writer_processes=0,
    )
    for row in rows:
        frames = {key: iio.imread(row["videos"][camera]) for key, camera in cameras.items()}
        if {len(v) for v in frames.values()} != {len(row["state"]) + row["start"]}:
            raise ValueError(f"{row['path']}: video and state lengths differ")
        for index in range(len(row["state"])):
            dataset.add_frame({
                **{key: video[index + row["start"]] for key, video in frames.items()},
                "state": row["state"][index],
                "actions": row["actions"][index],
                "task": row["prompt"],
            })
        if row["start"] == 0:
            episode_index = dataset.episode_buffer["episode_index"]
            for key, camera in cameras.items():
                video_path = dataset.root / dataset.meta.get_video_file_path(episode_index, key)
                video_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(row["videos"][camera], video_path)
        dataset.save_episode()
        print(f"{row['path'].name}: {row['frames']} frames, dropped {row['start']} idle")
    if push_to_hub:
        dataset.push_to_hub(tags=["fr3", "maniskill"], private=True, push_videos=True)
    print(f"wrote {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("export_dir", type=Path, nargs="*",
                        help="export_oopsie_10hz folders written by tasks.generate_demos; several = one multi-task dataset, split per task")
    parser.add_argument("--manifest", type=Path, help="JSONL rows with path, task, source_task, seed and split")
    parser.add_argument("--input-root", type=Path, default=Path('.'))
    parser.add_argument("--repo-id", required=True, help="base LeRobot id, e.g. fr3/drag_cube_to_zone")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--split", choices=("all", "train", "validation", "test"), default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--all-train", action="store_true", help="put every episode in the train split (no held-out demos)")
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="replace existing converted splits")
    args = parser.parse_args()
    if args.max_episodes is not None and args.max_episodes < 1:
        parser.error("--max-episodes must be positive")
    if bool(args.export_dir) == bool(args.manifest):
        parser.error("provide either export_dir or --manifest")
    if args.manifest:
        sources = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
        rows = []
        seen = set()
        for source in sources:
            identity = (source['source_task'], source['seed'])
            if identity in seen or source['split'] not in ('train', 'validation', 'test'):
                parser.error(f"duplicate episode or invalid split: {source}")
            seen.add(identity)
            row = read_episode(args.input_root / source['path'])
            if row['prompt'] != source['task'] or row['seed'] != source['seed']:
                parser.error(f"manifest disagrees with episode: {source['path']}")
            row.update(split=source['split'], source_task=source['source_task'], variant=source.get('variant', 'default'))
            rows.append(row)
        rows = rows[:args.max_episodes]
    else:
        rows = []
        for export_dir in args.export_dir:
            paths = sorted(export_dir.glob("sim_*.h5"))[:args.max_episodes]
            task_rows = assign_splits([read_episode(path) for path in paths], args.seed)
            rows += [dict(row, source_task=export_dir.parent.name, **({"split": "train"} if args.all_train else {}))
                     for row in task_rows]
    if not rows:
        parser.error("no source episodes found")
    fps = {row["fps"] for row in rows}
    if fps != {10}:
        parser.error(f"expected 10 Hz export, got {sorted(fps)}")
    manifest = [{key: row[key] for key in ("seed", "prompt", "frames", "split", "start", "source_task", "variant") if key in row} for row in rows]
    for split in ("train", "validation", "test"):
        selected = [row for row in rows if row["split"] == split]
        if selected and args.split in ("all", split):
            convert_split(selected, f"{args.repo_id}_{split}", push_to_hub=args.push_to_hub, overwrite=args.overwrite)
        elif not selected and args.split == "all" and args.overwrite:
            stale = HF_LEROBOT_HOME / f"{args.repo_id}_{split}"
            if stale.exists():
                shutil.rmtree(stale)
    (HF_LEROBOT_HOME / args.repo_id).mkdir(parents=True, exist_ok=True)
    (HF_LEROBOT_HOME / args.repo_id / "split_manifest.json").write_text(json.dumps([dict(r, checked_gripper_motion=True) for r in manifest], indent=2) + "\n")


if __name__ == "__main__":
    main()
