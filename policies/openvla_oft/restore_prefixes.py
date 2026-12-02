"""Build a new OFT dataset with trimmed demonstration prefixes restored from original Oopsie exports."""
import argparse
import json
import tempfile
from pathlib import Path

import av
import h5py
import numpy as np

from policies.cartesian import anchored_actions, model_state
from policies.common import CAMERAS, q99_stats


def restore(source, manifest, split, exports, out):
    if out.exists():
        raise FileExistsError(out)
    rows = [r for r in json.loads(manifest.read_text()) if r["split"] == split]
    with np.load(source / "frames.npz") as archive:
        arrays = dict(archive)
    episode, frame = arrays["episode"], arrays["frame"]
    ids, starts, counts = np.unique(episode, return_index=True, return_counts=True)
    if len(rows) != len(ids) or not np.array_equal(ids, np.arange(len(rows))):
        raise ValueError("Manifest and OFT episode IDs disagree")
    blocks = {k: [] for k in ("episode", "frame", "prompt", "chunks", "proprio")}
    videos = {}
    for i, (row, start, count) in enumerate(zip(rows, starts, counts)):
        sl = slice(start, start + count)
        prompt = arrays["prompt"][start]
        if (row["frames"] != count or arrays["prompts"][prompt] != row["prompt"]
                or not np.all(episode[sl] == i) or not np.array_equal(frame[sl], np.arange(count))):
            raise ValueError(f"Manifest mismatch in episode {i}")
        prefix = row["start"]
        if prefix:
            name = f"sim_{row['seed']:06d}.h5"
            candidates = [d / name for d in exports if d.parent.name == row["source_task"] and (d / name).is_file()]
            if len(candidates) != 1:
                raise ValueError(f"Expected one original export for {row['source_task']}/{name}")
            raw = candidates[0]
            with h5py.File(raw) as f:
                if f.attrs["language_instruction"] != row["prompt"]:
                    raise ValueError(f"Unexpected prompt in {raw}")
                state = np.column_stack([f["observations/robot_states/cartesian_position"][:],
                                         f["observations/robot_states/gripper_position"][:]])
                target = np.column_stack([f["actions/cartesian_position"][:], f["actions/gripper_position"][:]])
                videos[str(i)] = {}
                for camera, key in CAMERAS.items():
                    path = raw.parent / Path(f[f"observations/video_paths/{key}"].asstr()[()]).name
                    with av.open(str(path)) as video:
                        if video.streams.video[0].frames != len(state):
                            raise ValueError(f"Video length differs from robot data in {path}")
                    videos[str(i)][camera] = str(path.resolve())
            future = np.minimum(np.arange(len(state))[:, None] + np.arange(arrays["chunks"].shape[1]), len(state)-1)
            chunks = np.stack([anchored_actions(s, target[t]) for s, t in zip(state, future)])
            proprio = model_state(state)
            for key, full in (("proprio", proprio), ("chunks", chunks)):
                np.testing.assert_allclose(full[prefix:], arrays[key][sl], atol=2e-6, rtol=1e-5)
                blocks[key].append(full[:prefix])
            blocks["episode"].append(np.full(prefix, i))
            blocks["frame"].append(np.arange(prefix))
            blocks["prompt"].append(np.full(prefix, prompt))
        for key in blocks:
            blocks[key].append(frame[sl] + prefix if key == "frame" else arrays[key][sl])
    arrays.update({k: np.concatenate(v) for k, v in blocks.items()})
    for k in ("chunks", "proprio"):
        if not np.isfinite(arrays[k]).all():
            raise ValueError(f"Non-finite {k}")
    n = len(arrays["frame"])
    stats = dict(action=q99_stats(arrays["chunks"].reshape(-1, 7)), proprio=q99_stats(arrays["proprio"]),
                 num_transitions=n, num_trajectories=len(rows))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / out.name
        dest.mkdir()
        np.savez(dest / "frames.npz", **arrays)
        (dest / "video_overrides.json").write_text(json.dumps(videos))
        (dest / "dataset_statistics.json").write_text(json.dumps({out.name: stats}, indent=2))
        dest.rename(out)
    print(f"{n} frames, restored {n-len(frame)} frames across {len(videos)} episodes", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("exports", type=Path, nargs="+")
    p.add_argument("--split", default="train")
    a = p.parse_args()
    restore(a.source, a.manifest, a.split, a.exports, a.out)
