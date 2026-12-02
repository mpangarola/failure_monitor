"""Shared by every policy family (numpy, msgpack and websockets only, so it imports in each policy's own environment):
the websocket protocol of policies/evaluate.RemotePolicy, the LeRobot dataset summary, and the W&B description."""

import functools
import json
import os
import traceback
from pathlib import Path

import msgpack
import numpy as np

# FR3 data layout shared by all policies (policies/pi05/convert.py writes it).
CAMERAS = {"image": "front", "wrist_image": "wrist", "external_image": "external_left"}
STATE = "[xyz, xyzw quaternion, gripper width m] in the robot base frame (models see xyz, 6D rotation, width)"
ACTIONS = "chunks anchored to the observation: [dxyz, world rotation vector, gripper width m]; 10 executed per decision at 10 Hz"
ACTION_STEPS = 10
SAMPLES = 960_000  # training samples per policy, as the pi0.5 run (30k steps x batch 32)


def pack_array(obj):
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


packb = functools.partial(msgpack.packb, default=pack_array)
unpackb = functools.partial(msgpack.unpackb, object_hook=unpack_array)


def serve(infer, metadata, port, host="0.0.0.0"):
    """Websocket server of RemotePolicy: send `metadata`, then answer each observation dict with infer(obs) ->
    {"actions": (H, 7) anchored chunk, "hidden": ..., "action_hidden": ...}; errors go back as a traceback string."""
    from websockets.sync.server import serve as websocket_serve

    def handler(connection):
        connection.send(packb(metadata))
        for message in connection:
            try:
                connection.send(packb(infer(unpackb(message))))
            except Exception:
                connection.send(traceback.format_exc())

    with websocket_serve(handler, host, port, compression=None, max_size=None, ping_interval=None) as server:
        print(f"serving {metadata.get('policy')} on {host}:{port}", flush=True)
        server.serve_forever()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def dataset_prompts(root):
    """Task prompts of a LeRobot v2 dataset, each with its number of episodes."""
    root = Path(root)
    episodes = [task for row in read_jsonl(root / "meta/episodes.jsonl") for task in row["tasks"]]
    return [f"{row['task']} [{episodes.count(row['task'])} demos]" for row in read_jsonl(root / "meta/tasks.jsonl")]


def episodes(root, horizon=ACTION_STEPS):
    """Per episode of a FR3 LeRobot dataset: index, prompt, states (T, 8) and anchored chunks (T, horizon, 7), the
    targets of steps t..t+horizon-1 relative to the state at t (the last target repeated at the end, as RLDS pads)."""
    import pandas as pd

    from policies.cartesian import anchored_actions

    root = Path(root)
    tasks = {row["task_index"]: row["task"] for row in read_jsonl(root / "meta/tasks.jsonl")}
    for parquet in sorted((root / "data").rglob("*.parquet")):
        frame = pd.read_parquet(parquet)
        states, targets = np.stack(frame["state"]), np.stack(frame["actions"])
        future = np.minimum(np.arange(len(states))[:, None] + np.arange(horizon), len(states) - 1)
        chunks = np.stack([anchored_actions(s, targets[f]) for s, f in zip(states, future)])
        yield int(frame["episode_index"].iloc[0]), tasks[int(frame["task_index"].iloc[0])], states.astype(np.float32), chunks


def q99_stats(values):
    """OpenVLA's BOUNDS_Q99 statistics of (N, D) values (all dimensions normalized)."""
    values = np.asarray(values, dtype=np.float64)
    return {"mean": values.mean(0).tolist(), "std": values.std(0).tolist(), "min": values.min(0).tolist(),
            "max": values.max(0).tolist(), "q01": np.quantile(values, 0.01, 0).tolist(),
            "q99": np.quantile(values, 0.99, 0).tolist(), "mask": [True] * values.shape[1]}


def q99_normalize(values, stats):
    """[q01, q99] -> [-1, 1], clipped; constant dimensions -> 0."""
    q01, q99 = np.asarray(stats["q01"]), np.asarray(stats["q99"])
    normalized = np.clip(2 * (values - q01) / np.maximum(q99 - q01, 1e-8) - 1, -1, 1)
    return np.where(np.isclose(q99, q01), 0, normalized).astype(np.float32)


def q99_unnormalize(values, stats):
    q01, q99 = np.asarray(stats["q01"]), np.asarray(stats["q99"])
    return (0.5 * (np.asarray(values) + 1) * (q99 - q01) + q01).astype(np.float32)


def bounds_normalize(values, stats):
    """[min, max] -> [-1, 1] (nothing clipped; q01..q99 clipped a quarter of the anchored chunks' fast moves); constant
    dimensions -> 0."""
    low, high = np.asarray(stats["min"]), np.asarray(stats["max"])
    normalized = np.clip(2 * (np.asarray(values) - low) / np.maximum(high - low, 1e-8) - 1, -1, 1)
    return np.where(np.isclose(high, low), 0, normalized).astype(np.float32)


def bounds_unnormalize(values, stats):
    low, high = np.asarray(stats["min"]), np.asarray(stats["max"])
    return (0.5 * (np.asarray(values) + 1) * (high - low) + low).astype(np.float32)


def wandb_env(policy, dataset_root, recipe, tags=()):
    """W&B team, project, group, tags and run description (policy, data, cameras, state, actions, recipe, prompts)
    through the WANDB_* variables, which wandb.init reads in every policy's own trainer."""
    root = Path(dataset_root)
    info = json.loads((root / "meta/info.json").read_text())
    prompts = dataset_prompts(root)
    os.environ.setdefault("WANDB_ENTITY", "mpangarola")
    os.environ.setdefault("WANDB_PROJECT", "manip_fail")
    os.environ.setdefault("WANDB_RUN_GROUP", root.name)
    os.environ.setdefault("WANDB_TAGS", ",".join(("fr3", "cartesian", "state", "3cams", policy, *tags)))
    notes = (f"FR3 {policy}; dataset {root.name} ({info['total_episodes']} episodes, {info['total_frames']} frames, "
             f"{info['fps']} Hz); cameras {', '.join(CAMERAS.values())}; state {STATE}; actions {ACTIONS}; "
             + "; ".join(f"{key} {value}" for key, value in recipe.items())
             + f"; prompts ({len(prompts)}): " + " | ".join(prompts))
    os.environ.setdefault("WANDB_NOTES", notes)
    print(notes, flush=True)
    return notes
