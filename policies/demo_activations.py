"""Activations of any served policy (policies.common.serve protocol: pi0.5, MolmoAct, GR00T, OpenVLA-OFT) on its expert
demos, written like a closed-loop recording (policies/rollout.py) so monitor.data loads them as successful episodes.

The demos are played open loop through the server with policies.evaluate.RemotePolicy, the client of every recorded
rollout, so chunk conversion, noise keys and the stored activations are exactly the rollouts': at every decision (every
10 demo steps = 1 s) the policy sees the demo's three camera frames, its TCP state and the task's prompt
(tasks/<task>/config.yaml); `condition` / `action_expert` = the server's `hidden` / `action_hidden` (serve with
--hidden, and --action-hidden for pi0.5), plus `samples` / `token_uncertainty` when the server returns them. Executed
control rows = the expert's targets, each held STRIDE (2) steps as a rollout executes them at 20 Hz; recording type
`expert_demo`, seeds SEED_BASE + demo episode.

    python -m policies.demo_activations demos/lerobot/fr3/bench7v4_train pi_demos/pour_marbles --task pour_marbles \
        --port 8000 --episodes 200
"""

import argparse
import json
from pathlib import Path

import h5py
import imageio.v2 as iio
import numpy as np
import torch
import yaml

from policies.common import ACTION_STEPS, read_jsonl
from policies.evaluate import RemotePolicy, connect

STRIDE = 2  # control steps per policy step (20 Hz control, 10 Hz policy)
SEED_BASE = 900_000  # demo "seeds" = SEED_BASE + episode index, apart from every rollout seed
VIDEOS = {"base_camera": "image", "wrist_camera": "wrist_image", "opposite_camera": "external_image"}
TASKS_DIR = Path(__file__).resolve().parents[1] / "tasks"


def xyzw_to_wxyz(q):
    return np.concatenate([q[..., 3:4], q[..., :3]], axis=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path, help="the policy's LeRobot training dataset (its expert demos)")
    parser.add_argument("out", type=Path)
    parser.add_argument("--task", required=True, help="task name, e.g. pour_marbles")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0, help="which demos are drawn (shuffled)")
    args = parser.parse_args()
    import pandas as pd

    config = yaml.safe_load((TASKS_DIR / args.task / "config.yaml").read_text())
    prompt = config["prompt"]["templates"][0].format(**config.get("objects", {}))  # e.g. sort's {base_cube_color}
    index = {row["task"]: row["task_index"] for row in read_jsonl(args.dataset / "meta/tasks.jsonl")}
    if prompt not in index:
        parser.error(f"{args.task}'s prompt {prompt!r} is not a task of {args.dataset}")
    mine = []
    for p in sorted((args.dataset / "data").rglob("*.parquet")):
        frame = pd.read_parquet(p, columns=["episode_index", "task_index"])
        if int(frame["task_index"].iloc[0]) == index[prompt]:
            mine.append((int(frame["episode_index"].iloc[0]), p))
    rng = np.random.default_rng(args.seed)
    chosen = sorted(mine[i] for i in rng.permutation(len(mine))[:args.episodes])
    print(f"{args.task}: {len(mine)} demos of {prompt!r}, using {len(chosen)}", flush=True)

    policy = RemotePolicy(connect(args.host, args.port), ACTION_STEPS, args.host, args.port)
    if not policy.metadata.get("hidden"):
        parser.error("the server returns no activations: serve it with --hidden (pi0.5: also --action-hidden)")
    if policy.n_obs_steps != 1:
        parser.error("one-frame policies only (Diffusion Policy: policies/diffusion/demo_activations.py)")
    policy.episode_noise = bool(policy.metadata.get("noise_key"))
    args.out.mkdir(parents=True, exist_ok=True)
    rows, details = [], []
    with h5py.File(args.out / "trajectories.h5", "w") as h5:
        for n, (episode, parquet) in enumerate(chosen):
            frame = pd.read_parquet(parquet)
            states = np.stack(frame["state"]).astype(np.float32)  # (T, 8) [xyz, xyzw, width]
            targets = np.stack(frame["actions"]).astype(np.float32)  # (T, 8) absolute [xyz, xyzw, width]
            video = lambda key: args.dataset / f"videos/chunk-{episode // 1000:03d}/{key}/episode_{episode:06d}.mp4"
            frames = {camera: np.stack(iio.mimread(video(key), memtest=False)) for camera, key in VIDEOS.items()
                      if camera != "opposite_camera" or policy.metadata.get("external_camera") is not False}
            T, seed = len(states), SEED_BASE + episode
            policy.reset_noise([seed])
            chunks, conds, experts, extras, issue = [], [], [], [], []
            for t in range(0, T, ACTION_STEPS):
                images = {camera: torch.from_numpy(f[t][None, None]) for camera, f in frames.items()}  # (1, 1, H, W, 3)
                chunk = policy.predict_action(images, torch.from_numpy(states[t][None, None]), [prompt])
                chunks.append(chunk[0].numpy())
                conds.append(np.asarray(policy.hidden[0], np.float32))
                experts.append(None if policy.action_hidden[0] is None else np.asarray(policy.action_hidden[0], np.float32))
                extras.append(policy.extras[0])
                issue.append(t * STRIDE)
            executed = np.repeat(np.concatenate([targets[:, :3], xyzw_to_wxyz(targets[:, 3:7]), targets[:, 7:8] / 2], 1),
                                 STRIDE, axis=0)
            g = h5.create_group(f"traj_{n}")
            g.create_dataset("actions/executed", data=executed)
            g.create_dataset("meta/decision_id", data=np.repeat(np.arange(T) // ACTION_STEPS, STRIDE).astype(np.int64))
            g.create_dataset("meta/action_chunk_index", data=np.repeat(np.arange(T) % ACTION_STEPS, STRIDE).astype(np.int64))
            g.create_dataset("obs/tcp_state", data=np.repeat(states, STRIDE, axis=0))
            d = g.create_group("decisions")
            d.create_dataset("issue_step", data=np.asarray(issue, np.int64))
            d.create_dataset("state", data=states[::ACTION_STEPS][:, None].astype(np.float32))
            d.create_dataset("predicted_action", data=np.stack(chunks).astype(np.float32))
            d.create_dataset("condition", data=np.stack(conds))
            if all(e is not None for e in experts):
                d.create_dataset("action_expert", data=np.stack(experts))
            for key in ("samples", "token_uncertainty"):
                if all(key in e for e in extras):
                    d.create_dataset(key, data=np.stack([e[key] for e in extras]).astype(np.float32))
            rows.append(dict(episode_id=f"traj_{n}", seed=seed, success=True, outcome="success", steps=len(executed),
                             demo_episode=episode, decision_count=len(issue)))
            details.append(dict(success=True, fail=False, outcome="success", steps=len(executed), seed=seed,
                                final_failure_onset_step=-1.0))
            if n % 20 == 0:
                print(f"  {n + 1}/{len(chosen)} demos", flush=True)
    (args.out / "episodes.json").write_text(json.dumps(details, indent=1))
    (args.out / "manifest.json").write_text(json.dumps(dict(
        recording_type="expert_demo", control_hz=20, policy_hz=10, action_stride_control_steps=STRIDE,
        metadata=dict(task=args.task, prompt=prompt, action_steps=ACTION_STEPS, server=policy.metadata,
                      dataset=str(args.dataset.resolve()), demo_seed=args.seed),
        episodes=rows), indent=1, default=str))
    print(f"wrote {args.out}: {len(rows)} demos", flush=True)


if __name__ == "__main__":
    main()
