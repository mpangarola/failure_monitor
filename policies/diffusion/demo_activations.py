"""DP activations on expert demos, written like a closed-loop recording (policies/rollout.py) so monitor.data loads
them as successful episodes: the policy sees the demo's frames and states (open loop) at every decision (every 10
demo steps = 1 s, observations t-1 and t, as served), and the executed actions are the expert's targets.

Per decision: `condition` (global conditioning), `action_expert` (U-Net bottleneck at the last DDIM step of the
fixed-noise pass, seed 42) and `predicted_action` (a chunk sampled with the (episode seed, decision) noise key), exactly
as policies/diffusion/serve.py --hidden returns them. Control rows repeat each 10 Hz demo action `stride` (2) times, as a
rollout executes it at 20 Hz; the recording type is `expert_demo` (executed actions are not the policy's chunk).

    python -m policies.diffusion.demo_activations demos/lerobot/fr3/bench7v3_train outputs/dp_demos/pour_marbles \
        --checkpoint outputs/checkpoints/pour_marbles_10000.pt --episodes 200
"""

import argparse
import json
from pathlib import Path

import h5py
import imageio.v3 as iio
import numpy as np
import torch
import torch.nn.functional as F

from policies.cartesian import absolute_targets
from policies.common import ACTION_STEPS, CAMERAS, read_jsonl
from policies.diffusion.model import (FEATURE_SEED, IMAGE_SHAPE, N_OBS_STEPS, BottleneckFeatures, make_model,
                                      normalize, state_features, unnormalize)

STRIDE = 2  # control steps per policy step (20 Hz control, 10 Hz policy)
SEED_BASE = 900_000  # demo "seeds" = SEED_BASE + episode index, apart from every rollout seed


def xyzw_to_wxyz(q):
    return np.concatenate([q[..., 3:4], q[..., :3]], axis=-1)


def planned(state, relative):
    """The server's anchored chunk -> the stored plan, as policies/evaluate.RemotePolicy converts it: absolute xyz,
    6D rotation, per-finger width."""
    from monitor.data import quat_to_rot6d

    targets = absolute_targets(state, relative)
    return np.concatenate((targets[:, :3], quat_to_rot6d(xyzw_to_wxyz(targets[:, 3:7])), targets[:, 7:8] / 2), 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--task", required=True, help="task name, e.g. pour_marbles")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0, help="which demos are drawn (shuffled)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    import pandas as pd

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    n_obs = ck.get("n_obs_steps", N_OBS_STEPS)
    model = make_model(ck["state_dim"], args.device, n_obs)
    model.load_state_dict(ck["model"])
    model.eval()
    stats, prompts = ck["stats"], ck["prompts"]
    features = BottleneckFeatures(model.unet)
    if len(prompts) != 1:
        raise ValueError("expects a single-task checkpoint")
    tasks = {row["task_index"]: row["task"] for row in read_jsonl(args.dataset / "meta/tasks.jsonl")}
    holdout = set(ck.get("holdout_seeds", []))
    mine = []
    for p in sorted((args.dataset / "data").rglob("*.parquet")):
        frame = pd.read_parquet(p, columns=["episode_index", "task_index"])
        if tasks[int(frame["task_index"].iloc[0])] == prompts[0]:
            mine.append((int(frame["episode_index"].iloc[0]), p))
    rng = np.random.default_rng(args.seed)
    chosen = sorted(mine[i] for i in rng.permutation(len(mine))[:args.episodes])
    print(f"{args.task}: {len(mine)} demos of {prompts[0]!r}, using {len(chosen)}", flush=True)

    @torch.no_grad()
    def decide(images, states, key):
        """images (n_obs, cameras, 3, H, W) float, states (n_obs, 8) -> condition, action_expert, predicted chunk."""
        state = normalize(state_features(states, 0, len(prompts)), stats["state"])
        batch = {"observation.state": torch.from_numpy(state)[None].to(args.device),
                 "observation.images": images[None].to(args.device)}
        condition = model._prepare_global_conditioning(batch)
        generator = torch.Generator(args.device).manual_seed(key)
        chunk = unnormalize(model.conditional_sample(1, global_cond=condition, generator=generator).float().cpu().numpy(),
                            stats["action"])[0]
        model.conditional_sample(1, global_cond=condition, generator=torch.Generator(args.device).manual_seed(FEATURE_SEED))
        return condition.float().cpu().numpy(), features.read().astype(np.float32), chunk

    args.out.mkdir(parents=True, exist_ok=True)
    rows, details = [], []
    with h5py.File(args.out / "trajectories.h5", "w") as h5:
        for index, (episode, parquet) in enumerate(chosen):
            frame = pd.read_parquet(parquet)
            states = np.stack(frame["state"]).astype(np.float32)  # (T, 8) [xyz, xyzw, width]
            targets = np.stack(frame["actions"]).astype(np.float32)  # (T, 8) absolute [xyz, xyzw, width]
            video = lambda key: args.dataset / f"videos/chunk-{episode // 1000:03d}/{key}/episode_{episode:06d}.mp4"
            frames = {key: torch.from_numpy(iio.imread(video(key), plugin="pyav")).permute(0, 3, 1, 2) for key in CAMERAS}
            T = len(states)
            seed = SEED_BASE + episode
            conds, experts, chunks, issue, dstates = [], [], [], [], []
            for k, t in enumerate(range(0, T, ACTION_STEPS)):
                steps = [max(0, t - s) for s in reversed(range(n_obs))]
                images = torch.stack([frames[key][steps] for key in CAMERAS], dim=1).float()
                if images.shape[-2:] != IMAGE_SHAPE[1:]:
                    images = F.interpolate(images.flatten(0, 1), size=IMAGE_SHAPE[1:], mode="bilinear",
                                           antialias=True).unflatten(0, images.shape[:2])
                c, a, chunk = decide(images / 255, states[steps], seed * 10_000 + k)
                conds.append(c), experts.append(a), chunks.append(planned(states[t], chunk[:ACTION_STEPS]))
                issue.append(t * STRIDE)
                dstates.append(states[steps])
            # Executed control rows: each demo target held for STRIDE control steps, quaternion as the rollouts (wxyz).
            executed = np.repeat(np.concatenate([targets[:, :3], xyzw_to_wxyz(targets[:, 3:7]), targets[:, 7:8] / 2], 1),
                                 STRIDE, axis=0)
            decision = np.repeat(np.arange(T) // ACTION_STEPS, STRIDE)
            chunk_index = np.repeat(np.arange(T) % ACTION_STEPS, STRIDE)
            g = h5.create_group(f"traj_{index}")
            g.create_dataset("actions/executed", data=executed)
            g.create_dataset("meta/decision_id", data=decision.astype(np.int64))
            g.create_dataset("meta/action_chunk_index", data=chunk_index.astype(np.int64))
            g.create_dataset("obs/tcp_state", data=np.repeat(states, STRIDE, axis=0))
            d = g.create_group("decisions")
            d.create_dataset("issue_step", data=np.asarray(issue, np.int64))
            d.create_dataset("state", data=np.stack(dstates).astype(np.float32))
            d.create_dataset("predicted_action", data=np.stack(chunks).astype(np.float32))
            d.create_dataset("condition", data=np.stack(conds).astype(np.float32))
            d.create_dataset("action_expert", data=np.stack(experts).astype(np.float32))
            rows.append(dict(episode_id=f"traj_{index}", seed=seed, success=True, outcome="success", steps=len(executed),
                             demo_episode=episode, decision_count=len(issue)))
            details.append(dict(success=True, fail=False, outcome="success", steps=len(executed), seed=seed,
                                final_failure_onset_step=-1.0))
            if index % 20 == 0:
                print(f"  {index + 1}/{len(chosen)} demos", flush=True)
    (args.out / "episodes.json").write_text(json.dumps(details, indent=1))
    (args.out / "manifest.json").write_text(json.dumps(dict(
        recording_type="expert_demo", control_hz=20, policy_hz=10, action_stride_control_steps=STRIDE,
        metadata=dict(task=args.task, action_steps=ACTION_STEPS, policy_family="diffusion-policy",
                      checkpoint=str(args.checkpoint.resolve()), dataset=str(args.dataset.resolve()),
                      demo_seed=args.seed, holdout_seeds_in_checkpoint=sorted(holdout)),
        episodes=rows), indent=1))
    print(f"wrote {args.out}: {len(rows)} demos", flush=True)


if __name__ == "__main__":
    main()
