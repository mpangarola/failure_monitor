"""Hybrid simulation rollout: scripted blue-cube push, then the served OFT stacks the yellow cube."""
import argparse
from pathlib import Path

import imageio.v2 as iio
import numpy as np
import torch

from policies.cartesian import rotation_6d_to_quaternion
from policies.evaluate import RemotePolicy, connect
from policies.rollout import CONTROL_HZ, make_env
from tasks.generate_demos import CartesianPlanner, OPEN, solve_drag


def predict_chunk(base, obs, policy):
    cameras = ("base_camera", "wrist_camera", "opposite_camera")
    pose = (base.agent.robot.pose.inv() * base.agent.tcp.pose).raw_pose
    quat = pose[:, [4, 5, 6, 3]]
    quat = torch.where(quat[:, :1] < 0, -quat, quat)
    state = torch.cat((pose[:, :3], quat, 2 * obs["agent"]["qpos"][:, 7:8]), dim=1)
    images = {k: obs["sensor_data"][k]["rgb"][:, None] for k in cameras}
    chunk = policy.predict_action(images, state[:, None], base.prompts)[0].numpy()
    if not np.isfinite(chunk).all():
        raise FloatingPointError("OFT returned non-finite targets")
    return chunk


def episode(env, policy, seed, video):
    obs, info = env.reset(seed=[seed])
    base = env.unwrapped
    cameras = ("base_camera", "wrist_camera", "opposite_camera")
    policy.reset_noise([seed])

    def step(action):
        nonlocal obs, info
        obs, _, terminated, truncated, info = env.step(action)
        if video:
            video.append_data(np.concatenate([obs["sensor_data"][k]["rgb"][0].cpu().numpy() for k in cameras], axis=1))
        return terminated, truncated, info

    planner = CartesianPlanner(env, step=step)
    solve_drag(planner, cube_actor=base.base_cube, finish=False)
    in_zone = bool(info["subgoal_in_zone"].item())
    if in_zone and not planner.done:
        planner.set_gripper(OPEN)
    done = planner.done or not in_zone
    while not done:
        chunk = predict_chunk(base, obs, policy)
        for target in chunk:
            q = rotation_6d_to_quaternion(target[3:9])
            action = np.r_[target[:3], q[[3, 0, 1, 2]], target[9]].astype(np.float32)
            for _ in range(CONTROL_HZ // 10):
                terminated, truncated, info = step(action)
                done = bool(terminated.item() or truncated.item())
                if done:
                    break
            if done:
                break
    return in_zone, bool(info["success"].item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8060)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed-offset", type=int, default=100000)
    parser.add_argument("--video-dir", type=Path)
    args = parser.parse_args()
    if args.video_dir:
        args.video_dir.mkdir(parents=True, exist_ok=True)
    env = make_env("sort_then_stack", 1, "gpu", None, "pd_ee_target_pose", True)
    try:
        with connect("localhost", args.port) as connection:
            policy = RemotePolicy(connection, 10)
            if policy.metadata.get("policy") != "openvla-oft":
                raise ValueError("Expected an OpenVLA-OFT server")
            print(policy.metadata["checkpoint"], flush=True)
            for seed in range(args.seed_offset, args.seed_offset + args.episodes):
                video = iio.get_writer(args.video_dir / f"{seed}.mp4", fps=CONTROL_HZ) if args.video_dir else None
                try:
                    in_zone, success = episode(env, policy, seed, video)
                    print(f"{seed} scripted_push={in_zone} hybrid_success={success}", flush=True)
                finally:
                    if video:
                        video.close()
    finally:
        env.close()


if __name__ == "__main__":
    main()
