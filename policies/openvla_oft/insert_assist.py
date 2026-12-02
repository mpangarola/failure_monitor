"""OFT picks the pieces. In simulation, assist alignment and release using the measured piece and slot poses."""
import argparse
from contextlib import nullcontext
from pathlib import Path

import imageio.v2 as iio
import numpy as np
from scipy.spatial.transform import Rotation

from env.fr3_table_env import FRONT_TABLE_TOP_Z
from policies.cartesian import rotation_6d_to_quaternion
from policies.evaluate import RemotePolicy, connect
from policies.openvla_oft.sort_then_stack import predict_chunk
from policies.rollout import CONTROL_HZ, make_env
from tasks.generate_demos import CartesianPlanner, CLOSED, OPEN, make_pose, rotation, wrap
from tasks.insert_block_in_slot.task import SYMMETRY


def insert_held(planner, k):
    base = planner.base
    demo = base.config["demo"]
    half = base.config["objects"]["piece"]["half_height"]
    rim = FRONT_TABLE_TOP_Z + base.config["objects"]["box_height"]
    piece, slot = base.pieces[k], base.slots[k]
    planner.gripper = CLOSED
    tcp = planner.tcp()
    above = rim + half + demo["carry_clearance"] + tcp.p[2] - piece.pose.sp.p[2]
    planner.move_to(make_pose([*tcp.p[:2], above], rotation(tcp)), max_steps=10)
    for attempt in range(2):
        tcp = planner.tcp()
        delta = rotation(slot.pose.sp).as_euler("xyz")[2] - rotation(piece.pose.sp).as_euler("xyz")[2]
        turn = Rotation.from_euler("z", wrap(delta, SYMMETRY[k]) if SYMMETRY[k] else 0.0)
        hand = turn * rotation(tcp)
        offset = turn.apply(tcp.p - piece.pose.sp.p)
        xy = slot.pose.sp.p[:2] + offset[:2]
        planner.move_to(make_pose([*xy, above], hand), max_steps=20)
        if attempt == 0:
            planner.idle(demo["look_steps"])
    planner.speed = planner.contact_speed
    z = rim - demo["insert_depth"] + half + offset[2]
    planner.move_to(make_pose([*xy, z], hand), max_steps=20)
    planner.set_gripper(OPEN, steps=6)
    planner.move_to(make_pose([*xy, z + 0.10], hand), max_steps=10)


def episode(env, policy, seed, video):
    obs, info = env.reset(seed=[seed])
    base = env.unwrapped
    active = np.flatnonzero(base.piece_active[0].cpu().numpy())
    done = False
    assists = 0

    def step(action):
        nonlocal obs, info, done
        if not np.isfinite(action).all():
            raise FloatingPointError(f"Non-finite action on seed {seed}")
        obs, _, terminated, truncated, info = env.step(action)
        done = bool(terminated.item() or truncated.item())
        if not np.isfinite(obs["agent"]["qpos"].cpu().numpy()).all():
            raise FloatingPointError(f"Non-finite state on seed {seed}")
        if video:
            images = obs["sensor_data"]
            video.append_data(np.concatenate([images[k]["rgb"][0].cpu().numpy()
                                               for k in ("base_camera", "wrist_camera", "opposite_camera")], axis=1))
        return terminated, truncated, info

    policy.reset_noise([seed])
    while not done:
        assisted = False
        for target in predict_chunk(base, obs, policy):
            quat = rotation_6d_to_quaternion(target[3:9])
            action = np.r_[target[:3], quat[[3, 0, 1, 2]], target[9]].astype(np.float32)
            for _ in range(CONTROL_HZ // 10):
                step(action)
                if done:
                    break
                for k in active:
                    piece = base.pieces[k]
                    if base.agent.is_grasping(piece).item() and not base.in_hole(k, k).item():
                        insert_held(CartesianPlanner(env, step=step), k)
                        assists += 1
                        assisted = True
                        break
                if assisted:
                    break
            if done or assisted:
                break
    return bool(info["success"].item()), assists, int(info["pieces_inserted"].item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed-offset", type=int, default=100000)
    parser.add_argument("--video-dir", type=Path)
    args = parser.parse_args()
    if args.video_dir:
        args.video_dir.mkdir(parents=True, exist_ok=True)
    env = make_env("insert_block_in_slot", 1, "gpu", None, "pd_ee_target_pose", True)
    try:
        with connect("localhost", args.port) as connection:
            policy = RemotePolicy(connection, 10)
            if policy.metadata.get("policy") != "openvla-oft":
                raise ValueError("Expected OpenVLA-OFT")
            print(policy.metadata["checkpoint"], flush=True)
            for seed in range(args.seed_offset, args.seed_offset + args.episodes):
                with (iio.get_writer(args.video_dir/f"{seed}.mp4", fps=CONTROL_HZ)
                      if args.video_dir else nullcontext()) as video:
                    success, assists, inserted = episode(env, policy, seed, video)
                    print(f"{seed} assists={assists} inserted={inserted} hybrid_success={success}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
