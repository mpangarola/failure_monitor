"""Smoke-test SetTable random episodes, independent stages, and bowl disturbance."""

import argparse
import sys

import gymnasium as gym
import numpy as np
import sapien

import tasks  # noqa: F401
from tasks.generate_demos import CartesianPlanner, solve_set_table

REQUIRED = (
    "success",
    "stage_1_success",
    "stage_2_success",
    "stage_1_disturbed_by_stage_2",
    "dropped_bowl",
    "dropped_fork",
    "misaligned_bowl",
    "misaligned_fork",
    "never_grasped_bowl",
    "never_grasped_fork",
    "knocked_down_distractor",
    "timeout",
)


def values(info):
    return {key: bool(info[key].item()) for key in REQUIRED}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--episodes", type=int, default=3)
    args = parser.parse_args()
    env = gym.make(
        "SetTableFR3-v1", obs_mode="rgb", control_mode="pd_ee_delta_pose", sim_backend="cpu"
    )
    obs, _ = env.reset(seed=0)
    cameras = {name: tuple(data["rgb"].shape) for name, data in obs["sensor_data"].items()}
    print(f"cameras={cameras} action_space={env.action_space.shape}")
    failed = sorted(cameras) != ["base_camera", "wrist_camera"]

    for seed in range(args.episodes):
        env.reset(seed=seed)
        done = False
        while not done:
            _, _, terminated, truncated, info = env.step(env.action_space.sample())
            done = bool(terminated.any() or truncated.any())
        print(f"random seed={seed}", values(info))

    env.reset(seed=20)
    stage_1 = solve_set_table(CartesianPlanner(env), "stage_1_only")
    stage_1_ok = bool(stage_1["stage_1_success"].item()) and not bool(stage_1["stage_2_success"].item())
    failed |= not stage_1_ok
    print(f"independent stage 1 {'PASS' if stage_1_ok else 'FAIL'}", values(stage_1))

    env.reset(seed=21)
    stage_2 = solve_set_table(CartesianPlanner(env), "stage_2_only")
    stage_2_ok = bool(stage_2["stage_2_success"].item()) and not bool(stage_2["stage_1_success"].item())
    failed |= not stage_2_ok
    print(f"independent stage 2 tracking {'PASS' if stage_2_ok else 'FAIL'}", values(stage_2))

    env.reset(seed=22)
    disturbed = solve_set_table(CartesianPlanner(env), "disturbed")
    disturbed_ok = bool(disturbed["stage_1_success"].item()) and bool(
        disturbed["stage_1_disturbed_by_stage_2"].item()
    )
    failed |= not disturbed_ok
    print(f"scripted fork bump {'PASS' if disturbed_ok else 'FAIL'}", values(disturbed))

    env.reset(seed=23)
    actor = env.unwrapped.distractors[0][0]
    position = actor.pose.sp.p.copy()
    actor.set_pose(sapien.Pose(p=position, q=[np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0]))
    _, _, _, _, knocked = env.step(np.zeros(7, dtype=np.float32))
    knocked_ok = bool(knocked["knocked_down_distractor"].item())
    failed |= not knocked_ok
    print(f"scripted distractor knockdown {'PASS' if knocked_ok else 'FAIL'}", values(knocked))

    env.close()
    print("FAILED" if failed else "ALL CHECKS PASSED")
    sys.exit(int(failed))


if __name__ == "__main__":
    main()
