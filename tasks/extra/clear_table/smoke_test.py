"""Smoke-test ClearTable stages and continuous transport containment."""

import argparse
import sys

import gymnasium as gym

import tasks  # noqa: F401
from tasks.generate_demos import CartesianPlanner, solve_clear_table

REQUIRED = (
    "success",
    "stage_1_success",
    "stage_2_success",
    "fork_fell_out_during_transport",
    "dropped_fork",
    "dropped_bowl",
    "misaligned_bowl_on_tray",
    "never_grasped_fork",
    "never_grasped_bowl",
    "timeout",
)


def values(info):
    return {key: bool(info[key].item()) for key in REQUIRED}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--episodes", type=int, default=3)
    args = parser.parse_args()
    env = gym.make(
        "ClearTableFR3-v1", obs_mode="rgb", control_mode="pd_ee_delta_pose", sim_backend="cpu"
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
    stage_1 = solve_clear_table(CartesianPlanner(env), "stage_1_only")
    stage_1_ok = bool(stage_1["stage_1_success"].item()) and not bool(stage_1["stage_2_success"].item())
    failed |= not stage_1_ok
    print(f"stage 1 without stage 2 {'PASS' if stage_1_ok else 'FAIL'}", values(stage_1))

    env.reset(seed=21)
    complete = solve_clear_table(CartesianPlanner(env))
    complete_ok = bool(complete["stage_1_success"].item()) and bool(complete["stage_2_success"].item())
    failed |= not complete_ok
    print(f"sequential stages {'PASS' if complete_ok else 'FAIL'}", values(complete))

    env.reset(seed=22)
    fell_out = solve_clear_table(CartesianPlanner(env), "fell_out")
    fell_out_ok = (
        bool(fell_out["stage_1_success"].item())
        and bool(fell_out["fork_fell_out_during_transport"].item())
        and not bool(fell_out["stage_2_success"].item())
        and not bool(fell_out["success"].item())
    )
    failed |= not fell_out_ok
    print(f"aggressive tilted transport {'PASS' if fell_out_ok else 'FAIL'}", values(fell_out))

    env.close()
    print("FAILED" if failed else "ALL CHECKS PASSED")
    sys.exit(int(failed))


if __name__ == "__main__":
    main()
