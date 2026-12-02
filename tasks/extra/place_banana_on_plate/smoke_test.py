"""Smoke-test randomized PlaceBananaOnPlate episodes and its scripted planner."""

import argparse
import sys

import gymnasium as gym

import tasks  # noqa: F401
from tasks.generate_demos import CartesianPlanner, solve_place_banana


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--episodes", type=int, default=3)
    args = parser.parse_args()
    env = gym.make(
        "PlaceBananaOnPlateFR3-v1", obs_mode="rgb",
        control_mode="pd_ee_delta_pose", sim_backend="cpu",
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
        print(
            f"random seed={seed}",
            {key: bool(info[key].item()) for key in ("success", "dropped", "misaligned", "never_grasped", "timeout")},
        )
    for seed in range(3):
        env.reset(seed=seed)
        info = solve_place_banana(CartesianPlanner(env))
        ok = bool(info["success"].item())
        failed |= not ok
        print(f"scripted seed={seed} {'PASS' if ok else 'FAIL'}")
    env.close()
    print("FAILED" if failed else "ALL CHECKS PASSED")
    sys.exit(int(failed))


if __name__ == "__main__":
    main()
