"""Record annotated videos of the single-arm DuoBench tasks (pour_marbles, block_balance) with their scripted solvers.

    python -m tasks.duobench_videos --task all --num-success 3 --num-failure 2

Videos go to videos/<TaskName>/{success,failure}/ with the base, wrist and render cameras side by side (plus the mirrored
outside camera with --opposite-camera) and the status,
diagnostics and failure onset on top. Failures are natural ones: pour_marbles runs full cups (num_marbles=max) and keeps
spills; block_balance runs the solver in "blind" mode (no weight feel), which tips the beam when the heavy block goes
first.
"""

import argparse
import io
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw

from tasks import failure_videos
from tasks.extra.block_balance import task as block_balance
from tasks.failure_solvers import run_batch
from tasks.failure_videos import CELL, FONT, Capture, annotate, jpeg, write_video
from tasks.generate_demos import CONTROL_MODE
from tasks.pour_marbles import task as pour_marbles

TASKS = {
    "pour_marbles": ("PourMarbles-v1", pour_marbles.solve, ("num_marbles", "marbles_in_target", "marbles_spilled"),
                     dict(mode=None, options={"num_marbles": pour_marbles.CONFIG["objects"]["max_marbles"]})),
    "block_balance": ("BlockBalance-v1", block_balance.solve, ("heavy_block", "blocks_on_beam", "beam_tilt_deg"),
                      dict(mode="blind", options={})),
}


class OppositeCapture(Capture):
    """Capture with the mirrored outside camera (opposite_camera) as an extra column: base | wrist, render, opposite."""

    def __call__(self, obs, info, actions, rows):
        super().__call__(obs, info, actions, rows)
        opposite = obs["sensor_data"]["opposite_camera"]["rgb"]
        for row in rows:
            frame = np.asarray(Image.open(io.BytesIO(self.frames[row][-1])))
            column = Image.fromarray(opposite[row].cpu().numpy()).resize((CELL, CELL))
            canvas = np.zeros((2 * CELL, 4 * CELL, 3), dtype=np.uint8)
            canvas[:, :3 * CELL] = frame
            canvas[:CELL, 3 * CELL:] = np.asarray(column)
            image = Image.fromarray(canvas)
            ImageDraw.Draw(image).text((3 * CELL + 4, 2), "opposite", font=FONT, fill=(255, 255, 255))
            self.frames[row][-1] = jpeg(np.asarray(image))


def collect(env, task, count, keep, mode, options, first_seed, max_attempts):
    """Run seeds in batches until `count` episodes pass keep(final info); return them in failure_videos' format."""
    env_id, solve, _, _ = TASKS[task]
    n, kept = env.unwrapped.num_envs, []
    for first in range(first_seed, first_seed + max_attempts, n):
        if len(kept) >= count:
            break
        seeds = list(range(first, first + n))
        capture = OppositeCapture(env) if env.unwrapped.opposite_camera else Capture(env)
        records = run_batch(env, seeds, lambda planner, row: solve(planner, mode), options, on_step=capture)
        for row, record in enumerate(records):
            final = record["final"]
            if keep(final) and len(kept) < count:
                meta = dict(seed=record["seed"], failure_onset_step=int(final["failure_onset_step"]), labels=record["labels"])
                status = "success" if final["success"] else "failure"
                kept.append(dict(record=record, frames=capture.frames[row], meta=meta,
                                 title=f"{env_id}  seed{record['seed']}  {status}{'  ' + mode if mode else ''}"))
    if len(kept) < count:
        print(f"WARNING {task}: kept {len(kept)}/{count} episodes")
    return kept


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--task", default="all", choices=["all", *TASKS])
    parser.add_argument("--num-success", type=int, default=3)
    parser.add_argument("--num-failure", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0, help="first episode seed")
    parser.add_argument("--max-attempts", type=int, default=40)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--video-dir", type=Path, default=Path("videos"))
    parser.add_argument("--opposite-camera", action="store_true", help="add the mirrored outside camera as a panel")
    args = parser.parse_args()
    for task in TASKS if args.task == "all" else [args.task]:
        env_id, _, overlay, failure = TASKS[task]
        failure_videos.OVERLAY[task] = overlay
        env = gym.make(env_id, num_envs=args.num_envs, obs_mode="rgb", control_mode=CONTROL_MODE, sim_backend="gpu",
                       opposite_camera=args.opposite_camera)
        groups = dict(
            success=collect(env, task, args.num_success, lambda f: bool(f["success"]), None, {}, args.seed, args.max_attempts),
            failure=collect(env, task, args.num_failure, lambda f: bool(f["fail"]), failure["mode"], failure["options"],
                            args.seed + 1000, args.max_attempts),
        )
        for group, episodes in groups.items():
            for episode in episodes:
                path = args.video_dir / env_id.removesuffix("-v1") / group / f"seed{episode['meta']['seed']}.mp4"
                write_video(path, (annotate(task, episode, t) for t in range(len(episode["frames"]))), env.unwrapped.control_freq)
                print(path, episode["meta"])
        env.close()


if __name__ == "__main__":
    main()
