"""Validate the failure-labelled tasks: scripted success rates, failure rates per perturbation value, and small-object
pixel counts in the 224x224 base camera at reset.

    python -m tasks.failure_validate --task all --seeds 100
"""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from tasks import FAILURE_TASKS
from tasks.failure_solvers import SOLVERS, failure_onset, pause_schedule, replay, run_batch
from tasks.generate_demos import CONTROL_MODE

PATCH_PIXELS = 14 * 14


class Runner:
    def __init__(self, task, args):
        self.task, self.args = task, args

    def env(self, obs_mode="state", num_envs=None, **kwargs):
        return gym.make(FAILURE_TASKS[self.task], num_envs=num_envs or self.args.num_envs, obs_mode=obs_mode,
                        control_mode=CONTROL_MODE, sim_backend=self.args.sim_backend, **kwargs)

    def run(self, env, solve=None, seeds=None, options=None, pauses=None, mode=None, keep_infos=True):
        """Run every seed through env in batches; solve(planner, index) defaults to the task solver in mode."""
        seeds = list(range(self.args.seeds)) if seeds is None else list(seeds)
        solve = solve or (lambda planner, _: SOLVERS[self.task](planner, mode))
        n, records = env.unwrapped.num_envs, []
        for first in range(0, len(seeds), n):
            chunk = seeds[first:first + n]
            batch_options = {key: value[first:first + n] if isinstance(value, list) else value
                             for key, value in (options or {}).items()}
            batch_pauses = {row: pauses[first + row] for row in range(len(chunk))} if pauses else None
            records += run_batch(env, chunk, lambda planner, row: solve(planner, first + row), batch_options,
                                 batch_pauses, keep_infos=keep_infos)
        return records

    def pixels(self, actors_of, **kwargs):
        """Base-camera pixel counts of each actor at reset over the first 20 seeds: (mean, min) per actor index."""
        env = self.env("rgb+segmentation", num_envs=min(self.args.num_envs, 10), **kwargs)
        counts = []
        for first in range(0, 20, env.unwrapped.num_envs):
            seeds = list(range(first, first + env.unwrapped.num_envs))[:max(1, 20 - first)]
            seeds += [seeds[-1]] * (env.unwrapped.num_envs - len(seeds))
            obs, _ = env.reset(seed=seeds if len(seeds) > 1 else seeds[0])
            segmentation = obs["sensor_data"]["base_camera"]["segmentation"][..., 0].cpu().numpy()
            for row in range(len(seeds)):
                counts.append([int((segmentation[row] == actor.per_scene_id[row].item()).sum()) if active else -1
                               for actor, active in actors_of(env.unwrapped, row)])
        env.close()
        counts = np.array(counts, dtype=float)
        counts[counts < 0] = np.nan
        mean, low = np.nanmean(counts, axis=0), np.nanmin(counts, axis=0)
        return dict(mean=mean.round(1).tolist(), min=low.tolist(), below_patch=bool((low < PATCH_PIXELS).any()))


def rate(records, key):
    return round(float(np.mean([bool(r["final"][key]) for r in records])), 3)


def steps(records):
    lengths = [len(r["actions"]) for r in records]
    return dict(median=int(np.median(lengths)), max=int(max(lengths)))


def validate_carry_stack(run, out):
    env = run.env()
    demos = run.run(env)
    out["success_high_friction"] = dict(success=rate(demos, "success"), fail=rate(demos, "fail"),
                                        robot_touched_top_cube=rate(demos, "robot_touched_top_cube"), steps=steps(demos))
    good = [r for r in demos if r["final"]["success"]]
    for mu in (0.0, 0.02, 0.05, 0.1, 0.2):
        records = run.run(env, options={"top_cube_friction": mu})
        out[f"low_friction_mu{mu}"] = dict(fail=rate(records, "fail"), success=rate(records, "success"))
        replays = run.run(env, lambda planner, i: replay(planner, good[i]["actions"]), seeds=[r["seed"] for r in good],
                          options={"top_cube_friction": mu})
        out[f"replay_mu{mu}"] = dict(fail=rate(replays, "fail"), success=rate(replays, "success"), pairs=len(replays))
    env.close()
    for scale in (1.5, 2.0):
        env = run.env(carry_speed_scale=scale)
        records = run.run(env, options={"top_cube_friction": 0.1})
        out[f"carry_speed_scale{scale}_mu0.1"] = dict(fail=rate(records, "fail"), success=rate(records, "success"))
        env.close()
    for size in (0.01, 0.04, 0.06):
        env = run.env(top_cube_size=size)
        records = run.run(env)
        out[f"top_cube_size{size}"] = dict(success=rate(records, "success"),
                                           robot_touched_top_cube=rate(records, "robot_touched_top_cube"))
        env.close()
    for size in (0.01, 0.02, 0.04, 0.06):
        out[f"pixels_top_cube_size{size}"] = run.pixels(lambda e, row: [(e.top_cube, True), (e.box, True)], top_cube_size=size)


def validate_slide_puck(run, out):
    for d in (0.10, 0.25, 0.45):
        env = run.env(target_distance=d)
        records = run.run(env)
        errors = [abs(float(r["infos"][int(r["final"]["push_end_step"])]["predicted_rest_dist"]) - float(r["final"]["puck_to_target_dist"]))
                  for r in records if r["final"]["push_end_step"] >= 0]
        out[f"distance{d}"] = dict(success=rate(records, "success"), fail=rate(records, "fail"), steps=steps(records),
                                   final_dist_max=round(max(float(r["final"]["puck_to_target_dist"]) for r in records), 4),
                                   rest_prediction_error_mean=round(float(np.mean(errors)), 4))
        env.close()
    for noise in (5.0, 10.0, 15.0, 20.0):
        env = run.env(push_angle_noise_deg=noise)
        records = run.run(env)
        failed = [r for r in records if r["final"]["fail"]]
        lead = [int(r["final"]["failure_onset_step"]) - int(r["final"]["push_end_step"]) for r in failed]
        out[f"push_angle_noise{noise}"] = dict(fail=rate(records, "fail"), success=rate(records, "success"),
                                               onset_minus_push_end=dict(median=int(np.median(lead)), max=int(max(lead))) if lead else None)
        env.close()
    for scale in (0.8, 1.2):
        env = run.env(push_speed_scale=scale)
        records = run.run(env)
        out[f"push_speed_scale{scale}"] = dict(fail=rate(records, "fail"), success=rate(records, "success"))
        env.close()
    out["pixels_puck"] = run.pixels(lambda e, row: [(e.puck, True)])


def validate_blocks(run, out):
    env = run.env()
    seeds = list(range(run.args.seeds))
    for n in range(env.unwrapped.min_blocks, env.unwrapped.max_blocks + 1):
        records = run.run(env, options={"num_blocks": n}, keep_infos=False)
        out[f"N{n}"] = dict(success=rate(records, "success"), fail=rate(records, "fail"), steps=steps(records))
    nominal = run.run(env, keep_infos=False)
    out["mixed_N"] = dict(success=rate(nominal, "success"), steps=steps(nominal))
    for fraction in (0.25, 0.5, 1.0):
        pauses = [pause_schedule(len(r["actions"]), fraction, np.random.default_rng([r["seed"], int(fraction * 100)]))
                  for r in nominal]
        records = run.run(env, seeds=seeds, pauses=pauses, keep_infos=False)
        paused = [np.mean(r["pause_active"]) for r in records]
        out[f"pause{fraction}"] = dict(success=rate(records, "success"), steps=steps(records),
                                       pause_share_of_steps=round(float(np.mean(paused)), 3))
    for mode in ("drop", "early_stop", "stall"):
        records = run.run(env, mode=mode, keep_infos=False)
        per_n = {}
        for r in records:
            per_n.setdefault(int(r["final"]["num_blocks"]), []).append(bool(r["final"]["fail"]))
        onsets = [failure_onset(run.task, r, mode) for r in records if r["final"]["fail"]]
        out[f"mode_{mode}"] = dict(fail=rate(records, "fail"), success=rate(records, "success"),
                                   fail_per_N={n: round(float(np.mean(v)), 3) for n, v in sorted(per_n.items())},
                                   onset_found=round(float(np.mean([o >= 0 for o in onsets])), 3) if onsets else None)
    env.close()
    out["pixels_cubes"] = run.pixels(lambda e, row: [(c, bool(e.active[row, i])) for i, c in enumerate(e.cubes)])


def validate_bowl(run, out):
    env = run.env()
    off = run.run(env)
    out["unperturbed"] = dict(success=rate(off, "success"), fail=rate(off, "fail"), steps=steps(off))
    env.close()
    for displacement in (0.01, 0.02, 0.03, 0.04, 0.05):
        env = run.env(displacement=displacement)
        lead = env.unwrapped.displacement_lead_steps
        on = run.run(env, lambda planner, i: replay(planner, off[i]["actions"]),
                     options={"displace": True, "displace_step": [r["labels"]["close_action"] + 1 - lead for r in off]})
        widths = {True: [], False: []}
        for a, b in zip(off, on):
            # Width once the scripted close has finished: delay + travel + 4 settle steps after the close command.
            end = min(a["labels"]["close_action"] + 1 + 18, len(b["infos"]) - 1)
            widths[bool(b["infos"][end]["is_grasped"])].append(float(b["infos"][end]["gripper_width"]))
        # Actions match over their common length: a replay holds its last action past the source episode's end
        # and stops early if it succeeds sooner.
        same = all(np.array_equal(np.stack(a["actions"])[:len(b["actions"])], np.stack(b["actions"])[:len(a["actions"])])
                   for a, b in zip(off, on))
        out[f"displacement{displacement}"] = dict(
            fail=rate(on, "fail"), success=rate(on, "success"), identical_actions=same,
            gripper_width_grasped=dict(n=len(widths[True]), mean=round(float(np.mean(widths[True])), 4)) if widths[True] else None,
            gripper_width_missed=dict(n=len(widths[False]), mean=round(float(np.mean(widths[False])), 4)) if widths[False] else None,
        )
        env.close()
    out["pixels_cube"] = run.pixels(lambda e, row: [(e.cube, True)])


def validate_load_and_move_plate(run, out):
    env = run.env()
    for mu in (1.0, 0.5, 0.1, 0.0):
        records = run.run(env, options={"block_plate_friction": mu})
        out[f"friction_{mu}"] = dict(success=rate(records, "success"), fail=rate(records, "fail"),
                                      final_offset_mean=round(float(np.mean([
                                          r["final"]["block_plate_offset"] for r in records])), 4), steps=steps(records))
    env.close()
    out["pixels_block_plate"] = run.pixels(lambda e, row: [(e.block, True), (e.plate, True)])


VALIDATORS = {
    "carry_stack_to_shelf": validate_carry_stack,
    "slide_puck_to_target": validate_slide_puck,
    "put_blocks_in_bin": validate_blocks,
    "place_block_in_bowl": validate_bowl,
    "load_and_move_plate": validate_load_and_move_plate,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--task", choices=[*FAILURE_TASKS, "all"], default="all")
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--num-envs", type=int, default=25)
    parser.add_argument("--sim-backend", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--out", type=Path, default=Path("outputs/failure_suite"))
    args = parser.parse_args()
    if args.sim_backend == "cpu":
        args.num_envs = 1
    args.out.mkdir(parents=True, exist_ok=True)
    for task in FAILURE_TASKS if args.task == "all" else [args.task]:
        result = {}
        path = args.out / f"validation_{task}.json"
        try:
            VALIDATORS[task](Runner(task, args), result)
        finally:
            path.write_text(json.dumps(result, indent=2))  # partial results survive a crash
        for key, value in result.items():
            if key.startswith("pixels") and value["below_patch"]:
                print(f"WARNING {task} {key}: an object covers fewer than {PATCH_PIXELS} pixels (one 14x14 patch)")
        print(f"{task}: {json.dumps(result, indent=1)}\nwrote {path}", flush=True)


if __name__ == "__main__":
    main()
