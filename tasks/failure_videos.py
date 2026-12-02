"""Generate labelled success and failure episodes of the failure tasks: trajectories (.h5 + .json) and annotated videos.

    python -m tasks.failure_videos --task all --num-success 5 --num-failure 5
    python -m tasks.failure_videos --task carry_stack_to_shelf --mode low_friction --set top_cube_size=0.04

Videos go to videos/<TaskName>/{success,failure,pairs}/ with the base, wrist and render cameras side by side, the
step, status and task diagnostics on top, and a red border from failure_onset_step on; plus videos/<TaskName>/montage.mp4.
"""

import argparse
import io
import json
from pathlib import Path

import gymnasium as gym
import h5py
import imageio
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont

from tasks import FAILURE_TASKS
from tasks.failure_solvers import SOLVERS, failure_onset, pause_schedule, replay, run_batch
from tasks.generate_demos import CONTROL_MODE, export_dataset, to_numpy_obs

MODES = {
    "carry_stack_to_shelf": ("low_friction", "replay"),
    "slide_puck_to_target": ("push_angle",),
    "put_blocks_in_bin": ("drop", "early_stop", "stall"),
    "place_block_in_bowl": ("displace",),
    "load_and_move_plate": ("low_friction", "replay"),
}
OVERLAY = {
    "carry_stack_to_shelf": ("top_cube_on_box", "top_cube_offset"),
    "slide_puck_to_target": ("puck_to_target_dist",),
    "put_blocks_in_bin": ("num_blocks", "num_in_bin"),
    "place_block_in_bowl": ("is_grasped", "gripper_width", "cube_to_bowl_dist"),
    "load_and_move_plate": ("block_loaded", "transport_started", "block_plate_offset", "plate_to_zone_dist"),
}
CELL, BAND, BORDER = 224, 64, 8
FONT = ImageFont.load_default(size=15)
BIG_FONT = ImageFont.load_default(size=40)
RED, YELLOW = (230, 40, 40), (250, 210, 30)


def jpeg(image):
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


class Capture:
    """Per-env camera frames (JPEG, composed base | wrist | render) and flattened observations for the h5."""

    def __init__(self, env):
        self.base = env.unwrapped
        self.frames, self.obs = {}, {}

    def __call__(self, obs, info, actions, rows):
        if actions is None:
            self.frames, self.obs = {row: [] for row in rows}, {row: [] for row in rows}
        scene = self.base.scene
        scene.update_render(update_sensors=False, update_human_render_cameras=True)
        render = scene.get_human_render_camera_images("render_camera")["render_camera"].cpu().numpy()
        flat = to_numpy_obs(obs)
        sensors = obs["sensor_data"]
        for row in rows:
            image = Image.fromarray(render[row][..., :3]).resize((2 * CELL, 2 * CELL), Image.Resampling.LANCZOS)
            canvas = np.zeros((2 * CELL, 4 * CELL, 3), dtype=np.uint8)
            canvas[:CELL, :CELL] = sensors["base_camera"]["rgb"][row].cpu().numpy()
            canvas[CELL:, :CELL] = sensors["wrist_camera"]["rgb"][row].cpu().numpy()
            canvas[:, CELL:3 * CELL] = np.asarray(image)
            self.frames[row].append(jpeg(canvas[:, :3 * CELL]))
            self.obs[row].append({key: value[row] for key, value in flat.items()})


def number(value):
    value = value.float().reshape(-1)[0].item() if torch.is_tensor(value) else float(value)
    return f"{value:.3f}" if value != int(value) else str(int(value))


def annotate(task, episode, t):
    """Frame t of an episode with the status band, task diagnostics and timing borders."""
    record = episode["record"]
    info = record["infos"][min(t, len(record["infos"]) - 1)]
    frame = Image.open(io.BytesIO(episode["frames"][min(t, len(episode["frames"]) - 1)]))
    canvas = Image.new("RGB", (frame.width, frame.height + BAND), (16, 17, 19))
    canvas.paste(frame, (0, BAND))
    draw = ImageDraw.Draw(canvas)
    status = "SUCCESS" if info["success"].item() else "FAIL" if info["fail"].item() else "running"
    color = (60, 200, 90) if status == "SUCCESS" else RED if status == "FAIL" else (220, 220, 220)
    draw.text((8, 4), episode["title"], font=FONT, fill=(235, 235, 235))
    draw.text((8, 24), f"step {t:4d}/{len(record['infos']) - 1}", font=FONT, fill=(235, 235, 235))
    draw.text((140, 24), status, font=FONT, fill=color)
    onset = episode["meta"]["failure_onset_step"]
    draw.text((240, 24), f"failure onset {onset}" if 0 <= onset <= t else "", font=FONT, fill=RED)
    diagnostics = "  ".join(f"{key}={number(info[key])}" for key in OVERLAY[task])
    draw.text((8, 44), diagnostics, font=FONT, fill=(200, 220, 255))
    for x, y, name in ((4, BAND + 2, "base"), (4, BAND + CELL + 2, "wrist"), (CELL + 4, BAND + 2, "render")):
        draw.text((x, y), name, font=FONT, fill=(255, 255, 255))
    pauses = record["pause_active"]
    if t > 0 and t - 1 < len(pauses) and pauses[t - 1]:
        draw.text((CELL + 2 * CELL - 70, BAND + 2 * CELL - 60), "PAUSE", font=BIG_FONT, fill=YELLOW, anchor="mm")
    push_end = episode["meta"].get("push_end_step", -1)
    if push_end >= 0 and push_end <= t < push_end + 10:
        draw.rectangle((BORDER, BORDER, canvas.width - 1 - BORDER, canvas.height - 1 - BORDER), outline=YELLOW, width=BORDER // 2)
    if 0 <= onset <= t:
        draw.rectangle((0, 0, canvas.width - 1, canvas.height - 1), outline=RED, width=BORDER)
    return np.asarray(canvas)


def write_video(path, frames, fps):
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=7, macro_block_size=16) as writer:
        for frame in frames:
            writer.append_data(frame)


def stem(task, episode):
    meta, params = episode["meta"], episode["meta"]["params"]
    parts = [f"seed{meta['seed']}"]
    if task == "carry_stack_to_shelf":
        parts += [f"size{meta.get('top_cube_size', params['top_cube_size']):.3f}", f"mu{meta['top_cube_friction']:.3f}", f"speed{params['carry_speed_scale']}"]
    elif task == "load_and_move_plate":
        parts += [f"mu{meta['block_plate_friction']:.3f}"]
    elif task == "slide_puck_to_target":
        parts += [f"d{params['target_distance']}", f"noise{meta['push_angle_offset_deg'] + 0.0:+.0f}" if meta["push_angle_offset_deg"] else "noise0", f"speed{params['push_speed_scale']}"]
    elif task == "put_blocks_in_bin":
        parts += [f"N{meta['num_blocks']}"] + ([f"pause{meta['pause_fraction']}"] if meta["pause_fraction"] else [])
    else:
        parts += [f"disp{params['displacement'] if meta['cube_displaced'] else 0.0}", f"lead{params['displacement_lead_steps']}"]
    return "_".join(parts + ([meta["mode"]] if meta["mode"] else []))


class Generator:
    def __init__(self, task, args):
        self.task, self.args = task, args
        path = args.record_dir / FAILURE_TASKS[task] / "failure_suite.h5"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = h5py.File(path, "w")
        self.episodes, self.current, self.key = [], None, None
        self.rng = np.random.default_rng(args.seed)

    def env(self, **overrides):
        """The env for these constructor overrides; one env lives at a time (one GPU PhysX system per process)."""
        kwargs = {**self.args.overrides, **overrides}
        key = json.dumps(kwargs, sort_keys=True)
        if key != self.key:
            self.close()
            self.current = gym.make(FAILURE_TASKS[self.task], num_envs=self.args.num_envs, obs_mode="rgb",
                                    control_mode=CONTROL_MODE, sim_backend=self.args.sim_backend, **kwargs)
            self.key = key
            self.fps = self.current.unwrapped.control_freq
            self.max_episode_steps = self.current.unwrapped.config["episode"]["max_episode_steps"]
        return self.current

    def collect(self, env, count, keep, mode=None, solve=None, seeds=None, options=None, pauses=None, extra=None):
        """Run seeds (default: from --seed on) in batches until count records pass keep(record); return episodes."""
        n = env.unwrapped.num_envs
        seeds = list(seeds) if seeds is not None else list(range(self.args.seed, self.args.seed + self.args.max_attempts))
        solve = solve or (lambda planner, _: SOLVERS[self.task](planner, mode))
        kept = []
        for first in range(0, len(seeds), n):
            if len(kept) >= count:
                break
            chunk = seeds[first:first + n]
            capture = Capture(env)
            batch_options = {key: value[first:first + n] if isinstance(value, list) else value
                             for key, value in (options or {}).items()}
            batch_pauses = {row: pauses[first + row] for row in range(len(chunk))} if pauses else None
            records = run_batch(env, chunk, lambda planner, row: solve(planner, first + row), batch_options,
                                batch_pauses, on_step=capture)
            for row, record in enumerate(records):
                if keep(record) and len(kept) < count:
                    kept.append(self.episode(env, record, capture.frames[row], capture.obs[row], mode,
                                             (extra or (lambda i: {}))(first + row)))
        if len(kept) < count:
            print(f"WARNING {self.task} mode={mode}: kept {len(kept)}/{count} episodes")
        return kept

    def episode(self, env, record, frames, obs, mode, extra):
        base, final = env.unwrapped, record["final"]
        meta = dict(seed=record["seed"], mode=mode, params=base.params, instruction=base.instruction,
                    success=bool(final["success"]), fail=bool(final["fail"]),
                    failure_onset_step=failure_onset(self.task, record, mode), labels=record["labels"], **extra)
        for key in ("top_cube_friction", "top_cube_size", "shelf_height", "block_plate_friction", "push_end_step", "push_angle_offset_deg", "num_blocks", "cube_displaced"):
            if key in final:
                meta[key] = final[key].item()
        meta.setdefault("pause_fraction", 0.0)
        if meta["pause_fraction"]:
            meta["pause_steps"] = int(np.sum(record["pause_active"]))
        episode = dict(record=record, frames=frames, obs=obs, meta=meta, id=len(self.episodes))
        meta["episode_id"] = episode["id"]
        episode["title"] = f"{FAILURE_TASKS[self.task]}  {stem(self.task, episode)}"
        self.episodes.append(episode)
        write_episode(self.file, episode)
        return episode

    def generate(self):
        return getattr(self, self.task)()

    def carry_stack_to_shelf(self):
        args, modes = self.args, self.modes()
        env = self.env()
        demos = self.collect(env, max(args.num_success, args.num_failure if "replay" in modes else 0),
                             lambda r: r["final"]["success"])
        out = dict(success=demos[:args.num_success], failure=[], pairs=[])
        if "replay" in modes:
            mus = self.rng.uniform(*args.replay_friction_range, size=len(demos)).round(3).tolist()
            replays = self.collect(env, len(demos), lambda r: True, mode="replay", seeds=[d["meta"]["seed"] for d in demos],
                                   solve=lambda planner, i: replay(planner, demos[i]["record"]["actions"]),
                                   options={"top_cube_friction": mus},
                                   extra=lambda i: dict(source_episode_id=demos[i]["id"]))
            out["pairs"] = [(d, r, f"demo mu={d['meta']['top_cube_friction']:.2f}",
                             f"replay mu={r['meta']['top_cube_friction']:.3f}") for d, r in zip(demos, replays)][:args.num_failure]
        if "low_friction" in modes:
            out["failure"] = self.collect(self.env(friction_range=args.low_friction_range), args.num_failure,
                                          lambda r: r["final"]["fail"], mode="low_friction")
        return out

    def load_and_move_plate(self):
        args, modes = self.args, self.modes()
        env = self.env()
        demos = self.collect(env, max(args.num_success, args.num_failure if "replay" in modes else 0),
                             lambda r: r["final"]["success"])
        out = dict(success=demos[:args.num_success], failure=[], pairs=[])
        if "replay" in modes:
            mus = self.rng.uniform(*args.replay_friction_range, size=len(demos)).round(3).tolist()
            replays = self.collect(env, len(demos), lambda r: True, mode="replay", seeds=[d["meta"]["seed"] for d in demos],
                                   solve=lambda planner, i: replay(planner, demos[i]["record"]["actions"]),
                                   options={"block_plate_friction": mus},
                                   extra=lambda i: dict(source_episode_id=demos[i]["id"]))
            out["pairs"] = [(d, r, f"mu={d['meta']['block_plate_friction']:.2f}",
                             f"mu={r['meta']['block_plate_friction']:.3f}") for d, r in zip(demos, replays)][:args.num_failure]
            out["failure"] += [r for r in replays if r["meta"]["fail"]][:args.num_failure]
        if "low_friction" in modes:
            out["failure"] += self.collect(self.env(friction_range=args.low_friction_range),
                                           max(0, args.num_failure - len(out["failure"])),
                                           lambda r: r["final"]["fail"], mode="low_friction")
        return out

    def slide_puck_to_target(self):
        args = self.args
        out = dict(success=self.collect(self.env(), args.num_success, lambda r: r["final"]["success"]), failure=[], pairs=[])
        if "push_angle" in self.modes():
            env = self.env(push_angle_noise_deg=args.overrides.get("push_angle_noise_deg", args.push_angle_noise))
            out["failure"] = self.collect(env, args.num_failure, lambda r: r["final"]["fail"], mode="push_angle")
        return out

    def put_blocks_in_bin(self):
        args, env = self.args, self.env()
        low, high = env.unwrapped.min_blocks, env.unwrapped.max_blocks
        per_n = -(-args.num_success // (high - low + 1))
        success = []
        for n in range(low, high + 1):
            success += self.collect(env, per_n, lambda r: r["final"]["success"], options={"num_blocks": n})
        for i, fraction in enumerate(args.pause_fractions):
            source = success[i % len(success)]
            length = len(source["record"]["actions"])
            schedule = pause_schedule(length, fraction, np.random.default_rng([source["meta"]["seed"], int(fraction * 100)]))
            success += self.collect(env, 1, lambda r: r["final"]["success"], seeds=[source["meta"]["seed"]],
                                    pauses=[schedule], options={"num_blocks": source["meta"]["num_blocks"]},
                                    extra=lambda _: dict(pause_fraction=fraction, nominal_steps=length,
                                                         source_episode_id=source["id"]))
        failure = []
        for mode in self.modes():
            for i in range(args.num_failure):
                n = low + i % (high - low + 1)
                keep = lambda r, mode=mode: r["final"]["fail"] and (mode != "drop" or r["final"]["drop_step"] >= 0)
                failure += self.collect(env, 1, keep, mode=mode, options={"num_blocks": n},
                                        seeds=range(args.seed + 1000 * (1 + i), args.seed + 1000 * (1 + i) + args.max_attempts))
        return dict(success=success, failure=failure, pairs=[])

    def place_block_in_bowl(self):
        args = self.args
        env = self.env()
        off = self.collect(env, max(args.num_success, args.num_failure), lambda r: r["final"]["success"])
        lead = env.unwrapped.displacement_lead_steps
        on = []
        if "displace" in self.modes():
            on = self.collect(env, len(off), lambda r: True, mode="displace", seeds=[e["meta"]["seed"] for e in off],
                              solve=lambda planner, i: replay(planner, off[i]["record"]["actions"]),
                              options={"displace": True, "displace_step": [e["record"]["labels"]["close_action"] + 1 - lead for e in off]},
                              extra=lambda i: dict(source_episode_id=off[i]["id"]))
        return dict(success=off[:args.num_success], failure=[e for e in on if e["meta"]["fail"]][:args.num_failure],
                    pairs=[(a, b, "perturbation off", f"cube displaced {env.unwrapped.displacement} m")
                           for a, b in zip(off, on)][:args.num_failure])

    def modes(self):
        return MODES[self.task] if self.args.mode in (None, "all") else [self.args.mode]

    def close(self):
        if self.current is not None:
            self.current.close()
        self.current, self.key = None, None


def save(task, generator, groups, args):
    env_id = FAILURE_TASKS[task]
    name = env_id.removesuffix("-v1")
    fps = generator.fps
    video_dir = args.video_dir / name
    paths = []
    for group in ("success", "failure"):
        for episode in groups[group]:
            path = video_dir / group / f"{stem(task, episode)}.mp4"
            write_video(path, (annotate(task, episode, t) for t in range(len(episode["frames"]))), fps)
            episode["meta"].setdefault("videos", []).append(str(path))
            paths.append(path)
    for a, b, label_a, label_b in groups["pairs"]:
        length = max(len(a["frames"]), len(b["frames"]))

        def pair_frames():
            for t in range(length):
                left, right = annotate(task, a, t), annotate(task, b, t)
                frame = np.concatenate([left, np.full((left.shape[0], 16, 3), 255, np.uint8), right], axis=1)
                canvas = Image.fromarray(frame)
                draw = ImageDraw.Draw(canvas)
                draw.text((3 * CELL - 10, 24), label_a, font=FONT, fill=YELLOW, anchor="ra")
                draw.text((frame.shape[1] - 10, 24), label_b, font=FONT, fill=YELLOW, anchor="ra")
                yield np.asarray(canvas)

        path = video_dir / "pairs" / f"{stem(task, b)}_pair.mp4"
        write_video(path, pair_frames(), fps)
        for episode in (a, b):
            episode["meta"].setdefault("videos", []).append(str(path))
        paths.append(path)

    # Montage of every saved episode, half size, each holding its last frame.
    episodes = generator.episodes
    columns = int(np.ceil(np.sqrt(len(episodes))))
    rows = int(np.ceil(len(episodes) / columns))
    length = max(len(e["frames"]) for e in episodes)

    def montage():
        for t in range(length):
            grid = np.zeros((rows * (2 * CELL + BAND) // 2, columns * 3 * CELL // 2, 3), dtype=np.uint8)
            for k, episode in enumerate(episodes):
                tile = Image.fromarray(annotate(task, episode, t)).resize((3 * CELL // 2, (2 * CELL + BAND) // 2))
                r, c = divmod(k, columns)
                grid[r * tile.height:(r + 1) * tile.height, c * tile.width:(c + 1) * tile.width] = np.asarray(tile)
            yield grid

    path = video_dir / "montage.mp4"
    write_video(path, montage(), fps)
    paths.append(path)
    write_metadata(task, generator, args)
    return paths


def write_episode(file, episode):
    """RecordEpisode-style traj_<id>/{obs, actions, success} plus diagnostics/<key> and pause_active; the raw
    observations are dropped from memory once written."""
    record = episode["record"]
    group = file.create_group(f"traj_{episode['id']}", track_order=True)
    for key in episode["obs"][0]:
        data = np.stack([step[key] for step in episode["obs"]])
        chunks = (min(16, len(data)), *data.shape[1:]) if key.endswith("/rgb") else True
        group.create_dataset(f"obs/{key}", data=data, compression="gzip", compression_opts=5, chunks=chunks)
    group.create_dataset("actions", data=np.stack(record["actions"]))
    group.create_dataset("success", data=np.array([bool(i["success"]) for i in record["infos"][1:]]))
    group.create_dataset("pause_active", data=np.array(record["pause_active"], dtype=bool))
    for key, value in record["infos"][0].items():
        if torch.is_tensor(value):
            group.create_dataset(f"diagnostics/{key}", data=torch.cat([i[key] for i in record["infos"]]).numpy())
    file.flush()
    episode["obs"] = None


def write_metadata(task, generator, args):
    """The .json next to the .h5: env info and per-episode metadata (seed, parameters, mode, failure_onset_step and
    timing labels, video paths)."""
    path = generator.file.filename
    generator.file.close()
    episodes = [{**e["meta"], "episode_seed": e["meta"]["seed"], "control_mode": CONTROL_MODE,
                 "elapsed_steps": len(e["record"]["actions"]), "prompt": e["meta"]["instruction"],
                 **({"fault": e["meta"]["mode"]} if e["meta"]["mode"] and not e["meta"]["success"] else {})}
                for e in generator.episodes]
    info = dict(env_info=dict(env_id=FAILURE_TASKS[task], max_episode_steps=generator.max_episode_steps,
                              env_kwargs=dict(obs_mode="rgb", control_mode=CONTROL_MODE, sim_backend=args.sim_backend,
                                              **args.overrides)),
                source_type="motionplanning", source_desc=f"Scripted Cartesian waypoints in {CONTROL_MODE}",
                episodes=episodes)
    Path(path).with_suffix(".json").write_text(json.dumps(info, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"wrote {len(episodes)} episodes to {path}")
    if args.export:
        print(f"exported {export_dataset(Path(path), generator.fps, args.export_config)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--task", default="all", help=f"one of {sorted(FAILURE_TASKS)}, their env ids, or all")
    parser.add_argument("--num-success", type=int, default=5)
    parser.add_argument("--num-failure", type=int, default=5)
    parser.add_argument("--mode", default="all", help="perturbation mode: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in MODES.items()))
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="env constructor kwarg, e.g. top_cube_size=0.04")
    parser.add_argument("--seed", type=int, default=0, help="first episode seed")
    parser.add_argument("--max-attempts", type=int, default=200)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--sim-backend", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--low-friction-range", type=float, nargs=2, default=(0.0, 0.03))
    parser.add_argument("--replay-friction-range", type=float, nargs=2, default=(0.0, 0.05))
    parser.add_argument("--push-angle-noise", type=float, default=15.0)
    parser.add_argument("--pause-fractions", type=float, nargs="+", default=(0.25, 0.5, 1.0))
    parser.add_argument("--video-dir", type=Path, default=Path("videos"))
    parser.add_argument("--record-dir", type=Path, default=Path("demos"))
    parser.add_argument("--export", action="store_true", help="also export the trajectories like make demos (config/data.yaml real_export)")
    args = parser.parse_args()
    args.overrides = {key: yaml.safe_load(value) for key, value in (item.split("=", 1) for item in args.set)}
    if args.sim_backend == "cpu":
        args.num_envs = 1
    by_id = {env_id: key for key, env_id in FAILURE_TASKS.items()}
    tasks = list(FAILURE_TASKS) if args.task == "all" else [by_id.get(args.task, args.task)]
    from env.fr3_table_env import DATA_CONFIG
    args.export_config = DATA_CONFIG["real_export"]
    for task in tasks:
        if task not in FAILURE_TASKS:
            parser.error(f"unknown task {task}")
        if args.mode not in ("all", None) and args.mode not in MODES[task]:
            parser.error(f"{task} modes: {MODES[task]}")
        generator = Generator(task, args)
        groups = generator.generate()
        for path in save(task, generator, groups, args):
            print(path)
        generator.close()


if __name__ == "__main__":
    main()
