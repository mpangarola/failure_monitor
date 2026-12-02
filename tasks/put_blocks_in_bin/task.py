"""PutBlocksInBin: put every cube on the table into an open-top bin; the number of cubes varies per episode."""

import numpy as np
import sapien
import torch

from env.fr3_table_env import CONFIG as ENV_CONFIG, FRONT_TABLE_TOP_Z, load_task_config, rgba
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from tasks.failure_env import PALETTE, FailureTaskEnv, build_box_group, on_table

CONFIG = load_task_config(__file__)


@register_env("PutBlocksInBin-v1", max_episode_steps=CONFIG["episode"]["max_episode_steps"])
class PutBlocksInBinFR3Env(FailureTaskEnv):
    """Put all active cubes into the bin; max_blocks cubes are built and the unused ones are parked out of view.

    Constructor kwargs:
        min_blocks, max_blocks: the cube count N is uniform in [min_blocks, max_blocks] per episode (default 1-4,
            at most len(PALETTE)); reset(options={"num_blocks": n}) overrides it. One cube per PALETTE color is
            built; each episode uses N colors drawn at random, the others are parked.
        spawn_distance_range: (low, high) distance of each cube center from the bin center (default 0.16-0.36 m).

    Fail is a timeout without success or an active cube off the table. failure_onset_step is drop_step, the first
    step of the first release (held drop_debounce_steps, then free as long) of a cube outside the bin footprint, if
    that happened, else the first step of the final stretch in which the arm
    holds still (tcp speed below still_speed), else the timeout step.
    """

    config = CONFIG
    PARAMS = dict(min_blocks=1, max_blocks=4, spawn_distance_range=(0.16, 0.36))

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        if not 1 <= self.min_blocks <= self.max_blocks <= len(PALETTE):
            raise ValueError(f"need 1 <= min_blocks <= max_blocks <= {len(PALETTE)}")
        objects = self.config["objects"]
        h = self.cube_half_size = objects["cube_half_size"]
        self.cubes = [
            actors.build_cube(self.scene, half_size=h, color=rgba(PALETTE[i]), name=f"cube_{i}",
                              initial_pose=sapien.Pose(p=[*self._parked_xy(i), ENV_CONFIG["ground"]["altitude"] + h]))
            for i in range(len(PALETTE))
        ]
        inner, wall = objects["bin_inner_half_size"], objects["bin_wall_thickness"]
        height, floor = objects["bin_wall_height"], objects["bin_floor_thickness"]
        outer = inner + wall
        boxes = [([outer, outer, floor / 2], [0.0, 0.0, floor / 2])]
        for sign in (-1, 1):
            boxes.append(([wall / 2, outer, height / 2], [sign * (inner + wall / 2), 0.0, floor + height / 2]))
            boxes.append(([inner, wall / 2, height / 2], [0.0, sign * (inner + wall / 2), floor + height / 2]))
        self.bin = build_box_group(self.scene, boxes, objects["bin_color"], "bin")
        self.bin_inner_half_size = inner
        self.task_objects = (*((cube, np.sqrt(2) * h) for cube in self.cubes), (self.bin, np.sqrt(2) * outer))
        self.bin_outer_half_size = outer
        self.bin_floor_z = FRONT_TABLE_TOP_Z + floor
        self.bin_rim_z = self.bin_floor_z + height
        self.bin_xy = torch.zeros((self.num_envs, 2), device=self.device)
        self.active = torch.zeros((self.num_envs, len(self.cubes)), dtype=torch.bool, device=self.device)
        self.held_steps = torch.zeros(self.active.shape, dtype=torch.int32, device=self.device)
        self.free_steps = torch.zeros_like(self.held_steps)
        self.drop_step = torch.full((self.num_envs,), -1, dtype=torch.int32, device=self.device)
        self.still_since = torch.full_like(self.drop_step, -1)
        self.last_tcp = torch.zeros((self.num_envs, 3), device=self.device)

    def _parked_xy(self, i):
        x, y = self.config["objects"]["parked_xy"]
        return [x - 0.1 * i, y]

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        rand = self.config["randomization"]
        b = len(env_idx)
        self.held_steps[env_idx] = 0
        self.free_steps[env_idx] = 0
        self.drop_step[env_idx] = -1
        self.still_since[env_idx] = -1
        self.last_tcp[env_idx] = self.agent.tcp.pose.p[env_idx]
        counts = self._option(options, "num_blocks", env_idx)
        bin_xy = self._sample_workspace_xy(env_idx, valid=lambda xy, _: self._table_clear(xy, self.bin_outer_half_size) & (
            (torch.linalg.norm(xy, axis=1) >= rand["bin_radius"][0]) & (torch.linalg.norm(xy, axis=1) <= rand["bin_radius"][1])))
        cube_extent = np.sqrt(2) * self.cube_half_size
        xy = np.zeros((b, len(self.cubes), 2))
        active = torch.zeros((b, len(self.cubes)), dtype=torch.bool)
        for row, index in enumerate(env_idx.tolist()):
            rng = self._batched_episode_rng[index]
            # Block count cycles with the episode seed, so consecutive seeds cover every count equally.
            span = self.max_blocks - self.min_blocks + 1
            n = counts[row] if counts[row] is not None else self.min_blocks + int(self._episode_seed[index]) % span
            colors = rng.choice(len(self.cubes), n, replace=False)
            active[row, colors] = True
            center = bin_xy[row].numpy()
            for j, i in enumerate(colors):
                for _ in range(10000):
                    angle = rng.uniform(-np.pi, np.pi)
                    p = center + rng.uniform(*self.spawn_distance_range) * np.array([np.cos(angle), np.sin(angle)])
                    reach = np.linalg.norm(p)
                    if bool(self._table_clear(p[None], cube_extent)[0]) and rand["min_radius"] <= reach <= rand["max_radius"] and (
                        j == 0 or np.linalg.norm(xy[row, colors[:j]] - p, axis=1).min() >= rand["min_cube_spacing"]
                    ) and (np.abs(p - center) >= self.bin_outer_half_size + rand["bin_clearance"]).any():
                        xy[row, i] = p
                        break
                else:
                    raise RuntimeError("could not place the cubes; widen spawn_distance_range or lower max_blocks")
        self.bin_xy[env_idx] = bin_xy.to(self.device)
        self.active[env_idx] = active.to(self.device)
        yaw = np.deg2rad(rand["yaw_half_range_degrees"])
        with torch.device(self.device):
            bin_p = torch.full((b, 3), FRONT_TABLE_TOP_Z)
            bin_p[:, :2] = bin_xy
            self.bin.set_pose(Pose.create_from_pq(p=bin_p))
            for i, cube in enumerate(self.cubes):
                q = self._yaw_quaternions(env_idx, yaw)
                p = torch.full((b, 3), FRONT_TABLE_TOP_Z + self.cube_half_size)
                p[:, :2] = torch.from_numpy(xy[:, i]).float()
                parked = torch.tensor([*self._parked_xy(i), ENV_CONFIG["ground"]["altitude"] + self.cube_half_size])
                p = torch.where(active[:, i : i + 1].to(self.device), p, parked)
                cube.set_pose(Pose.create_from_pq(p=p, q=q))
                cube.set_linear_velocity(torch.zeros((b, 3)))
                cube.set_angular_velocity(torch.zeros((b, 3)))
        self._place_distractors(env_idx)

    def _measure(self):
        tol = self.config["success"]
        h = self.cube_half_size
        positions = torch.stack([cube.pose.p for cube in self.cubes], dim=1)
        local = positions[..., :2] - self.bin_xy[:, None]
        in_bin = (local.abs() <= self.bin_inner_half_size - tol["inside_margin"]).all(-1) & (
            positions[..., 2] <= self.bin_rim_z) & self.active
        grasped = torch.stack([self.agent.is_grasping(cube) for cube in self.cubes], dim=1) & self.active
        static = torch.stack([self.is_static(cube, tol["linear_velocity"], tol["angular_velocity"]) for cube in self.cubes], dim=1)
        off = (positions[..., 2] < FRONT_TABLE_TOP_Z + h - 0.01) | ~on_table(positions[..., :2])
        tcp = self.agent.tcp.pose.p
        remaining = self.active & ~in_bin
        distance = torch.linalg.norm(positions[..., :2] - tcp[:, None, :2], axis=-1).masked_fill(~remaining, torch.inf)
        nearest = torch.where(remaining.any(1), distance.argmin(1), -1)
        num_blocks = self.active.sum(1)
        num_in_bin = in_bin.sum(1)
        return dict(
            num_blocks=num_blocks,
            num_in_bin=num_in_bin,
            blocks_remaining=num_blocks - num_in_bin,
            current_target_block=torch.where(grasped.any(1), grasped.int().argmax(1), nearest),
            is_grasped=grasped.any(1),
            is_static=(static | ~self.active).all(1),
            cube_off_table=(off & self.active).any(1),
            tcp_speed=torch.linalg.norm(tcp - self.last_tcp, axis=1) * self.control_freq,
            in_bin=in_bin,
            grasped=grasped,
            drop_step=self.drop_step.clone(),
        )

    def _track(self, state, step):
        positions = torch.stack([cube.pose.p[:, :2] for cube in self.cubes], dim=1)
        outside = ((positions - self.bin_xy[:, None]).abs() > self.bin_inner_half_size).any(-1)
        debounce = self.config["physics"]["drop_debounce_steps"]
        grasped = state["grasped"]
        self.free_steps = torch.where(grasped, 0, torch.where(self.held_steps >= debounce, self.free_steps + 1, 0))
        dropped = ((self.free_steps == debounce) & outside).any(1) & (self.drop_step < 0)
        self.drop_step = torch.where(dropped, step - debounce + 1, self.drop_step)
        self.held_steps = torch.where(grasped, self.held_steps + 1, torch.where(self.free_steps >= debounce, 0, self.held_steps))
        still = state["tcp_speed"] < self.config["physics"]["still_speed"]
        self.still_since = torch.where(still, torch.where(self.still_since >= 0, self.still_since, step), -1)
        self.last_tcp = self.agent.tcp.pose.p.clone()

    def _outcome(self, state, step):
        ready = (state["blocks_remaining"] == 0) & ~state["is_grasped"] & state["is_static"]
        timeout = step >= self.config["episode"]["max_episode_steps"]
        fail = state["cube_off_table"] | (timeout & ~ready)
        onset = torch.where(self.drop_step >= 0, self.drop_step, torch.where(self.still_since >= 0, self.still_since, step))
        return ready, fail, onset
