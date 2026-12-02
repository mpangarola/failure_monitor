"""DragTwoCubesToZones for the FR3: drag cube A into zone A, then cube B into zone B, with the closed gripper."""

from typing import Any

import numpy as np
import sapien
import torch

from env.fr3_table_env import FRONT_TABLE_TOP_Z, FR3TaskEnv, load_task_config, rgba
from mani_skill.utils.building import actors
from mani_skill.utils.geometry import rotation_conversions
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose

CONFIG = load_task_config(__file__)


def segment_distance(xy, start, end):
    """Distance from points xy to the segments start-end, all (n, 2)."""
    segment = end - start
    t = torch.clamp(((xy - start) * segment).sum(1) / (segment * segment).sum(1).clamp(min=1e-9), 0, 1)
    return torch.linalg.norm(xy - (start + t[:, None] * segment), axis=1)


@register_env("DragTwoCubesToZonesFR3-v1", max_episode_steps=CONFIG["episode"]["max_episode_steps"])
class DragTwoCubesToZonesFR3Env(FR3TaskEnv):
    """Subgoals: cube A in zone A, cube B in zone B; success once both are flat, static, ungrasped, and held."""

    config = CONFIG
    failure_keys = ("never_contacted", "stopped_short", "overshoot", "tipped", "disturbed", "swapped", "timeout")

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        objects = self.config["objects"]
        self.cube_half_size = objects["cube_half_size"]
        self.zone_half_size = objects["zone_half_size"]
        self.cubes = []
        self.zone_centers = []
        for i, name in enumerate("ab"):
            self.cubes.append(actors.build_cube(
                self.scene,
                half_size=self.cube_half_size,
                color=rgba(objects[f"cube_{name}_color"]),
                name=f"cube_{name}",
                initial_pose=sapien.Pose(p=[-0.1 * (i + 1), 0.45, 0.1]),
            ))
            center = objects[f"zone_{name}_center_xy"]
            self.zone_centers.append(torch.tensor(center, device=self.device))
            builder = self.scene.create_actor_builder()
            builder.add_box_visual(
                half_size=[self.zone_half_size, self.zone_half_size, 5e-4],
                material=sapien.render.RenderMaterial(base_color=rgba(objects[f"zone_{name}_color"])),
            )
            builder.initial_pose = sapien.Pose(p=[*center, FRONT_TABLE_TOP_Z + 1e-3])
            builder.build_kinematic(name=f"zone_{name}")
        self.cube_a, self.cube_b = self.cubes
        radius = np.sqrt(2) * self.cube_half_size
        self.task_objects = tuple((cube, radius) for cube in self.cubes)
        self.zone_targets = tuple(zip(self.cubes, self.zone_centers))
        flags = lambda: torch.zeros((self.num_envs, 2), dtype=torch.bool, device=self.device)
        self.ever_contacted = flags()
        self.subgoal_in_zone = flags()
        self.left_zone_pushed = flags()
        self.left_zone_knocked = flags()
        self.ever_tipped = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.last_touched = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        for flag in (self.ever_contacted, self.subgoal_in_zone, self.left_zone_pushed, self.left_zone_knocked, self.ever_tipped):
            flag[env_idx] = False
        self.last_touched[env_idx] = -1
        with torch.device(self.device):
            b = len(env_idx)
            rand = self.config["randomization"]
            h = self.cube_half_size
            zone_a, zone_b = (center.cpu().expand(b, 2) for center in self.zone_centers)
            clearance = self.zone_half_size + np.sqrt(2) * h + rand["min_zone_gap"]
            clear_of_zones = lambda xy, idx: (
                ((xy - zone_a[idx]).abs().amax(dim=1) >= clearance)
                & ((xy - zone_b[idx]).abs().amax(dim=1) >= clearance)
            )

            def approach(xy, zone):
                direction = zone - xy
                return xy - direction / torch.linalg.norm(direction, axis=1, keepdim=True) * (h + 0.06)

            xy_a = self._sample_workspace_xy(
                env_idx, valid=clear_of_zones, enforce_reachability="minimum"
            )
            start_a = approach(xy_a, zone_a)

            def valid_b(xy, idx):
                path_b = segment_distance(zone_a[idx], approach(xy, zone_b[idx]), zone_b[idx])
                return (
                    clear_of_zones(xy, idx)
                    & (segment_distance(xy, start_a[idx], zone_a[idx]) >= rand["push_path_clearance"])
                    & (torch.linalg.norm(xy - xy_a[idx], axis=1) >= rand["min_cube_distance"])
                    & (path_b >= self.zone_half_size + rand["push_path_clearance"])
                )

            xy_b = self._sample_workspace_xy(
                env_idx, valid=valid_b, enforce_reachability="minimum"
            )
            yaw = np.deg2rad(rand["yaw_half_range_degrees"])
            for cube, xy in zip(self.cubes, (xy_a, xy_b)):
                xyz = torch.full((b, 3), FRONT_TABLE_TOP_Z + h)
                xyz[:, :2] = xy
                q = self._yaw_quaternions(env_idx, yaw)
                cube.set_pose(Pose.create_from_pq(p=xyz, q=q))
        self._place_distractors(env_idx)

    def _cube_state(self, cube, zone, other_zone):
        tol = self.config["success"]
        h = self.cube_half_size
        pos = cube.pose.p
        rot = rotation_conversions.quaternion_to_matrix(cube.pose.q)
        extent = h * rot[:, :2, :].abs().sum(dim=2)
        inside = lambda center: ((pos[:, :2] - center).abs() + extent <= self.zone_half_size).all(dim=1)
        tilt = torch.arccos(torch.clamp(rot[:, 2, :].abs().amax(dim=1), max=1.0))
        contact = torch.maximum(
            self.agent.finger_contact_force(cube),
            torch.linalg.norm(self.scene.get_pairwise_contact_forces(self.agent.hand, cube), axis=1),
        )
        return dict(
            in_zone=inside(zone),
            in_other_zone=inside(other_zone),
            flat=(tilt <= np.deg2rad(tol["angle_tolerance_degrees"]))
            & (torch.abs(pos[:, 2] - FRONT_TABLE_TOP_Z - h) <= tol["height_tolerance"]),
            static=self.is_static(cube, lin_thresh=tol["linear_velocity"], ang_thresh=tol["angular_velocity"]),
            grasped=self.agent.is_grasping(cube),
            contacted=contact >= tol["contact_force"],
            zone_dist=torch.linalg.norm(pos[:, :2] - zone, axis=1),
            tilt=tilt,
            off_table=pos[:, 2] < FRONT_TABLE_TOP_Z,
        )

    def _task_state(self):
        a = self._cube_state(self.cube_a, *self.zone_centers)
        b = self._cube_state(self.cube_b, *reversed(self.zone_centers))
        both = lambda key: a[key] & b[key]
        in_zone = both("in_zone")
        return dict(
            is_grasped=a["grasped"] | b["grasped"],
            is_static=both("static"),
            is_contacted=a["contacted"] | b["contacted"],
            is_in_zone=in_zone,
            is_flat=both("flat"),
            per_cube={key: torch.stack([a[key], b[key]], dim=1) for key in a},
            is_cube_a_in_zone=a["in_zone"],
            is_cube_b_in_zone=b["in_zone"],
            cube_a_to_zone_dist=a["zone_dist"],
            cube_b_to_zone_dist=b["zone_dist"],
            cube_a_tilt=a["tilt"],
            cube_b_tilt=b["tilt"],
            off_table=a["off_table"] | b["off_table"],
            reached_goal=in_zone,
            hold_ok=in_zone & both("flat") & both("static") & ~a["grasped"] & ~b["grasped"],
        )

    def _after_control_step(self):
        super()._after_control_step()
        state = self._task_state()
        cube = state["per_cube"]
        self.ever_contacted |= cube["contacted"]
        self.ever_tipped |= ~state["is_flat"]
        touched = torch.where(cube["contacted"][:, 1], 1, self.last_touched)
        self.last_touched = torch.where(cube["contacted"][:, 0], 0, touched)
        self.subgoal_in_zone |= cube["in_zone"] & cube["flat"]
        left = self.subgoal_in_zone & ~cube["in_zone"]
        pushed = self.last_touched[:, None] == torch.arange(2, device=self.device)
        self.left_zone_pushed |= left & pushed
        self.left_zone_knocked |= left & ~pushed

    def evaluate(self):
        info = super().evaluate()
        info.pop("per_cube")
        return info

    def _failures(self, state, success, timeout):
        cube = state["per_cube"]
        out = ~cube["in_zone"] & cube["static"]
        return dict(
            stage=self.subgoal_in_zone.sum(dim=1),
            subgoal_cube_a_in_zone=self.subgoal_in_zone[:, 0].clone(),
            subgoal_cube_b_in_zone=self.subgoal_in_zone[:, 1].clone(),
            never_contacted=~self.ever_contacted.all(dim=1),
            stopped_short=(self.ever_contacted & ~self.subgoal_in_zone).any(dim=1) & timeout,
            overshoot=(self.left_zone_pushed & out).any(dim=1),
            disturbed=(self.left_zone_knocked & out).any(dim=1),
            tipped=self.ever_tipped & ~success,
            swapped=(cube["in_other_zone"] & cube["static"]).any(dim=1),
        )

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            tcp = self.agent.tcp.pose.p
            for name, cube, center in zip("ab", self.cubes, self.zone_centers):
                zone = torch.zeros_like(cube.pose.p)
                zone[:, :2] = center
                zone[:, 2] = FRONT_TABLE_TOP_Z
                obs.update({
                    f"cube_{name}_pose": cube.pose.raw_pose,
                    f"zone_{name}_pos": zone,
                    f"tcp_to_cube_{name}_pos": cube.pose.p - tcp,
                    f"cube_{name}_to_zone_pos": zone - cube.pose.p,
                })
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        tcp = self.agent.tcp.pose.p
        reach = lambda cube: 1 - torch.tanh(5 * torch.linalg.norm(cube.pose.p - tcp, axis=1))
        reward = reach(self.cube_a) + 1 - torch.tanh(5 * info["cube_a_to_zone_dist"])
        a_done = info["subgoal_cube_a_in_zone"] & info["is_cube_a_in_zone"]
        second = 2 + reach(self.cube_b) + 1 - torch.tanh(5 * info["cube_b_to_zone_dist"])
        reward[a_done] = second[a_done]
        reward[info["is_in_zone"]] = 4 + info["is_flat"][info["is_in_zone"]].float()
        reward[info["success"]] = 6
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 6
