"""DragCubeToZone for the FR3: drag a cube with the closed gripper into a flat colored zone."""

from typing import Any

import numpy as np
import sapien
import torch

from env.fr3_table_env import CONFIG as ENV_CONFIG, FRONT_TABLE_TOP_Z, FR3TaskEnv, load_task_config, rgba
from mani_skill.utils.building import actors
from mani_skill.utils.geometry import rotation_conversions
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose

CONFIG = load_task_config(__file__)


@register_env("DragCubeToZoneFR3-v1", max_episode_steps=CONFIG["episode"]["max_episode_steps"])
class DragCubeToZoneFR3Env(FR3TaskEnv):
    """Leave the whole cube footprint flat, static, and ungrasped inside the zone."""

    config = CONFIG
    failure_keys = ("never_contacted", "stopped_short", "overshoot", "tipped", "timeout")

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        objects = self.config["objects"]
        self.cube_half_size = objects["cube_half_size"]
        self.zone_half_size = objects["zone_half_size"]
        self.zone_center = torch.tensor(objects["zone_center_xy"], device=self.device).repeat(self.num_envs, 1)
        self.cube = actors.build_cube(
            self.scene,
            half_size=self.cube_half_size,
            color=rgba(objects["cube_color"]),
            name="cube",
            initial_pose=sapien.Pose(p=[-0.08, 0.45, 0.1]),
        )
        builder = self.scene.create_actor_builder()
        builder.add_box_visual(
            half_size=[self.zone_half_size, self.zone_half_size, 5e-4],
            material=sapien.render.RenderMaterial(base_color=rgba(objects["zone_color"])),
        )
        builder.initial_pose = sapien.Pose(p=[*objects["zone_center_xy"], FRONT_TABLE_TOP_Z + 1e-3])
        self.zone = builder.build_kinematic(name="zone")
        self.task_objects = ((self.cube, np.sqrt(2) * self.cube_half_size),)
        self.zone_targets = ((self.cube, self.zone_center),)
        self.ever_contacted = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.ever_tipped = torch.zeros_like(self.ever_contacted)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        self.ever_contacted[env_idx] = False
        self.ever_tipped[env_idx] = False
        with torch.device(self.device):
            b = len(env_idx)
            rand = self.config["randomization"]
            zone_jitter = rand["zone_center_jitter_xy"]
            zone_offset = self._uniform(env_idx, [-v for v in zone_jitter], zone_jitter, (2,)).to(self.device)
            zone = torch.tensor(self.config["objects"]["zone_center_xy"], device=self.device) + zone_offset
            self.zone_center[env_idx] = zone
            zone_xyz = torch.full((b, 3), FRONT_TABLE_TOP_Z + 1e-3)
            zone_xyz[:, :2] = zone
            self.zone.set_pose(Pose.create_from_pq(p=zone_xyz))
            yaw = np.deg2rad(rand["yaw_half_range_degrees"])
            q = self._yaw_quaternions(env_idx, yaw)
            clearance = self.zone_half_size + np.sqrt(2) * self.cube_half_size + rand["min_zone_gap"]
            table = ENV_CONFIG["tables"]["front"]
            edge_clearance = rand["table_edge_margin"] + np.sqrt(2) * self.cube_half_size
            table_center = table["position"][:2]
            table_half = table["top_half_size"][:2]
            low = torch.tensor([table_center[axis] - table_half[axis] + edge_clearance for axis in range(2)], device="cpu")
            high = torch.tensor([table_center[axis] + table_half[axis] - edge_clearance for axis in range(2)], device="cpu")
            if torch.any(low >= high):
                raise ValueError("table_edge_margin leaves no room on the front table")
            zone_cpu = zone.cpu()
            xy = self._sample_workspace_xy(
                env_idx,
                valid=lambda xy, idx: ((xy >= low) & (xy <= high)).all(dim=1) &
                ((xy - zone_cpu[idx]).abs().amax(dim=1) >= clearance),
                enforce_reachability="minimum",
            )
            xyz = torch.full((b, 3), FRONT_TABLE_TOP_Z + self.cube_half_size)
            xyz[:, :2] = xy
            self.cube.set_pose(Pose.create_from_pq(p=xyz, q=q))
        self._place_distractors(env_idx)

    def _task_state(self):
        tol = self.config["success"]
        h = self.cube_half_size
        pos = self.cube.pose.p
        rot = rotation_conversions.quaternion_to_matrix(self.cube.pose.q)
        extent = h * rot[:, :2, :].abs().sum(dim=2)
        offset = (pos[:, :2] - self.zone_center).abs()
        is_in_zone = (offset + extent <= self.zone_half_size).all(dim=1)
        tilt = torch.arccos(torch.clamp(rot[:, 2, :].abs().amax(dim=1), max=1.0))
        is_flat = (tilt <= np.deg2rad(tol["angle_tolerance_degrees"])) & (
            torch.abs(pos[:, 2] - FRONT_TABLE_TOP_Z - h) <= tol["height_tolerance"]
        )
        contact = torch.maximum(
            self.agent.finger_contact_force(self.cube),
            torch.linalg.norm(self.scene.get_pairwise_contact_forces(self.agent.hand, self.cube), axis=1),
        )
        is_grasped = self.agent.is_grasping(self.cube)
        is_static = self.is_static(
            self.cube, lin_thresh=tol["linear_velocity"], ang_thresh=tol["angular_velocity"]
        )
        return dict(
            is_grasped=is_grasped,
            is_static=is_static,
            is_contacted=contact >= tol["contact_force"],
            is_in_zone=is_in_zone,
            is_flat=is_flat,
            cube_to_zone_dist=torch.linalg.norm(pos[:, :2] - self.zone_center, axis=1),
            cube_tilt=tilt,
            off_table=pos[:, 2] < FRONT_TABLE_TOP_Z,
            reached_goal=is_in_zone,
            hold_ok=is_in_zone & is_flat & is_static & ~is_grasped,
        )

    def _after_control_step(self):
        super()._after_control_step()
        state = self._task_state()
        self.ever_contacted |= state["is_contacted"]
        self.ever_tipped |= ~state["is_flat"]

    def _failures(self, state, success, timeout):
        was_in_zone = self.reached_goal
        return dict(
            never_contacted=~self.ever_contacted,
            stopped_short=self.ever_contacted & ~was_in_zone & timeout,
            overshoot=was_in_zone & ~state["is_in_zone"] & state["is_static"],
            tipped=self.ever_tipped & ~success,
        )

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            zone = torch.zeros_like(self.cube.pose.p)
            zone[:, :2] = self.zone_center
            zone[:, 2] = FRONT_TABLE_TOP_Z
            obs.update(
                cube_pose=self.cube.pose.raw_pose,
                zone_pos=zone,
                tcp_to_cube_pos=self.cube.pose.p - self.agent.tcp.pose.p,
                cube_to_zone_pos=zone - self.cube.pose.p,
            )
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        tcp_to_cube = torch.linalg.norm(self.cube.pose.p - self.agent.tcp.pose.p, axis=1)
        reward = 1 - torch.tanh(5 * tcp_to_cube)
        reward += 2 * (1 - torch.tanh(5 * info["cube_to_zone_dist"]))
        reward[info["is_in_zone"]] = 3 + info["is_flat"][info["is_in_zone"]].float()
        reward[info["success"]] = 5
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 5
