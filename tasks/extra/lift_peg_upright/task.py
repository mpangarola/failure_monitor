"""LiftPegUpright for the FR3: grasp a lying peg and hold it vertical above the table."""

from typing import Any

import numpy as np
import sapien
import torch

from env.fr3_table_env import FRONT_TABLE_TOP_Z, FR3TaskEnv, load_task_config
from mani_skill.utils.building import actors
from mani_skill.utils.geometry import rotation_conversions
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose

CONFIG = load_task_config(__file__)


@register_env("LiftPegUprightFR3-v1", max_episode_steps=CONFIG["episode"]["max_episode_steps"])
class LiftPegUprightFR3Env(FR3TaskEnv):
    """Hold the peg's long axis vertical, lifted, static, and grasped for the hold duration."""

    config = CONFIG
    failure_keys = ("dropped", "rotation_failure", "unstable_hold", "never_grasped", "timeout")

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        objects = self.config["objects"]
        self.peg_half_length = objects["peg_half_length"]
        self.peg_half_width = objects["peg_half_width"]
        self.peg = actors.build_twocolor_peg(
            self.scene,
            length=self.peg_half_length,
            width=self.peg_half_width,
            color_1=np.array([176, 14, 14, 255]) / 255,
            color_2=np.array([12, 42, 160, 255]) / 255,
            name="peg",
            body_type="dynamic",
            initial_pose=sapien.Pose(p=[0.0, 0.45, 0.1]),
        )
        self.task_objects = ((self.peg, self.peg_half_length),)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        with torch.device(self.device):
            b = len(env_idx)
            rand = self.config["randomization"]
            xyz = torch.full((b, 3), FRONT_TABLE_TOP_Z + self.peg_half_width)
            xyz[:, :2] = self._sample_workspace_xy(env_idx)
            yaw = np.deg2rad(rand["yaw_half_range_degrees"])
            radial = torch.atan2(xyz[:, 1], xyz[:, 0])
            angle = radial + self._uniform(env_idx, -yaw, yaw).to(self.device)
            q = torch.zeros((b, 4))
            q[:, 0] = torch.cos(angle / 2)
            q[:, 3] = torch.sin(angle / 2)
            self.peg.set_pose(Pose.create_from_pq(p=xyz, q=q))
        self._place_distractors(env_idx)

    def _task_state(self):
        tol = self.config["success"]
        rot = rotation_conversions.quaternion_to_matrix(self.peg.pose.q)
        tilt = torch.arccos(torch.clamp(rot[:, 2, 0].abs(), max=1.0))
        half_extent_z = (
            self.peg_half_length * rot[:, 2, 0].abs()
            + self.peg_half_width * (rot[:, 2, 1].abs() + rot[:, 2, 2].abs())
        )
        bottom_height = self.peg.pose.p[:, 2] - half_extent_z - FRONT_TABLE_TOP_Z
        is_grasped = self.agent.is_grasping(self.peg)
        is_released = ~is_grasped & (
            self.agent.finger_contact_force(self.peg) < tol["contact_force"]
        )
        is_static = self.peg.is_static(
            lin_thresh=tol["linear_velocity"], ang_thresh=tol["angular_velocity"]
        )
        is_upright = tilt <= np.deg2rad(tol["angle_tolerance_degrees"])
        is_lifted = bottom_height >= tol["min_height"]
        is_upright_held = is_upright & is_lifted & is_grasped
        return dict(
            is_grasped=is_grasped,
            is_released=is_released,
            is_static=is_static,
            is_upright=is_upright,
            is_lifted=is_lifted,
            is_upright_held=is_upright_held,
            peg_tilt=tilt,
            peg_bottom_height=bottom_height,
            off_table=bottom_height < -tol["height_tolerance"],
            reached_goal=is_upright_held,
            hold_ok=is_upright_held & is_static,
        )

    def _failures(self, state, success, timeout):
        was_upright = self.reached_goal
        return dict(
            dropped=~was_upright & (state["off_table"] | (self.ever_grasped & state["is_released"])),
            rotation_failure=~was_upright & state["is_grasped"] & state["is_lifted"] & ~state["is_upright"],
            unstable_hold=was_upright & ~success & (~state["is_upright_held"] | timeout),
        )

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            obs.update(
                peg_pose=self.peg.pose.raw_pose,
                tcp_to_peg_pos=self.peg.pose.p - self.agent.tcp.pose.p,
            )
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        tcp_to_peg = torch.linalg.norm(self.peg.pose.p - self.agent.tcp.pose.p, axis=1)
        reward = 1 - torch.tanh(5 * tcp_to_peg)

        lift_gap = torch.clamp(self.config["success"]["min_height"] - info["peg_bottom_height"], min=0)
        lift_reward = 1 - torch.tanh(5 * lift_gap)
        upright_reward = torch.cos(info["peg_tilt"])
        grasped = info["is_grasped"]
        reward[grasped] = (1 + lift_reward + upright_reward)[grasped]

        v = torch.linalg.norm(self.peg.linear_velocity, axis=1)
        av = torch.linalg.norm(self.peg.angular_velocity, axis=1)
        static_reward = 1 - torch.tanh(v * 10 + av)
        held = info["is_upright_held"]
        reward[held] = (3 + static_reward)[held]

        reward[info["success"]] = 5
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 5
