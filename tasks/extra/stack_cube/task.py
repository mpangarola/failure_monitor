"""StackCube for the FR3: stack cube A on cube B and let go."""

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


@register_env("StackCubeFR3-v1", max_episode_steps=CONFIG["episode"]["max_episode_steps"])
class StackCubeFR3Env(FR3TaskEnv):
    """Pick cube A and leave it centered, aligned, static, and released on cube B."""

    config = CONFIG
    failure_keys = ("dropped", "misaligned", "unstable", "never_grasped", "timeout")

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        objects = self.config["objects"]
        self.cube_half_size = objects["cube_half_size"]
        self.cubeA = actors.build_cube(
            self.scene,
            half_size=self.cube_half_size,
            color=rgba(objects["cubeA_color"]),
            name="cubeA",
            initial_pose=sapien.Pose(p=[0.0, 0.45, 0.1]),
        )
        self.cubeB = actors.build_cube(
            self.scene,
            half_size=self.cube_half_size,
            color=rgba(objects["cubeB_color"]),
            name="cubeB",
            initial_pose=sapien.Pose(p=[0.1, 0.45, 0.1]),
        )
        radius = np.sqrt(2) * self.cube_half_size
        self.task_objects = ((self.cubeA, radius), (self.cubeB, radius))

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        with torch.device(self.device):
            b = len(env_idx)
            rand = self.config["randomization"]
            table = ENV_CONFIG["tables"]["front"]
            # A yawed square can extend sqrt(2) * half_size from its center.
            clearance = rand["table_edge_margin"] + np.sqrt(2) * self.cube_half_size
            center = table["position"][:2]
            half = table["top_half_size"][:2]
            low = torch.tensor([center[axis] - half[axis] + clearance for axis in range(2)], device="cpu")
            high = torch.tensor([center[axis] + half[axis] - clearance for axis in range(2)], device="cpu")
            if torch.any(low >= high):
                raise ValueError("table_edge_margin leaves no room on the front table")

            def within_table(xy, _idx):
                return ((xy >= low) & (xy <= high)).all(dim=1)

            xy_A = self._sample_workspace_xy(env_idx, valid=within_table)
            xy_B = self._sample_workspace_xy(
                env_idx,
                valid=lambda xy, idx: within_table(xy, idx) & (
                    torch.linalg.norm(xy - xy_A[idx], axis=1) >= rand["min_cube_distance"]
                ),
            )
            yaw = np.deg2rad(rand["yaw_half_range_degrees"])
            for cube, xy in ((self.cubeA, xy_A), (self.cubeB, xy_B)):
                xyz = torch.full((b, 3), FRONT_TABLE_TOP_Z + self.cube_half_size)
                xyz[:, :2] = xy
                q = self._yaw_quaternions(env_idx, yaw)
                cube.set_pose(Pose.create_from_pq(p=xyz, q=q))
        self._place_distractors(env_idx)

    def _task_state(self):
        tol = self.config["success"]
        h = self.cube_half_size
        pos_A = self.cubeA.pose.p
        pos_B = self.cubeB.pose.p
        offset = pos_A - pos_B
        xy_dist = torch.linalg.norm(offset[:, :2], axis=1)
        is_on_B = (torch.abs(offset[:, 2] - 2 * h) <= tol["height_tolerance"]) & (xy_dist <= 2 * h)
        rel = rotation_conversions.quaternion_to_matrix(self.cubeB.pose.q).transpose(1, 2)
        rel = rel @ rotation_conversions.quaternion_to_matrix(self.cubeA.pose.q)
        misalignment = torch.arccos(torch.clamp(rel.abs().amax(dim=1).amin(dim=1), max=1.0))
        is_grasped = self.agent.is_grasping(self.cubeA)
        is_released = ~is_grasped & (
            self.agent.finger_contact_force(self.cubeA) < tol["contact_force"]
        )
        is_static = self.is_static(
            self.cubeA, lin_thresh=tol["linear_velocity"], ang_thresh=tol["angular_velocity"]
        )
        is_centered = xy_dist <= tol["position_tolerance"]
        is_aligned = misalignment <= np.deg2rad(tol["angle_tolerance_degrees"])
        return dict(
            is_grasped=is_grasped,
            is_released=is_released,
            is_static=is_static,
            is_cubeA_on_cubeB=is_on_B,
            is_centered=is_centered,
            is_aligned=is_aligned,
            xy_offset=xy_dist,
            misalignment=misalignment,
            below_cubeB_top=pos_A[:, 2] < pos_B[:, 2] + h,
            off_table=pos_A[:, 2] < FRONT_TABLE_TOP_Z,
            reached_goal=is_on_B & is_released,
            hold_ok=is_on_B & is_centered & is_aligned & is_released & is_static,
        )

    def _failures(self, state, success, timeout):
        placed = self.reached_goal
        released = state["is_released"]
        low = state["below_cubeB_top"] | state["off_table"]
        resting_low = state["off_table"] | (self.ever_grasped & state["below_cubeB_top"] & state["is_static"])
        return dict(
            dropped=~placed & released & resting_low,
            misaligned=state["is_cubeA_on_cubeB"] & released & state["is_static"]
            & ~(state["is_centered"] & state["is_aligned"]),
            unstable=placed & released & ~state["is_cubeA_on_cubeB"] & low,
        )

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            obs.update(
                cubeA_pose=self.cubeA.pose.raw_pose,
                cubeB_pose=self.cubeB.pose.raw_pose,
                tcp_to_cubeA_pos=self.cubeA.pose.p - self.agent.tcp.pose.p,
                tcp_to_cubeB_pos=self.cubeB.pose.p - self.agent.tcp.pose.p,
                cubeA_to_cubeB_pos=self.cubeB.pose.p - self.cubeA.pose.p,
            )
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        tcp_to_A = torch.linalg.norm(self.agent.tcp.pose.p - self.cubeA.pose.p, axis=1)
        reward = 2 * (1 - torch.tanh(5 * tcp_to_A))

        goal = self.cubeB.pose.p.clone()
        goal[:, 2] += 2 * self.cube_half_size
        place_reward = 1 - torch.tanh(5 * torch.linalg.norm(goal - self.cubeA.pose.p, axis=1))
        grasped = info["is_grasped"]
        reward[grasped] = (4 + place_reward)[grasped]

        ungrasp_reward = torch.sum(self.agent.robot.get_qpos()[:, -2:], axis=1) / 0.08
        ungrasp_reward[~grasped] = 1.0
        v = torch.linalg.norm(self.cubeA.linear_velocity, axis=1)
        av = torch.linalg.norm(self.cubeA.angular_velocity, axis=1)
        static_reward = 1 - torch.tanh(v * 10 + av)
        on_B = info["is_cubeA_on_cubeB"]
        reward[on_B] = (6 + (ungrasp_reward + static_reward) / 2)[on_B]

        reward[info["success"]] = 8
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 8
