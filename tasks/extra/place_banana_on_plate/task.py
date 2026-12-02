"""PlaceBananaOnPlate for the FR3 with randomized YCB fruit."""

from typing import Any

import numpy as np
import torch

from env.fr3_table_env import FRONT_TABLE_TOP_Z, FR3TaskEnv, load_task_config
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from tasks.extra.tableware import build_ycb, ycb_half_extents

CONFIG = load_task_config(__file__)


@register_env("PlaceBananaOnPlateFR3-v1", max_episode_steps=CONFIG["episode"]["max_episode_steps"])
class PlaceBananaOnPlateFR3Env(FR3TaskEnv):
    """Pick the randomized banana and leave it stable and released on the randomized plate."""

    config = CONFIG
    failure_keys = ("dropped", "misaligned", "never_grasped", "timeout")

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        objects = self.config["objects"]
        plate_extent = ycb_half_extents(objects["plate"])
        banana_extent = ycb_half_extents(objects["banana"])
        self.plate_radius = float(max(plate_extent[:2]))
        self.plate_half_height = float(plate_extent[2])
        self.banana_half_extents = banana_extent
        self.banana_radius = float(np.linalg.norm(banana_extent[:2]))
        self.plate = build_ycb(self.scene, objects["plate"], "plate", "kinematic")
        self.banana = build_ycb(self.scene, objects["banana"], "banana")
        center = torch.tensor(self.config["randomization"]["plate"]["position_center_xy"], device=self.device)
        self.plate_xy = center.repeat(self.num_envs, 1)
        self.task_objects = ((self.plate, self.plate_radius), (self.banana, self.banana_radius))

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        b = len(env_idx)
        plate_xy = self._sample_xy("plate", b)
        self.plate_xy[env_idx] = plate_xy.to(self.device)
        banana_xy = self._sample_xy(
            "banana", b,
            valid=lambda xy: torch.linalg.norm(xy - plate_xy, axis=1)
            >= self.config["randomization"]["min_object_distance"],
        )
        plate_p = torch.full((b, 3), FRONT_TABLE_TOP_Z + self.plate_half_height)
        plate_p[:, :2] = plate_xy
        self.plate.set_pose(Pose.create_from_pq(p=plate_p))
        banana_p = torch.full((b, 3), FRONT_TABLE_TOP_Z + float(self.banana_half_extents[2]))
        banana_p[:, :2] = banana_xy
        yaw = np.deg2rad(self.config["randomization"]["banana"]["rotation_jitter_degrees"])
        angles = (torch.rand(b) * 2 - 1) * yaw
        q = torch.zeros((b, 4))
        q[:, 0] = torch.cos(angles / 2)
        q[:, 3] = torch.sin(angles / 2)
        self.banana.set_pose(Pose.create_from_pq(p=banana_p, q=q))
        self._place_distractors(env_idx)

    def _sample_xy(self, name, n, valid=None):
        rand = self.config["randomization"]
        cfg = rand[name]
        center = torch.tensor(cfg["position_center_xy"])
        jitter = torch.tensor(cfg["position_jitter_xy"])
        for _ in range(1000):
            xy = center + (torch.rand((n, 2)) * 2 - 1) * jitter
            radius = torch.linalg.norm(xy, axis=1)
            ok = (radius >= rand["min_radius"]) & (radius <= rand["max_radius"])
            ok &= (xy[:, 0] >= rand["x_range"][0]) & (xy[:, 0] <= rand["x_range"][1])
            ok &= (xy[:, 1] >= rand["y_range"][0]) & (xy[:, 1] <= rand["y_range"][1])
            if valid is not None:
                ok &= valid(xy)
            if ok.all():
                return xy
        raise RuntimeError(f"could not sample a reachable {name} pose")

    def _task_state(self):
        tol = self.config["success"]
        xy_error = torch.linalg.norm(self.banana.pose.p[:, :2] - self.plate_xy, axis=1)
        is_on_plate = (
            (xy_error <= tol["position_tolerance"])
            & (self.banana.pose.p[:, 2] >= FRONT_TABLE_TOP_Z + tol["minimum_center_height"])
        )
        is_grasped = self.agent.is_grasping(self.banana)
        is_released = ~is_grasped & (
            self.agent.finger_contact_force(self.banana) < tol["release_contact_force"]
        )
        is_static = self.is_static(self.banana, tol["linear_velocity"], tol["angular_velocity"])
        off_table = self.banana.pose.p[:, 2] < FRONT_TABLE_TOP_Z
        return dict(
            is_grasped=is_grasped,
            is_released=is_released,
            is_static=is_static,
            is_on_plate=is_on_plate,
            xy_error=xy_error,
            off_table=off_table,
            reached_goal=is_on_plate & is_released,
            hold_ok=is_on_plate & is_released & is_static,
        )

    def _failures(self, state, success, timeout):
        released_attempt = self.ever_grasped & state["is_released"] & state["is_static"]
        return dict(
            dropped=self.ever_grasped & state["off_table"],
            misaligned=released_attempt & ~self.reached_goal & ~state["is_on_plate"],
        )

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            obs.update(
                plate_pose=self.plate.pose.raw_pose,
                banana_pose=self.banana.pose.raw_pose,
                tcp_to_banana_pos=self.banana.pose.p - self.agent.tcp.pose.p,
                banana_to_plate_pos=self.plate.pose.p - self.banana.pose.p,
            )
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        reach = 1 - torch.tanh(5 * torch.linalg.norm(self.banana.pose.p - self.agent.tcp.pose.p, axis=1))
        place = 1 - torch.tanh(10 * info["xy_error"])
        reward = reach + info["is_grasped"] * (2 + place)
        reward[info["is_on_plate"]] = 5
        reward[info["success"]] = 6
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        return self.compute_dense_reward(obs, action, info) / 6
