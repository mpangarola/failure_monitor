"""SetTable for the FR3: place a bowl on a plate, then a fork beside it."""

from typing import Any

import numpy as np
import sapien
import torch

from env.fr3_table_env import FRONT_TABLE_TOP_Z, FR3TaskEnv, load_task_config, rgba
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.geometry import rotation_conversions
from tasks.extra.tableware import build_bowl, build_ycb, ycb_half_extents

CONFIG = load_task_config(__file__)


@register_env("SetTableFR3-v1", max_episode_steps=CONFIG["episode"]["max_episode_steps"])
class SetTableFR3Env(FR3TaskEnv):
    """Track stable bowl-on-plate and fork-beside-bowl stages independently."""

    config = CONFIG
    failure_keys = (
        "stage_1_disturbed_by_stage_2",
        "dropped_bowl",
        "dropped_fork",
        "misaligned_bowl",
        "misaligned_fork",
        "never_grasped_bowl",
        "never_grasped_fork",
        "knocked_down_distractor",
        "timeout",
    )

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        cfg = self.config["objects"]
        plate_cfg, bowl_cfg, fork_cfg = cfg["plate"], cfg["bowl"], cfg["fork"]
        plate_extent = ycb_half_extents(plate_cfg)
        bowl_extent = ycb_half_extents(bowl_cfg)
        fork_extent = ycb_half_extents(fork_cfg)
        self.plate_radius = float(max(plate_extent[:2]))
        self.plate_half_height = float(plate_extent[2])
        self.bowl_radius = float(bowl_cfg.get("collision_radius", max(bowl_extent[:2])))
        self.bowl_half_height = float(bowl_extent[2])
        self.fork_length = float(2 * fork_extent[0])
        self.fork_width = float(2 * fork_extent[1])
        self.fork_thickness = float(2 * fork_extent[2])
        target_cfg = cfg["beside_target"]
        plate_center = torch.tensor(
            self.config["randomization"]["plate"]["position_center_xy"], device=self.device
        )
        self.plate_xy = plate_center.repeat(self.num_envs, 1)
        self.fork_target_offset = torch.tensor(target_cfg["offset_xy"], device=self.device)
        self.fork_target_xy = self.plate_xy + self.fork_target_offset
        self.fork_zone_half_size = torch.tensor(target_cfg["half_size_xy"], device=self.device)
        if torch.linalg.norm(torch.tensor(target_cfg["offset_xy"])) <= self.plate_radius + min(self.fork_zone_half_size):
            raise ValueError("beside-target zone must be spatially separate from the plate footprint")

        self.plate = build_ycb(self.scene, plate_cfg, "plate", "kinematic")
        self.bowl = build_bowl(self.scene, bowl_cfg)
        self.fork = build_ycb(self.scene, fork_cfg, "fork")
        builder = self.scene.create_actor_builder()
        builder.add_box_visual(
            half_size=[*target_cfg["half_size_xy"], 5e-4],
            material=sapien.render.RenderMaterial(
                base_color=[*rgba(target_cfg["color"])[:3], 1.0]
            ),
        )
        builder.initial_pose = sapien.Pose(
            p=[*self.fork_target_xy[0].cpu().tolist(), FRONT_TABLE_TOP_Z + 1e-3]
        )
        self.fork_zone = builder.build_kinematic(name="fork_target_zone")
        self.task_objects = (
            (self.plate, self.plate_radius),
            (self.bowl, self.bowl_radius),
            (self.fork, np.hypot(self.fork_length / 2, self.fork_width / 2)),
            (self.fork_zone, float(torch.linalg.norm(self.fork_zone_half_size).item())),
        )
        self._make_history_flags()

    def _make_history_flags(self):
        flags = lambda: torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.ever_grasped_bowl = flags()
        self.ever_grasped_fork = flags()
        self.stage_1_success = flags()
        self.stage_2_success = flags()
        self.stage_1_disturbed = flags()
        self.dropped_bowl = flags()
        self.dropped_fork = flags()
        self.misaligned_bowl = flags()
        self.misaligned_fork = flags()
        self.knocked_down_distractor = flags()
        self.bowl_hold_steps = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        self.fork_hold_steps = torch.zeros_like(self.bowl_hold_steps)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        for flag in (
            self.ever_grasped_bowl, self.ever_grasped_fork, self.stage_1_success,
            self.stage_2_success, self.stage_1_disturbed, self.dropped_bowl,
            self.dropped_fork, self.misaligned_bowl, self.misaligned_fork,
            self.knocked_down_distractor,
        ):
            flag[env_idx] = False
        self.bowl_hold_steps[env_idx] = 0
        self.fork_hold_steps[env_idx] = 0
        b = len(env_idx)
        plate_xy = self._sample_plate_xy(b)
        self.plate_xy[env_idx] = plate_xy.to(self.device)
        self.fork_target_xy[env_idx] = plate_xy.to(self.device) + self.fork_target_offset
        plate_z = FRONT_TABLE_TOP_Z + self.plate_half_height
        plate_p = torch.full((b, 3), plate_z)
        plate_p[:, :2] = plate_xy
        self.plate.set_pose(Pose.create_from_pq(p=plate_p))
        zone_p = torch.full((b, 3), FRONT_TABLE_TOP_Z + 1e-3)
        zone_p[:, :2] = self.fork_target_xy[env_idx].cpu()
        self.fork_zone.set_pose(Pose.create_from_pq(p=zone_p))
        bowl_xy = self._sample_object_xy("bowl", b, plate_xy=plate_xy)
        fork_xy = self._sample_object_xy(
            "fork", b, plate_xy=plate_xy,
            valid=lambda xy: (
                (torch.linalg.norm(xy - bowl_xy, axis=1)
                 >= self.config["randomization"]["min_object_distance"])
                & ((xy - self.fork_target_xy[env_idx].cpu()).abs().amax(dim=1)
                   >= self.fork_zone_half_size.max().cpu() + self.fork_width / 2)
            )
        )
        self._set_object_pose(self.bowl, bowl_xy, self.bowl_half_height, "bowl")
        self._set_object_pose(self.fork, fork_xy, self.fork_thickness / 2, "fork")
        self._place_distractors(env_idx)

    def _sample_plate_xy(self, n):
        rand = self.config["randomization"]
        cfg = rand["plate"]
        center = torch.tensor(cfg["position_center_xy"])
        jitter = torch.tensor(cfg["position_jitter_xy"])
        for _ in range(1000):
            xy = center + (torch.rand((n, 2)) * 2 - 1) * jitter
            target = xy + self.fork_target_offset.cpu()
            radius = torch.linalg.norm(xy, axis=1)
            target_radius = torch.linalg.norm(target, axis=1)
            ok = (radius >= rand["min_radius"]) & (radius <= rand["max_radius"])
            ok &= (target_radius >= rand["min_radius"]) & (target_radius <= rand["max_radius"])
            ok &= (target[:, 0] >= rand["x_range"][0]) & (target[:, 0] <= rand["x_range"][1])
            ok &= (target[:, 1] >= rand["y_range"][0]) & (target[:, 1] <= rand["y_range"][1])
            if ok.all():
                return xy
        raise RuntimeError("could not sample a reachable plate and napkin position")

    def _sample_object_xy(self, name, n, plate_xy, valid=None):
        rand = self.config["randomization"]
        cfg = rand[name]
        center = torch.tensor(cfg["position_center_xy"])
        jitter = torch.tensor(cfg["position_jitter_xy"])
        for _ in range(1000):
            xy = center + (torch.rand((n, 2)) * 2 - 1) * jitter
            radius = torch.linalg.norm(xy - torch.tensor([0.0, 0.0]), axis=1)
            ok = (radius >= rand["min_radius"]) & (radius <= rand["max_radius"])
            ok &= (xy[:, 0] >= rand["x_range"][0]) & (xy[:, 0] <= rand["x_range"][1])
            ok &= (xy[:, 1] >= rand["y_range"][0]) & (xy[:, 1] <= rand["y_range"][1])
            plate_gap = self.plate_radius + (self.bowl_radius if name == "bowl" else self.fork_width / 2)
            ok &= torch.linalg.norm(xy - plate_xy, axis=1) >= plate_gap + 0.02
            if valid is not None:
                ok &= valid(xy)
            if ok.all():
                return xy
        raise RuntimeError(f"could not sample valid {name} initial poses")

    def _set_object_pose(self, actor, xy, half_height, name):
        b = len(xy)
        xyz = torch.full((b, 3), FRONT_TABLE_TOP_Z + half_height)
        xyz[:, :2] = xy
        yaw = np.deg2rad(self.config["randomization"][name]["rotation_jitter_degrees"])
        angles = (torch.rand(b) * 2 - 1) * yaw
        q = torch.zeros((b, 4))
        q[:, 0] = torch.cos(angles / 2)
        q[:, 3] = torch.sin(angles / 2)
        actor.set_pose(Pose.create_from_pq(p=xyz, q=q))

    def _task_state(self):
        tol = self.config["success"]
        bowl_grasped = self.agent.is_grasping(self.bowl)
        fork_grasped = self.agent.is_grasping(self.fork)
        bowl_released = ~bowl_grasped & (self.agent.finger_contact_force(self.bowl) < tol["release_contact_force"])
        fork_released = ~fork_grasped & (self.agent.finger_contact_force(self.fork) < tol["release_contact_force"])
        bowl_static = self.is_static(self.bowl, tol["linear_velocity"], tol["angular_velocity"])
        fork_static = self.is_static(self.fork, tol["linear_velocity"], tol["angular_velocity"])
        bowl_xy_error = torch.linalg.norm(self.bowl.pose.p[:, :2] - self.plate_xy, axis=1)
        bowl_goal_z = FRONT_TABLE_TOP_Z + tol["bowl_on_plate_center_height"]
        bowl_on_plate = (bowl_xy_error <= tol["bowl_on_plate_position_tolerance"]) & (
            torch.abs(self.bowl.pose.p[:, 2] - bowl_goal_z) <= tol["height_tolerance"]
        )
        fork_error = (self.fork.pose.p[:, :2] - self.fork_target_xy).abs()
        fork_in_zone = (fork_error <= self.fork_zone_half_size + tol["fork_in_zone_tolerance"]).all(dim=1)
        bowl_off_table = self.bowl.pose.p[:, 2] < FRONT_TABLE_TOP_Z - tol["height_tolerance"]
        fork_off_table = self.fork.pose.p[:, 2] < FRONT_TABLE_TOP_Z - tol["height_tolerance"]
        return dict(
            is_grasped=bowl_grasped | fork_grasped,
            is_bowl_grasped=bowl_grasped,
            is_fork_grasped=fork_grasped,
            is_bowl_released=bowl_released,
            is_fork_released=fork_released,
            is_static=bowl_static & fork_static,
            is_bowl_static=bowl_static,
            is_fork_static=fork_static,
            is_bowl_on_plate=bowl_on_plate,
            is_fork_in_zone=fork_in_zone,
            bowl_xy_error=bowl_xy_error,
            fork_xy_error=torch.linalg.norm(fork_error, axis=1),
            bowl_off_table=bowl_off_table,
            fork_off_table=fork_off_table,
            off_table=bowl_off_table | fork_off_table,
            reached_goal=bowl_on_plate & bowl_released,
            hold_ok=bowl_on_plate & bowl_released & bowl_static,
        )

    def _after_control_step(self):
        super()._after_control_step()
        state = self._task_state()
        tol = self.config["success"]
        self.ever_grasped_bowl |= state["is_bowl_grasped"]
        self.ever_grasped_fork |= state["is_fork_grasped"]
        bowl_ok = state["is_bowl_on_plate"] & state["is_bowl_released"] & state["is_bowl_static"]
        fork_ok = state["is_fork_in_zone"] & state["is_fork_released"] & state["is_fork_static"]
        self.bowl_hold_steps = torch.where(bowl_ok, self.bowl_hold_steps + 1, 0)
        self.fork_hold_steps = torch.where(fork_ok, self.fork_hold_steps + 1, 0)
        self.stage_1_success |= self.bowl_hold_steps >= tol["stability_hold_steps"]
        self.stage_2_success |= (
            self.ever_grasped_fork
            & (self.fork_hold_steps >= tol["stability_hold_steps"])
        )
        self.stage_1_disturbed |= self.stage_1_success & self.ever_grasped_fork & ~bowl_ok
        bowl_released_attempt = self.ever_grasped_bowl & state["is_bowl_released"] & state["is_bowl_static"]
        fork_released_attempt = self.ever_grasped_fork & state["is_fork_released"] & state["is_fork_static"]
        self.misaligned_bowl |= (
            bowl_released_attempt & ~self.stage_1_success
            & ~state["is_bowl_on_plate"] & ~state["bowl_off_table"]
        )
        self.misaligned_fork |= (
            fork_released_attempt & ~self.stage_2_success
            & ~state["is_fork_in_zone"] & ~state["fork_off_table"]
        )
        self.dropped_bowl |= self.ever_grasped_bowl & state["bowl_off_table"]
        self.dropped_fork |= self.ever_grasped_fork & state["fork_off_table"]
        tol = self.config["success"]
        max_tilt = np.deg2rad(tol["distractor_upright_tolerance_degrees"])
        for actor, _, _ in self.distractors:
            rotation = rotation_conversions.quaternion_to_matrix(actor.pose.q)
            tilt = torch.arccos(torch.clamp(rotation[:, 2, 2], -1.0, 1.0))
            dropped = actor.pose.p[:, 2] < FRONT_TABLE_TOP_Z - tol["distractor_drop_height_tolerance"]
            self.knocked_down_distractor |= (tilt > max_tilt) | dropped

    def evaluate(self):
        state = self._task_state()
        bowl_still_valid = state["is_bowl_on_plate"] & state["is_bowl_released"] & state["is_bowl_static"]
        success = (
            self.stage_1_success & self.stage_2_success & bowl_still_valid
            & ~self.knocked_down_distractor
        )
        timeout = (self.elapsed_steps >= self.config["episode"]["max_episode_steps"]) & ~(
            self.stage_1_success & self.stage_2_success
        )
        return dict(
            success=success,
            stage_1_success=self.stage_1_success.clone(),
            stage_2_success=self.stage_2_success.clone(),
            stage_1_disturbed_by_stage_2=self.stage_1_disturbed.clone(),
            dropped_bowl=self.dropped_bowl.clone(),
            dropped_fork=self.dropped_fork.clone(),
            misaligned_bowl=self.misaligned_bowl.clone(),
            misaligned_fork=self.misaligned_fork.clone(),
            never_grasped_bowl=~self.ever_grasped_bowl,
            never_grasped_fork=~self.ever_grasped_fork,
            knocked_down_distractor=self.knocked_down_distractor.clone(),
            timeout=timeout,
            **state,
            bowl_hold_steps=self.bowl_hold_steps.clone(),
            fork_hold_steps=self.fork_hold_steps.clone(),
        )

    def _failures(self, state, success, timeout):
        return {}

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            target = torch.zeros_like(self.fork.pose.p)
            target[:, :2] = self.fork_target_xy
            target[:, 2] = FRONT_TABLE_TOP_Z
            obs.update(
                plate_pose=self.plate.pose.raw_pose,
                bowl_pose=self.bowl.pose.raw_pose,
                fork_pose=self.fork.pose.raw_pose,
                fork_target_pos=target,
                tcp_to_bowl_pos=self.bowl.pose.p - self.agent.tcp.pose.p,
                tcp_to_fork_pos=self.fork.pose.p - self.agent.tcp.pose.p,
                bowl_to_plate_pos=self.plate.pose.p - self.bowl.pose.p,
                fork_to_target_pos=target - self.fork.pose.p,
            )
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        tcp = self.agent.tcp.pose.p
        bowl_reach = 1 - torch.tanh(5 * torch.linalg.norm(self.bowl.pose.p - tcp, axis=1))
        bowl_place = 1 - torch.tanh(10 * info["bowl_xy_error"])
        reward = bowl_reach + info["is_bowl_grasped"] * (1 + bowl_place)
        stage_1 = info["stage_1_success"]
        fork_reach = 1 - torch.tanh(5 * torch.linalg.norm(self.fork.pose.p - tcp, axis=1))
        fork_place = 1 - torch.tanh(10 * info["fork_xy_error"])
        reward[stage_1] = (4 + fork_reach + info["is_fork_grasped"] * (1 + fork_place))[stage_1]
        reward[info["stage_2_success"]] = 7
        reward[info["success"]] = 8
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        return self.compute_dense_reward(obs, action, info) / 8
