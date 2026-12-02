"""SortThenStack for the FR3: drag a base cube into a zone, then stack a second cube on it."""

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


@register_env("SortThenStackFR3-v1", max_episode_steps=CONFIG["episode"]["max_episode_steps"])
class SortThenStackFR3Env(FR3TaskEnv):
    """Subgoals: base cube in zone, top cube grasped, top cube stacked; success once released and held stable."""

    config = CONFIG
    failure_keys = (
        "never_contacted",
        "stopped_short",
        "overshoot",
        "tipped",
        "never_grasped",
        "disturbed",
        "dropped",
        "misaligned",
        "unstable",
        "timeout",
    )

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        objects = self.config["objects"]
        self.cube_half_size = objects["cube_half_size"]
        self.zone_half_size = objects["zone_half_size"]
        # Per env; sampled every episode (randomization.zone_*), objects.zone_center_xy is only the initial value.
        self.zone_center = torch.tensor(objects["zone_center_xy"], device=self.device).repeat(self.num_envs, 1)
        self.zone_yaw = torch.zeros(self.num_envs, device=self.device)  # randomization.zone_yaw_degrees
        self.base_cube = actors.build_cube(
            self.scene,
            half_size=self.cube_half_size,
            color=rgba(objects["base_cube_color"]),
            name="base_cube",
            initial_pose=sapien.Pose(p=[-0.1, 0.45, 0.1]),
        )
        self.top_cube = actors.build_cube(
            self.scene,
            half_size=self.cube_half_size,
            color=rgba(objects["top_cube_color"]),
            name="top_cube",
            initial_pose=sapien.Pose(p=[-0.2, 0.45, 0.1]),
        )
        builder = self.scene.create_actor_builder()
        builder.add_box_visual(
            half_size=[self.zone_half_size, self.zone_half_size, 5e-4],
            material=sapien.render.RenderMaterial(base_color=rgba(objects["zone_color"])),
        )
        builder.initial_pose = sapien.Pose(p=[*objects["zone_center_xy"], FRONT_TABLE_TOP_Z + 1e-3])
        self.zone = builder.build_kinematic(name="zone")
        radius = np.sqrt(2) * self.cube_half_size
        self.task_objects = ((self.base_cube, radius), (self.top_cube, radius))
        self.zone_targets = ((self.base_cube, self.zone_center),)
        flags = lambda: torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.ever_contacted = flags()
        self.ever_tipped = flags()
        self.subgoal_in_zone = flags()
        self.subgoal_grasped = flags()
        self.subgoal_stacked = flags()

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        for flag in (self.ever_contacted, self.ever_tipped, self.subgoal_in_zone, self.subgoal_grasped, self.subgoal_stacked):
            flag[env_idx] = False
        with torch.device(self.device):
            b = len(env_idx)
            rand = self.config["randomization"]
            h = self.cube_half_size
            (x0, x1), (r0, r1) = rand["zone_x_range"], rand["zone_radius"]
            zone = self._sample_workspace_xy(env_idx, valid=lambda xy, idx: self._table_clear(xy, self.zone_half_size) & (
                xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (
                torch.linalg.norm(xy, axis=1) >= r0) & (torch.linalg.norm(xy, axis=1) <= r1))
            self.zone_center[env_idx] = zone.to(self.device)
            zone_p = torch.full((b, 3), FRONT_TABLE_TOP_Z + 1e-3)
            zone_p[:, :2] = zone
            # Zone turned about z (0 in training: no draw, so the default episodes are unchanged).
            limit = np.deg2rad(rand.get("zone_yaw_degrees", 0.0))
            zone_yaw = self._uniform(env_idx, -limit, limit) if limit > 0 else torch.zeros(b)
            self.zone_yaw[env_idx] = zone_yaw.to(self.device)
            zone_q = torch.stack([torch.cos(zone_yaw / 2), 0 * zone_yaw, 0 * zone_yaw, torch.sin(zone_yaw / 2)], 1)
            self.zone.set_pose(Pose.create_from_pq(p=zone_p, q=zone_q))
            clearance = self.zone_half_size + np.sqrt(2) * h + rand["min_zone_gap"]
            clear_of_zone = lambda xy, idx: ((xy - zone[idx]).abs().amax(dim=1) >= clearance) & self._table_clear(xy, np.sqrt(2) * h)
            xy_base = self._sample_workspace_xy(env_idx, valid=clear_of_zone)

            def clear_of_push_path(xy, idx):
                end = zone[idx]
                direction = end - xy_base[idx]
                direction = direction / torch.linalg.norm(direction, axis=1, keepdim=True)
                start = xy_base[idx] - direction * (h + 0.06)
                segment = end - start
                t = torch.clamp(((xy - start) * segment).sum(1) / (segment * segment).sum(1), 0, 1)
                distance = torch.linalg.norm(xy - (start + t[:, None] * segment), axis=1)
                return (
                    clear_of_zone(xy, idx)
                    & (distance >= rand["push_path_clearance"])
                    & (torch.linalg.norm(xy - xy_base[idx], axis=1) >= rand["min_cube_distance"])
                )

            xy_top = self._sample_workspace_xy(env_idx, valid=clear_of_push_path)
            yaw = np.deg2rad(rand["yaw_half_range_degrees"])
            for cube, xy in ((self.base_cube, xy_base), (self.top_cube, xy_top)):
                xyz = torch.full((b, 3), FRONT_TABLE_TOP_Z + h)
                xyz[:, :2] = xy
                q = self._yaw_quaternions(env_idx, yaw)
                cube.set_pose(Pose.create_from_pq(p=xyz, q=q))
        self._place_distractors(env_idx)

    def _task_state(self):
        tol = self.config["success"]
        h = self.cube_half_size
        pos_base = self.base_cube.pose.p
        pos_top = self.top_cube.pose.p
        rot_base = rotation_conversions.quaternion_to_matrix(self.base_cube.pose.q)
        rot_top = rotation_conversions.quaternion_to_matrix(self.top_cube.pose.q)

        c, s = torch.cos(self.zone_yaw), torch.sin(self.zone_yaw)  # base cube in the zone's frame
        to_zone = torch.stack([torch.stack([c, s], 1), torch.stack([-s, c], 1)], 1)
        extent = h * (to_zone @ rot_base[:, :2, :]).abs().sum(dim=2)
        local = (to_zone @ (pos_base[:, :2] - self.zone_center)[:, :, None])[:, :, 0]
        is_in_zone = (local.abs() + extent <= self.zone_half_size).all(dim=1)
        tilt = torch.arccos(torch.clamp(rot_base[:, 2, :].abs().amax(dim=1), max=1.0))
        is_flat = (tilt <= np.deg2rad(tol["zone_angle_tolerance_degrees"])) & (
            torch.abs(pos_base[:, 2] - FRONT_TABLE_TOP_Z - h) <= tol["height_tolerance"]
        )
        push_contact = torch.maximum(
            self.agent.finger_contact_force(self.base_cube),
            torch.linalg.norm(self.scene.get_pairwise_contact_forces(self.agent.hand, self.base_cube), axis=1),
        )

        offset = pos_top - pos_base
        xy_offset = torch.linalg.norm(offset[:, :2], axis=1)
        is_on_base = (torch.abs(offset[:, 2] - 2 * h) <= tol["height_tolerance"]) & (xy_offset <= 2 * h)
        rel = rot_base.transpose(1, 2) @ rot_top
        misalignment = torch.arccos(torch.clamp(rel.abs().amax(dim=1).amin(dim=1), max=1.0))
        is_centered = xy_offset <= tol["stack_position_tolerance"]
        is_aligned = misalignment <= np.deg2rad(tol["stack_angle_tolerance_degrees"])
        is_grasped = self.agent.is_grasping(self.top_cube)
        is_released = ~is_grasped & (self.agent.finger_contact_force(self.top_cube) < tol["release_contact_force"])

        static = lambda cube: self.is_static(cube, lin_thresh=tol["linear_velocity"], ang_thresh=tol["angular_velocity"])
        is_base_static = static(self.base_cube)
        is_top_static = static(self.top_cube)
        return dict(
            is_grasped=is_grasped,
            is_released=is_released,
            is_static=is_base_static & is_top_static,
            is_base_static=is_base_static,
            is_top_static=is_top_static,
            is_contacted=push_contact >= tol["push_contact_force"],
            is_in_zone=is_in_zone,
            is_flat=is_flat,
            is_top_on_base=is_on_base,
            is_centered=is_centered,
            is_aligned=is_aligned,
            base_to_zone_dist=torch.linalg.norm(pos_base[:, :2] - self.zone_center, axis=1),
            xy_offset=xy_offset,
            misalignment=misalignment,
            below_base_top=pos_top[:, 2] < pos_base[:, 2] + h,
            off_table=(pos_base[:, 2] < FRONT_TABLE_TOP_Z) | (pos_top[:, 2] < FRONT_TABLE_TOP_Z),
            reached_goal=is_on_base & is_released & is_in_zone,
            hold_ok=is_in_zone & is_flat & is_on_base & is_centered & is_aligned
            & is_released & is_base_static & is_top_static,
        )

    def _after_control_step(self):
        super()._after_control_step()
        state = self._task_state()
        self.ever_contacted |= state["is_contacted"]
        self.ever_tipped |= ~state["is_flat"]
        self.subgoal_in_zone |= state["is_in_zone"] & state["is_flat"]
        self.subgoal_grasped |= self.subgoal_in_zone & state["is_grasped"]
        self.subgoal_stacked |= self.subgoal_grasped & state["is_top_on_base"] & state["is_in_zone"]

    def _failures(self, state, success, timeout):
        placed = self.reached_goal
        released = state["is_released"]
        low = state["below_base_top"] | state["off_table"]
        resting_low = state["off_table"] | (state["below_base_top"] & state["is_top_static"])
        return dict(
            stage=self.subgoal_in_zone.int() + self.subgoal_grasped.int() + self.subgoal_stacked.int(),
            subgoal_in_zone=self.subgoal_in_zone.clone(),
            subgoal_grasped=self.subgoal_grasped.clone(),
            subgoal_stacked=self.subgoal_stacked.clone(),
            never_contacted=~self.ever_contacted,
            stopped_short=self.ever_contacted & ~self.subgoal_in_zone & timeout,
            overshoot=self.subgoal_in_zone & ~self.subgoal_grasped & ~state["is_in_zone"] & state["is_base_static"],
            tipped=self.ever_tipped & ~success,
            disturbed=self.subgoal_grasped & ~state["is_in_zone"] & state["is_base_static"],
            dropped=self.subgoal_grasped & ~placed & released & resting_low,
            misaligned=state["is_top_on_base"] & released & state["is_top_static"]
            & ~(state["is_centered"] & state["is_aligned"]),
            unstable=placed & released & ~state["is_top_on_base"] & low,
        )

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            zone = torch.zeros_like(self.base_cube.pose.p)
            zone[:, :2] = self.zone_center
            zone[:, 2] = FRONT_TABLE_TOP_Z
            obs.update(
                base_cube_pose=self.base_cube.pose.raw_pose,
                top_cube_pose=self.top_cube.pose.raw_pose,
                zone_pos=zone,
                tcp_to_base_cube_pos=self.base_cube.pose.p - self.agent.tcp.pose.p,
                tcp_to_top_cube_pos=self.top_cube.pose.p - self.agent.tcp.pose.p,
                base_cube_to_zone_pos=zone - self.base_cube.pose.p,
                top_cube_to_base_cube_pos=self.base_cube.pose.p - self.top_cube.pose.p,
            )
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        tcp = self.agent.tcp.pose.p
        reach_base = 1 - torch.tanh(5 * torch.linalg.norm(self.base_cube.pose.p - tcp, axis=1))
        reward = reach_base + (1 - torch.tanh(5 * info["base_to_zone_dist"]))

        in_zone = info["subgoal_in_zone"] & info["is_in_zone"]
        reach_top = 1 - torch.tanh(5 * torch.linalg.norm(self.top_cube.pose.p - tcp, axis=1))
        reward[in_zone] = (2 + reach_top)[in_zone]

        goal = self.base_cube.pose.p.clone()
        goal[:, 2] += 2 * self.cube_half_size
        place = 1 - torch.tanh(5 * torch.linalg.norm(goal - self.top_cube.pose.p, axis=1))
        carrying = in_zone & info["is_grasped"]
        reward[carrying] = (4 + place)[carrying]

        ungrasp = torch.sum(self.agent.robot.get_qpos()[:, -2:], axis=1) / 0.08
        ungrasp[~info["is_grasped"]] = 1.0
        v = torch.linalg.norm(self.top_cube.linear_velocity, axis=1)
        av = torch.linalg.norm(self.top_cube.angular_velocity, axis=1)
        stacked = in_zone & info["is_top_on_base"]
        reward[stacked] = (6 + (ungrasp + 1 - torch.tanh(v * 10 + av)) / 2)[stacked]

        reward[info["success"]] = 8
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 8
