"""ClearTable for the FR3: put the fork in the bowl and carry both to a tray."""

from typing import Any

import numpy as np
import sapien
import torch

from env.fr3_table_env import FRONT_TABLE_TOP_Z, FR3TaskEnv, load_task_config, rgba
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from tasks.extra.tableware import build_bowl, build_fork, ycb_half_extents

CONFIG = load_task_config(__file__)


def resample_rows(draw, valid, tries=1000):
    """Rejection-sample each row independently: only invalid rows are redrawn, so batches of any size succeed and a
    single env sees the same draws as before. Returns the samples and which rows are valid after `tries` draws."""
    xy = draw()
    ok = valid(xy)
    for _ in range(tries - 1):
        if ok.all():
            break
        xy = torch.where(ok[:, None], xy, draw())
        ok = valid(xy)
    return xy, ok


@register_env("ClearTableFR3-v1", max_episode_steps=CONFIG["episode"]["max_episode_steps"])
class ClearTableFR3Env(FR3TaskEnv):
    """Track fork containment continuously while the bowl is transported to the tray."""

    config = CONFIG
    failure_keys = (
        "fork_fell_out_during_transport",
        "dropped_fork",
        "dropped_bowl",
        "misaligned_bowl_on_tray",
        "never_grasped_fork",
        "never_grasped_bowl",
        "timeout",
    )

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        objects = self.config["objects"]
        bowl_cfg, fork_cfg, tray_cfg = objects["bowl"], objects["fork"], objects["tray"]
        bowl_extent = ycb_half_extents(bowl_cfg)
        fork_extent = ycb_half_extents(fork_cfg)
        self.bowl_radius = float(bowl_cfg.get("collision_radius", max(bowl_extent[:2])))
        self.bowl_half_height = float(bowl_extent[2])
        self.fork_length = float(2 * fork_extent[0])
        self.fork_width = float(2 * fork_extent[1])
        self.fork_thickness = max(fork_cfg["thickness"], fork_cfg["handle_thickness"])
        self.tray_half_size = torch.tensor(tray_cfg["half_size_xy"], device=self.device)
        self.tray_floor_thickness = tray_cfg["floor_thickness"]
        self.tray_xy = torch.tensor(tray_cfg["position_xy"], device=self.device).repeat(self.num_envs, 1)
        self.bowl = build_bowl(self.scene, bowl_cfg)
        self.fork = build_fork(self.scene, fork_cfg)
        self.tray = self._build_tray(tray_cfg)
        self.task_objects = (
            (self.bowl, self.bowl_radius),
            (self.fork, np.hypot(self.fork_length / 2, self.fork_width / 2)),
            (self.tray, float(torch.linalg.norm(self.tray_half_size).item())),
        )
        self._make_history()

    def _build_tray(self, cfg):
        builder = self.scene.create_actor_builder()
        material = sapien.render.RenderMaterial(base_color=rgba(cfg["color"]))
        hx, hy = cfg["half_size_xy"]
        floor = cfg["floor_thickness"]
        wall_h = cfg["wall_height"]
        wall = cfg["wall_thickness"]
        floor_pose = sapien.Pose(p=[0.0, 0.0, floor / 2])
        builder.add_box_collision(pose=floor_pose, half_size=[hx, hy, floor / 2])
        builder.add_box_visual(pose=floor_pose, half_size=[hx, hy, floor / 2], material=material)
        for x in (-hx + wall / 2, hx - wall / 2):
            pose = sapien.Pose(p=[x, 0.0, floor + wall_h / 2])
            half_size = [wall / 2, hy, wall_h / 2]
            builder.add_box_collision(pose=pose, half_size=half_size)
            builder.add_box_visual(pose=pose, half_size=half_size, material=material)
        for y in (-hy + wall / 2, hy - wall / 2):
            pose = sapien.Pose(p=[0.0, y, floor + wall_h / 2])
            half_size = [hx, wall / 2, wall_h / 2]
            builder.add_box_collision(pose=pose, half_size=half_size)
            builder.add_box_visual(pose=pose, half_size=half_size, material=material)
        builder.initial_pose = sapien.Pose(p=[*cfg["position_xy"], FRONT_TABLE_TOP_Z])
        return builder.build_kinematic(name="tray")

    def _make_history(self):
        flags = lambda: torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.ever_grasped_fork = flags()
        self.ever_grasped_bowl = flags()
        self.stage_1_success = flags()
        self.stage_2_success = flags()
        self.transport_active = flags()
        self.fork_fell_out = flags()
        self.dropped_fork = flags()
        self.dropped_bowl = flags()
        self.misaligned_bowl = flags()
        self.fork_hold_steps = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        self.bowl_hold_steps = torch.zeros_like(self.fork_hold_steps)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        for flag in (
            self.ever_grasped_fork, self.ever_grasped_bowl, self.stage_1_success,
            self.stage_2_success, self.transport_active, self.fork_fell_out,
            self.dropped_fork, self.dropped_bowl, self.misaligned_bowl,
        ):
            flag[env_idx] = False
        self.fork_hold_steps[env_idx] = 0
        self.bowl_hold_steps[env_idx] = 0
        b = len(env_idx)
        tray_xy = self._sample_tray_xy(b)
        bowl_xy = self._sample_object_xy("bowl", b, tray_xy)
        # Some tray and bowl positions leave no valid fork position (clear of both and within reach); those rows
        # get a new tray and bowl and try again.
        for _ in range(100):
            fork_xy, fork_ok = self._sample_object_xy(
                "fork", b, tray_xy, valid=lambda xy: torch.linalg.norm(xy - bowl_xy, axis=1)
                >= self.config["randomization"]["min_object_distance"], required=False
            )
            if fork_ok.all():
                break
            redo = ~fork_ok
            tray_xy[redo] = self._sample_tray_xy(int(redo.sum()))
            bowl_xy[redo] = self._sample_object_xy("bowl", int(redo.sum()), tray_xy[redo])
        else:
            raise RuntimeError("could not sample valid fork initial poses")
        self.tray_xy[env_idx] = tray_xy.to(self.device)
        tray_p = torch.full((b, 3), FRONT_TABLE_TOP_Z)
        tray_p[:, :2] = tray_xy
        self.tray.set_pose(Pose.create_from_pq(p=tray_p))
        self._set_object_pose(self.bowl, bowl_xy, self.bowl_half_height, "bowl")
        self._set_object_pose(self.fork, fork_xy, self.fork_thickness / 2, "fork")
        self._place_distractors(env_idx)

    def _sample_tray_xy(self, n):
        rand = self.config["randomization"]
        cfg = rand["tray"]
        center = torch.tensor(cfg["position_center_xy"])
        jitter = torch.tensor(cfg["position_jitter_xy"])
        def valid(xy):
            reach = torch.linalg.norm(xy, axis=1)
            ok = (reach >= rand["min_radius"]) & (reach <= rand["max_radius"])
            ok &= (xy[:, 0] >= rand["x_range"][0]) & (xy[:, 0] <= rand["x_range"][1])
            return ok & (xy[:, 1] >= rand["y_range"][0]) & (xy[:, 1] <= rand["y_range"][1])

        xy, ok = resample_rows(lambda: center + (torch.rand((n, 2)) * 2 - 1) * jitter, valid)
        if not ok.all():
            raise RuntimeError("could not sample a reachable tray position")
        return xy

    def _sample_object_xy(self, name, n, tray_xy, valid=None, required=True):
        """Return (n, 2) positions; with required=False, (positions, per-row validity) instead of raising."""
        rand = self.config["randomization"]
        cfg = rand[name]
        center = torch.tensor(cfg["position_center_xy"])
        jitter = torch.tensor(cfg["position_jitter_xy"])
        radius = self.bowl_radius if name == "bowl" else np.hypot(self.fork_length / 2, self.fork_width / 2)
        tray_gap = self.tray_half_size.cpu() + radius + rand["min_tray_clearance"]

        def ok(xy):
            reach = torch.linalg.norm(xy, axis=1)
            good = (reach >= rand["min_radius"]) & (reach <= rand["max_radius"])
            good &= (xy[:, 0] >= rand["x_range"][0]) & (xy[:, 0] <= rand["x_range"][1])
            good &= (xy[:, 1] >= rand["y_range"][0]) & (xy[:, 1] <= rand["y_range"][1])
            good &= ((xy - tray_xy).abs() >= tray_gap).any(dim=1)
            return good & valid(xy) if valid is not None else good

        xy, valid_rows = resample_rows(lambda: center + (torch.rand((n, 2)) * 2 - 1) * jitter, ok)
        if not required:
            return xy, valid_rows
        if not valid_rows.all():
            raise RuntimeError(f"could not sample valid {name} initial poses")
        return xy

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
        containment = self.config["containment"]
        fork_local = (self.bowl.pose.inv() * self.fork.pose).p
        fork_contained = (
            (torch.linalg.norm(fork_local[:, :2], axis=1) <= containment["radial_tolerance"])
            & (fork_local[:, 2] >= containment["local_z_range"][0])
            & (fork_local[:, 2] <= containment["local_z_range"][1])
        )
        fork_grasped = self.agent.is_grasping(self.fork)
        bowl_grasped = self.agent.is_grasping(self.bowl)
        fork_released = ~fork_grasped & (
            self.agent.finger_contact_force(self.fork) < tol["release_contact_force"]
        )
        bowl_released = ~bowl_grasped & (
            self.agent.finger_contact_force(self.bowl) < tol["release_contact_force"]
        )
        fork_static = self.is_static(self.fork, tol["linear_velocity"], tol["angular_velocity"])
        bowl_static = self.is_static(self.bowl, tol["linear_velocity"], tol["angular_velocity"])
        bowl_xy_error = torch.linalg.norm(self.bowl.pose.p[:, :2] - self.tray_xy, axis=1)
        bowl_goal_z = FRONT_TABLE_TOP_Z + self.tray_floor_thickness + self.bowl_half_height
        bowl_on_tray = (
            (bowl_xy_error <= tol["bowl_on_tray_position_tolerance"])
            & (torch.abs(self.bowl.pose.p[:, 2] - bowl_goal_z) <= tol["height_tolerance"])
        )
        fork_off_table = self.fork.pose.p[:, 2] < FRONT_TABLE_TOP_Z - tol["height_tolerance"]
        bowl_off_table = self.bowl.pose.p[:, 2] < FRONT_TABLE_TOP_Z - tol["height_tolerance"]
        return dict(
            is_grasped=fork_grasped | bowl_grasped,
            is_fork_grasped=fork_grasped,
            is_bowl_grasped=bowl_grasped,
            is_fork_released=fork_released,
            is_bowl_released=bowl_released,
            is_static=fork_static & bowl_static,
            is_fork_static=fork_static,
            is_bowl_static=bowl_static,
            is_fork_contained=fork_contained,
            is_bowl_on_tray=bowl_on_tray,
            fork_local_pos=fork_local,
            bowl_xy_error=bowl_xy_error,
            fork_off_table=fork_off_table,
            bowl_off_table=bowl_off_table,
            off_table=fork_off_table | bowl_off_table,
            reached_goal=fork_contained & fork_released,
            hold_ok=fork_contained & fork_released & fork_static,
        )

    def _after_control_step(self):
        super()._after_control_step()
        state = self._task_state()
        hold = self.config["success"]["stability_hold_steps"]
        self.ever_grasped_fork |= state["is_fork_grasped"]
        self.ever_grasped_bowl |= state["is_bowl_grasped"]
        fork_ok = state["is_fork_contained"] & state["is_fork_released"] & state["is_fork_static"]
        self.fork_hold_steps = torch.where(fork_ok, self.fork_hold_steps + 1, 0)
        self.stage_1_success |= self.fork_hold_steps >= hold
        self.transport_active |= self.stage_1_success & state["is_bowl_grasped"]
        self.fork_fell_out |= self.transport_active & ~self.stage_2_success & ~state["is_fork_contained"]
        bowl_ok = (
            state["is_bowl_on_tray"] & state["is_bowl_released"] & state["is_bowl_static"]
            & state["is_fork_contained"] & state["is_fork_released"] & state["is_fork_static"]
            & ~self.fork_fell_out
        )
        self.bowl_hold_steps = torch.where(bowl_ok, self.bowl_hold_steps + 1, 0)
        self.stage_2_success |= self.bowl_hold_steps >= hold
        released_attempt = self.ever_grasped_bowl & state["is_bowl_released"] & state["is_bowl_static"]
        self.misaligned_bowl |= (
            released_attempt & ~self.stage_2_success & ~state["is_bowl_on_tray"]
            & ~state["bowl_off_table"]
        )
        self.dropped_fork |= self.ever_grasped_fork & (
            state["fork_off_table"]
            | (~self.transport_active & ~self.stage_1_success & state["is_fork_released"]
               & state["is_fork_static"] & ~state["is_fork_contained"])
        )
        self.dropped_bowl |= self.ever_grasped_bowl & (
            state["bowl_off_table"]
            | (~self.stage_2_success & state["is_bowl_released"]
               & state["is_bowl_static"] & ~state["is_bowl_on_tray"])
        )

    def evaluate(self):
        state = self._task_state()
        success = (
            self.stage_1_success & self.stage_2_success & state["is_fork_contained"]
            & state["is_bowl_on_tray"] & ~self.fork_fell_out
        )
        timeout = (self.elapsed_steps >= self.config["episode"]["max_episode_steps"]) & ~(
            self.stage_1_success & self.stage_2_success
        )
        return dict(
            success=success,
            stage_1_success=self.stage_1_success.clone(),
            stage_2_success=self.stage_2_success.clone(),
            fork_fell_out_during_transport=self.fork_fell_out.clone(),
            dropped_fork=self.dropped_fork.clone(),
            dropped_bowl=self.dropped_bowl.clone(),
            misaligned_bowl_on_tray=self.misaligned_bowl.clone(),
            never_grasped_fork=~self.ever_grasped_fork,
            never_grasped_bowl=~self.ever_grasped_bowl,
            timeout=timeout,
            transport_active=self.transport_active.clone(),
            fork_hold_steps=self.fork_hold_steps.clone(),
            bowl_hold_steps=self.bowl_hold_steps.clone(),
            **state,
        )

    def _failures(self, state, success, timeout):
        return {}

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            tray = torch.zeros_like(self.bowl.pose.p)
            tray[:, :2] = self.tray_xy
            tray[:, 2] = FRONT_TABLE_TOP_Z + self.tray_floor_thickness
            obs.update(
                bowl_pose=self.bowl.pose.raw_pose,
                fork_pose=self.fork.pose.raw_pose,
                tray_pos=tray,
                fork_in_bowl_local_pos=info["fork_local_pos"],
                tcp_to_fork_pos=self.fork.pose.p - self.agent.tcp.pose.p,
                tcp_to_bowl_pos=self.bowl.pose.p - self.agent.tcp.pose.p,
                bowl_to_tray_pos=tray - self.bowl.pose.p,
            )
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        tcp = self.agent.tcp.pose.p
        fork_reach = 1 - torch.tanh(5 * torch.linalg.norm(self.fork.pose.p - tcp, axis=1))
        contain = 1 - torch.tanh(10 * torch.linalg.norm(info["fork_local_pos"][:, :2], axis=1))
        reward = fork_reach + info["is_fork_grasped"] * (1 + contain)
        stage_1 = info["stage_1_success"]
        bowl_reach = 1 - torch.tanh(5 * torch.linalg.norm(self.bowl.pose.p - tcp, axis=1))
        tray_place = 1 - torch.tanh(10 * info["bowl_xy_error"])
        reward[stage_1] = (4 + bowl_reach + info["is_bowl_grasped"] * (1 + tray_place))[stage_1]
        reward[info["stage_2_success"]] = 7
        reward[info["success"]] = 8
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        return self.compute_dense_reward(obs, action, info) / 8
