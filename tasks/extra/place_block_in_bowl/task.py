"""PlaceBlockInBowl: pick a cube and place it in a bowl, optionally shifting the cube just before the grasp closes."""

import numpy as np
import sapien
import torch

from env.fr3_table_env import FRONT_TABLE_TOP_Z, load_task_config, rgba
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from tasks.failure_env import FailureTaskEnv, on_table, table_bounds
from tasks.extra.tableware import build_bowl

CONFIG = load_task_config(__file__)


@register_env("PlaceBlockInBowl-v1", max_episode_steps=CONFIG["episode"]["max_episode_steps"])
class PlaceBlockInBowlFR3Env(FailureTaskEnv):
    """Leave the cube at rest inside the bowl.

    Constructor kwargs:
        displacement: horizontal shift of the cube in meters, 0.0-0.05 (default 0.04).
        displacement_prob: probability that an episode is perturbed (default 0.0, drawn from the episode seed);
            reset(options={"displace": bool}) forces it.
        displacement_lead_steps: the scripted solver closes the gripper this many steps after the shift (default 3).

    The shift happens at reset(options={"displace_step": t}), so the cube first appears moved in observation t, or
    otherwise on the first step the open gripper surrounds the cube. Its direction is random but keeps the cube off
    the open fingers. failure_onset_step is the step the gripper finishes closing (finger width settles) on nothing;
    for a cube grasped and then lost, the step the grasp was lost.
    """

    config = CONFIG
    PARAMS = dict(displacement=0.04, displacement_prob=0.0, displacement_lead_steps=3)

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        objects = self.config["objects"]
        self.cube_half_size = objects["cube_half_size"]
        self.cube = actors.build_cube(self.scene, half_size=self.cube_half_size, color=rgba(objects["cube_color"]),
                                      name="cube", initial_pose=sapien.Pose(p=[0.0, -1.0, 0.1]))
        bowl = objects["bowl"]
        self.bowl = build_bowl(self.scene, bowl)
        self.bowl_radius = bowl["radius"]
        self.bowl_inner_radius = bowl["radius"] - bowl["wall_thickness"]
        self.bowl_half_height = bowl["half_height"]
        self.bowl_floor = bowl["bottom_thickness"]
        flags = lambda dtype=torch.bool, fill=0: torch.full((self.num_envs,), fill, dtype=dtype, device=self.device)
        self.displace = flags()
        self.displace_step = flags(torch.int32, -1)
        self.displace_draw = torch.zeros((self.num_envs, 2), device=self.device)
        self.cube_displaced = flags()
        self.ever_grasped = flags()
        self.was_grasped = flags()
        self.grasp_lost_step = flags(torch.int32, -1)
        self.closed_empty_step = flags(torch.int32, -1)
        self.last_width = flags(torch.float32)
        self.task_objects = ((self.cube, np.sqrt(2) * self.cube_half_size), (self.bowl, self.bowl_radius))

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        rand = self.config["randomization"]
        b = len(env_idx)
        for flag in (self.cube_displaced, self.ever_grasped, self.was_grasped):
            flag[env_idx] = False
        self.grasp_lost_step[env_idx] = -1
        self.closed_empty_step[env_idx] = -1
        self.last_width[env_idx] = self.gripper_width()[env_idx]
        low, high = (torch.tensor(v, dtype=torch.float32) for v in table_bounds(rand["table_margin"]))
        inside = lambda xy, _idx: ((xy >= low) & (xy <= high)).all(dim=1)
        cube_xy = self._sample_workspace_xy(env_idx, valid=inside)
        bowl_xy = self._sample_workspace_xy(env_idx, valid=lambda xy, idx: inside(xy, idx) & (
            torch.linalg.norm(xy - cube_xy[idx], axis=1) >= rand["min_object_distance"]))
        draw = self._uniform(env_idx, -1.0, 1.0, (3,))
        forced = self._option(options, "displace", env_idx)
        displace = (draw[:, 2] + 1) / 2 < self.displacement_prob
        displace = torch.tensor([bool(f) if f is not None else bool(d) for f, d in zip(forced, displace)])
        steps = self._option(options, "displace_step", env_idx, -1)
        self.displace[env_idx] = displace.to(self.device)
        self.displace_step[env_idx] = torch.tensor([int(s) for s in steps], dtype=torch.int32, device=self.device)
        self.displace_draw[env_idx] = draw[:, :2].to(self.device)
        with torch.device(self.device):
            cube_p = torch.full((b, 3), FRONT_TABLE_TOP_Z + self.cube_half_size)
            cube_p[:, :2] = cube_xy
            self.cube.set_pose(Pose.create_from_pq(p=cube_p, q=self._yaw_quaternions(env_idx, np.deg2rad(rand["yaw_half_range_degrees"]))))
            bowl_p = torch.full((b, 3), FRONT_TABLE_TOP_Z + self.bowl_half_height)
            bowl_p[:, :2] = bowl_xy
            self.bowl.set_pose(Pose.create_from_pq(p=bowl_p))

    def gripper_width(self):
        return self.agent.robot.get_qpos()[:, 7:9].sum(dim=1)

    def _before_control_step(self):
        super()._before_control_step()
        cfg = self.config["displacement"]
        due = self.displace & ~self.cube_displaced
        if not due.any():
            return
        tcp, cube = self.agent.tcp.pose, self.cube.pose
        scripted = self.displace_step >= 0
        surrounded = ((tcp.p[:, :2] - cube.p[:, :2]).norm(dim=1) <= cfg["trigger_xy"]) & (
            (tcp.p[:, 2] - cube.p[:, 2]).abs() <= cfg["trigger_z"]) & (self.gripper_width() > 2 * self.cube_half_size + 0.02)
        fire = due & torch.where(scripted, self.elapsed_steps + 1 == self.displace_step, surrounded)
        if not fire.any():
            return
        # Shift mostly across the finger axis (hand y), never into the open fingers, away from the bowl.
        fingers = tcp.to_transformation_matrix()[:, :3, 1]
        fingers = torch.nn.functional.normalize(fingers[:, :2], dim=1)
        normal = torch.stack([-fingers[:, 1], fingers[:, 0]], dim=1) * torch.where(self.displace_draw[:, :1] < 0, -1.0, 1.0)
        along = torch.clamp(torch.full_like(self.displace_draw[:, 1], cfg["max_along_fingers"] / max(self.displacement, 1e-9)), max=1.0)
        sin = self.displace_draw[:, 1] * along
        shift = (normal * torch.sqrt(1 - sin**2)[:, None] + fingers * sin[:, None]) * self.displacement
        new_xy = cube.p[:, :2] + shift
        near_bowl = (new_xy - self.bowl.pose.p[:, :2]).norm(dim=1) < self.bowl_radius + cfg["bowl_clearance"]
        new_xy = torch.where(near_bowl[:, None], cube.p[:, :2] - shift, new_xy)
        p = cube.p.clone()
        p[:, :2] = torch.where(fire[:, None], new_xy, cube.p[:, :2])
        self.cube.set_pose(Pose.create_from_pq(p=p, q=cube.q))
        self.cube.set_linear_velocity(torch.where(fire[:, None], 0.0, self.cube.linear_velocity))
        self.cube_displaced |= fire
        if self.gpu_sim_enabled:
            self.scene._gpu_apply_all()

    def _measure(self):
        tol = self.config["success"]
        h = self.cube_half_size
        cube_xy, cube_z = self.cube.pose.p[:, :2], self.cube.pose.p[:, 2]
        to_bowl = torch.linalg.norm(cube_xy - self.bowl.pose.p[:, :2], axis=1)
        bowl_bottom = self.bowl.pose.p[:, 2] - self.bowl_half_height
        in_bowl = (to_bowl <= self.bowl_inner_radius - tol["inside_margin"]) & (
            cube_z <= bowl_bottom + 2 * self.bowl_half_height + h) & (cube_z >= bowl_bottom)
        grasped = self.agent.is_grasping(self.cube)
        released = ~grasped & (self.agent.finger_contact_force(self.cube) < tol["release_contact_force"])
        return dict(
            is_grasped=grasped,
            is_released=released,
            is_static=self.is_static(self.cube, tol["linear_velocity"], tol["angular_velocity"]),
            cube_displaced=self.cube_displaced.clone(),
            cube_in_bowl=in_bowl,
            cube_to_bowl_dist=to_bowl,
            gripper_width=self.gripper_width(),
            tcp_pose=self.agent.tcp.pose.raw_pose,
            off_table=(cube_z < FRONT_TABLE_TOP_Z + h - 0.01) | ~on_table(cube_xy),
        )

    def _track(self, state, step):
        grasped, width = state["is_grasped"], state["gripper_width"]
        self.grasp_lost_step = torch.where(self.was_grasped & ~grasped, step, self.grasp_lost_step)
        self.ever_grasped |= grasped
        self.was_grasped = grasped
        settled = (width - self.last_width).abs() < self.config["physics"]["settle_width_change"]
        empty = settled & ~grasped & (width < 2 * self.cube_half_size - 0.01) & (self.closed_empty_step < 0)
        self.closed_empty_step = torch.where(empty & ~self.ever_grasped, step, self.closed_empty_step)
        self.last_width = width

    def _outcome(self, state, step):
        resting = state["is_released"] & state["is_static"]
        dropped = self.ever_grasped & resting & ~state["cube_in_bowl"] & ~state["is_grasped"]
        timeout = step >= self.config["episode"]["max_episode_steps"]
        ready = state["cube_in_bowl"] & resting
        fail = (self.closed_empty_step >= 0) | dropped | state["off_table"] | (timeout & ~ready)
        onset = torch.where(self.closed_empty_step >= 0, self.closed_empty_step,
                            torch.where(self.grasp_lost_step >= 0, self.grasp_lost_step, step))
        return ready, fail, onset
