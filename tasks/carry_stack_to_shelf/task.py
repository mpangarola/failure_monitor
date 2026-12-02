"""CarryStackToShelf: carry a box with a loose cube on top to a raised shelf without the cube sliding off."""

import numpy as np
import sapien
import torch

from env.fr3_table_env import FRONT_TABLE_TOP_Z, load_task_config, rgba
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.actor import Actor
from mani_skill.utils.structs.pose import Pose
from tasks.failure_env import FailureTaskEnv

CONFIG = load_task_config(__file__)


@register_env("CarryStackToShelf-v1", max_episode_steps=CONFIG["episode"]["max_episode_steps"])
class CarryStackToShelfFR3Env(FailureTaskEnv):
    """Move the box onto the shelf, release it, and keep the small cube resting on the box the whole time.

    Constructor kwargs:
        top_cube_size: edge of the loose cube on the box, 0.01-0.06 m; default None samples it per episode from
            randomization.top_cube_size. The shelf height is sampled per episode from randomization.shelf_height
            (the scene is rebuilt at every reset).
        friction_range: (low, high) friction between the loose cube and the box, sampled uniformly per episode; both
            materials get the value, so it is the effective contact friction. reset(options={"top_cube_friction": x})
            overrides the sample (a scalar or one value per env).
        carry_speed_scale: speed multiplier the scripted solver applies while carrying the box (default 1.0).

    failure_onset_step is the first step of the last run of debounce_steps or more steps in which the cube is not in
    contact with the box's top face.
    """

    config = CONFIG
    # Friction 0.25-1.0: the scripted carry keeps the cube on the box over the whole range (8/8 demos at 0.25), so the
    # demos do not depend on it, while a faster or jerkier policy loses the cube on a slippery box.
    PARAMS = dict(top_cube_size=None, friction_range=(0.25, 1.0), carry_speed_scale=1.0)

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("reconfiguration_freq", 1)
        super().__init__(*args, **kwargs)

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        objects, rand = self.config["objects"], self.config["randomization"]
        self.box_half_size = objects["box_half_size"]
        hx, hy = objects["shelf_half_size_xy"]
        sizes, heights = [], []
        for index in range(self.num_envs):
            rng = self._batched_episode_rng[index]
            sizes.append(self.top_cube_size or float(rng.uniform(*rand["top_cube_size"])))
            heights.append(float(rng.uniform(*rand["shelf_height"])))
        self.top_half_size = torch.tensor(sizes, device=self.device) / 2
        self.shelf_height = torch.tensor(heights, device=self.device)
        self.box_materials, self.top_materials, boxes, tops, shelves = [], [], [], [], []
        for index in range(self.num_envs):
            for half, color, name, materials, parts in (
                (self.box_half_size, objects["box_color"], "box", self.box_materials, boxes),
                (sizes[index] / 2, objects["top_cube_color"], "top_cube", self.top_materials, tops),
            ):
                material = sapien.physx.PhysxMaterial(1.0, 1.0, 0.0)
                builder = self.scene.create_actor_builder()
                builder.add_box_collision(half_size=[half] * 3, material=material)
                builder.add_box_visual(half_size=[half] * 3, material=sapien.render.RenderMaterial(base_color=rgba(color)))
                builder.initial_pose = sapien.Pose(p=[0.3 * index, -1.0 - (name == "box"), 0.1])
                builder.set_scene_idxs([index])
                parts.append(builder.build(name=f"{name}_{index}"))
                materials.append(material)
            builder = self.scene.create_actor_builder()
            half, center = [hx, hy, heights[index] / 2], sapien.Pose(p=[0.0, 0.0, heights[index] / 2])
            builder.add_box_collision(center, half_size=half)
            builder.add_box_visual(center, half_size=half,
                                   material=sapien.render.RenderMaterial(base_color=rgba(objects["shelf_color"])))
            builder.initial_pose = sapien.Pose(p=[0.3 * index, -2.0, 0.1])
            builder.set_scene_idxs([index])
            shelves.append(builder.build_kinematic(name=f"shelf_{index}"))
        self.box = Actor.merge(boxes, "box")
        self.top_cube = Actor.merge(tops, "top_cube")
        self.shelf = Actor.merge(shelves, "shelf")
        self.shelf_half_size = torch.tensor([hx, hy], device=self.device)
        self.shelf_top_z = FRONT_TABLE_TOP_Z + self.shelf_height
        self.shelf_xy = torch.zeros((self.num_envs, 2), device=self.device)
        self.top_cube_friction = torch.zeros(self.num_envs, device=self.device)
        self.lost_steps = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        self.robot_touched_top_cube = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.task_objects = ((self.box, np.sqrt(2) * self.box_half_size), (self.shelf, float(np.hypot(hx, hy))))

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        rand = self.config["randomization"]
        b = len(env_idx)
        self.lost_steps[env_idx] = 0
        self.robot_touched_top_cube[env_idx] = False
        box_low, box_high = rand["box_radius"]
        box_xy = self._sample_workspace_xy(env_idx, valid=lambda xy, idx: self._table_clear(xy, np.sqrt(2) * self.box_half_size) & (
            (torch.linalg.norm(xy, axis=1) >= box_low) & (torch.linalg.norm(xy, axis=1) <= box_high)))
        shelf_xy = self._sample_workspace_xy(
            env_idx, valid=lambda xy, idx: self._table_clear(xy, self.shelf_half_size.cpu())
            & (torch.linalg.norm(xy - box_xy[idx], axis=1) >= rand["min_box_shelf_distance"]),
        )
        friction = self._uniform(env_idx, *self.friction_range)
        offset_r = rand["top_cube_max_offset"] * torch.sqrt(self._uniform(env_idx, 0.0, 1.0))
        offset_a = self._uniform(env_idx, -np.pi, np.pi)
        box_q = self._yaw_quaternions(env_idx, np.deg2rad(rand["box_yaw_half_range_degrees"]))
        top_q = self._yaw_quaternions(env_idx, np.deg2rad(rand["top_cube_yaw_half_range_degrees"]))
        overrides = self._option(options, "top_cube_friction", env_idx)
        for row, (index, value) in enumerate(zip(env_idx.tolist(), overrides)):
            if value is not None:
                friction[row] = float(value)
            for material in (self.box_materials[index], self.top_materials[index]):
                material.static_friction = material.dynamic_friction = float(friction[row])
        self.top_cube_friction[env_idx] = friction.to(self.device)
        self.shelf_xy[env_idx] = shelf_xy.to(self.device)
        with torch.device(self.device):
            shelf_p = torch.full((b, 3), FRONT_TABLE_TOP_Z)
            shelf_p[:, :2] = shelf_xy
            self.shelf.set_pose(Pose.create_from_pq(p=shelf_p))
            box_p = torch.full((b, 3), FRONT_TABLE_TOP_Z + self.box_half_size)
            box_p[:, :2] = box_xy
            self.box.set_pose(Pose.create_from_pq(p=box_p, q=box_q))
            top_p = box_p.clone()
            top_p[:, 0] += (offset_r * torch.cos(offset_a)).to(self.device)
            top_p[:, 1] += (offset_r * torch.sin(offset_a)).to(self.device)
            top_p[:, 2] += self.box_half_size + self.top_half_size[env_idx]
            self.top_cube.set_pose(Pose.create_from_pq(p=top_p, q=top_q))
        self._place_distractors(env_idx)

    def _measure(self):
        tol = self.config["success"]
        contact = self.config["contact"]
        h, t = self.box_half_size, self.top_half_size
        local = (self.box.pose.inv() * self.top_cube.pose).p
        force = torch.linalg.norm(self.scene.get_pairwise_contact_forces(self.top_cube, self.box), axis=1)
        over_face = (local[:, :2].abs() <= h + 0.003).all(dim=1) & (local[:, 2] >= h + t - contact["on_top_tolerance"])
        top_cube_on_box = (force > contact["force_threshold"]) & over_face
        shelf_local = self.box.pose.p[:, :2] - self.shelf_xy
        box_on_shelf = (shelf_local.abs() <= self.shelf_half_size - tol["shelf_margin"]).all(dim=1) & (
            (self.box.pose.p[:, 2] - self.shelf_top_z - h).abs() <= tol["height_tolerance"]
        )
        grasped = self.agent.is_grasping(self.box)
        released = ~grasped & (self.agent.finger_contact_force(self.box) < tol["release_contact_force"])
        static = self.is_static(self.box, tol["linear_velocity"], tol["angular_velocity"]) & self.is_static(
            self.top_cube, tol["linear_velocity"], tol["angular_velocity"]
        )
        return dict(
            top_cube_friction=self.top_cube_friction.clone(),
            top_cube_size=2 * self.top_half_size,
            shelf_height=self.shelf_height.clone(),
            top_cube_on_box=top_cube_on_box,
            top_cube_offset=torch.linalg.norm(local[:, :2], axis=1),
            box_on_shelf=box_on_shelf,
            is_grasped=grasped,
            is_released=released,
            is_static=static,
            robot_touched_top_cube=self.robot_touched_top_cube.clone(),
        )

    def _track(self, state, step):
        for link in (self.agent.hand, self.agent.left_finger, self.agent.right_finger):
            force = torch.linalg.norm(self.scene.get_pairwise_contact_forces(link, self.top_cube), axis=1)
            self.robot_touched_top_cube |= force > self.config["contact"]["force_threshold"]
        self.lost_steps = torch.where(state["top_cube_on_box"], 0, self.lost_steps + 1)

    def _outcome(self, state, step):
        ready = state["box_on_shelf"] & state["is_released"] & state["top_cube_on_box"] & state["is_static"]
        fail = self.lost_steps >= self.config["contact"]["debounce_steps"]
        return ready, fail, step - self.lost_steps + 1
