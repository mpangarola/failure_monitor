"""Two-stage transport: load a blue cube onto a graspable plate, then lift and carry both to a red zone."""

import numpy as np
import sapien
import torch

from env.fr3_table_env import FRONT_TABLE_TOP_Z, load_task_config, rgba
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.actor import Actor
from mani_skill.utils.structs.pose import Pose
from tasks.failure_env import FailureTaskEnv, on_table

CONFIG = load_task_config(__file__)


@register_env("LoadAndMovePlate-v1", max_episode_steps=CONFIG["episode"]["max_episode_steps"])
class LoadAndMovePlateFR3Env(FailureTaskEnv):
    """The plate, the zone and the cube (position and yaw) are placed at random every episode; the plate's inner
    floor friction is the sampled physical parameter.

    friction_range=(low, high) samples one effective coefficient per episode.
    reset(options={"block_plate_friction": value}) overrides it, also per environment.
    A block loss is terminal only after it has rested on the plate and transport has begun.
    """

    config = CONFIG
    PARAMS = dict(friction_range=(0.5, 1.0))

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        cfg = self.config["objects"]
        plate = cfg["plate"]
        self.block_half_size = cfg["block_half_size"]
        self.plate_radius = plate["radius"]
        self.plate_inner_radius = plate["radius"] - plate["wall_thickness"]
        self.plate_half_height = plate["half_height"]
        self.plate_floor = plate["bottom_thickness"]
        self.zone_radius = cfg["zone_radius"]
        self.floor_materials = []
        plates, blocks = [], []
        upright = sapien.Pose(q=[np.sqrt(0.5), 0, np.sqrt(0.5), 0])
        for index in range(self.num_envs):
            fixed_mat = sapien.physx.PhysxMaterial(1.0, 1.0, 0.0)
            floor_mat = sapien.physx.PhysxMaterial(1.0, 1.0, 0.0)
            builder = self.scene.create_actor_builder()
            visual = sapien.render.RenderMaterial(base_color=rgba(plate["color"]))
            bottom_pose = sapien.Pose(p=[0, 0, -self.plate_half_height + self.plate_floor / 4], q=upright.q)
            builder.add_cylinder_collision(pose=bottom_pose, radius=self.plate_radius,
                                           half_length=self.plate_floor / 4, material=fixed_mat,
                                           density=plate["density"])
            top_pose = sapien.Pose(p=[0, 0, -self.plate_half_height + 3 * self.plate_floor / 4], q=upright.q)
            builder.add_cylinder_collision(pose=top_pose, radius=self.plate_inner_radius,
                                           half_length=self.plate_floor / 4, material=floor_mat,
                                           density=plate["density"])
            builder.add_cylinder_visual(pose=bottom_pose, radius=self.plate_radius,
                                        half_length=self.plate_floor / 4, material=visual)
            builder.add_cylinder_visual(pose=top_pose, radius=self.plate_inner_radius,
                                        half_length=self.plate_floor / 4, material=visual)
            n = plate["wall_segments"]
            segment_half = (self.plate_radius - plate["wall_thickness"] / 2) * np.tan(np.pi / n)
            for angle in np.linspace(0, 2 * np.pi, n, endpoint=False):
                pose = sapien.Pose(
                    p=[(self.plate_radius - plate["wall_thickness"] / 2) * np.cos(angle),
                       (self.plate_radius - plate["wall_thickness"] / 2) * np.sin(angle), 0],
                    q=[np.cos(angle / 2), 0, 0, np.sin(angle / 2)],
                )
                size = [plate["wall_thickness"] / 2, segment_half, self.plate_half_height]
                builder.add_box_collision(pose=pose, half_size=size, material=fixed_mat, density=plate["density"])
                builder.add_box_visual(pose=pose, half_size=size, material=visual)
            builder.initial_pose = sapien.Pose(p=[0.3 * index, -1.5, 0.1])
            builder.set_scene_idxs([index])
            plates.append(builder.build(name=f"plate_{index}"))
            self.floor_materials.append(floor_mat)

            builder = self.scene.create_actor_builder()
            size = [self.block_half_size] * 3
            builder.add_box_collision(half_size=size, material=fixed_mat)
            builder.add_box_visual(half_size=size,
                                   material=sapien.render.RenderMaterial(base_color=rgba(cfg["block_color"])))
            builder.initial_pose = sapien.Pose(p=[0.3 * index, -2, 0.1])
            builder.set_scene_idxs([index])
            blocks.append(builder.build(name=f"block_{index}"))
        self.plate = Actor.merge(plates, "plate")
        self.block = Actor.merge(blocks, "block")
        builder = self.scene.create_actor_builder()
        builder.add_cylinder_visual(pose=upright, radius=self.zone_radius, half_length=0.0005,
                                    material=sapien.render.RenderMaterial(base_color=rgba(cfg["zone_color"])))
        builder.initial_pose = sapien.Pose(p=[0.0, -2.5, FRONT_TABLE_TOP_Z + 0.001])
        self.zone = builder.build_kinematic(name="red_zone")
        self.zone_xy = torch.zeros((self.num_envs, 2), device=self.device)
        self.plate_start_xy = torch.zeros((self.num_envs, 2), device=self.device)
        flags = lambda dtype=torch.bool, value=0: torch.full((self.num_envs,), value, dtype=dtype, device=self.device)
        self.block_plate_friction = flags(torch.float32)
        self.block_loaded = flags()
        self.transport_started = flags()
        self.lost_steps = flags(torch.int32)
        self.lost_onset = flags(torch.int32, -1)
        self.failure_reason = flags(torch.int32)
        self.task_objects = ((self.block, np.sqrt(2) * self.block_half_size), (self.plate, self.plate_radius))

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        low, high = self.friction_range
        if not (0 <= low <= high):
            raise ValueError("friction_range must satisfy 0 <= low <= high")
        friction = self._uniform(env_idx, low, high)
        for row, (index, override) in enumerate(zip(env_idx.tolist(), self._option(options, "block_plate_friction", env_idx))):
            if override is not None:
                friction[row] = float(override)
            if not np.isfinite(float(friction[row])) or friction[row] < 0:
                raise ValueError("block_plate_friction must be finite and nonnegative")
            material = self.floor_materials[index]
            material.static_friction = material.dynamic_friction = float(friction[row])
        self.block_plate_friction[env_idx] = friction.to(self.device)
        self.block_loaded[env_idx] = False
        self.transport_started[env_idx] = False
        self.lost_steps[env_idx] = 0
        self.lost_onset[env_idx] = -1
        self.failure_reason[env_idx] = 0
        rand = self.config["randomization"]
        b = len(env_idx)
        dist = lambda xy, other: torch.linalg.norm(xy - other, axis=1)
        plate_xy = self._sample_workspace_xy(env_idx, valid=lambda xy, idx: self._table_clear(xy, self.plate_radius))
        zone_xy = self._sample_workspace_xy(env_idx, valid=lambda xy, idx: self._table_clear(xy, self.zone_radius) & (
            dist(xy, plate_xy[idx]) >= rand["min_plate_zone_distance"]))
        block_xy = self._sample_workspace_xy(env_idx, valid=lambda xy, idx: self._table_clear(
            xy, np.sqrt(2) * self.block_half_size) & (dist(xy, plate_xy[idx]) >= rand["min_cube_plate_distance"]) & (
            dist(xy, zone_xy[idx]) >= rand["min_cube_zone_distance"]))
        self.zone_xy[env_idx] = zone_xy.to(self.device)
        self.plate_start_xy[env_idx] = plate_xy.to(self.device)
        with torch.device(self.device):
            pose = lambda xy, z: torch.cat([xy.to(self.device), torch.full((b, 1), z)], dim=1)
            self.plate.set_pose(Pose.create_from_pq(p=pose(plate_xy, FRONT_TABLE_TOP_Z + self.plate_half_height)))
            self.block.set_pose(Pose.create_from_pq(p=pose(block_xy, FRONT_TABLE_TOP_Z + self.block_half_size),
                                                    q=self._yaw_quaternions(env_idx, np.deg2rad(rand["cube_yaw_half_range_degrees"]))))
            self.zone.set_pose(Pose.create_from_pq(p=pose(zone_xy, FRONT_TABLE_TOP_Z + 0.001)))
            for actor in (self.plate, self.block):
                actor.set_linear_velocity(torch.zeros((b, 3)))
                actor.set_angular_velocity(torch.zeros((b, 3)))

    def _measure(self):
        tol = self.config["success"]
        local = (self.plate.pose.inv() * self.block.pose).p
        floor_z = -self.plate_half_height + self.plate_floor
        expected_z = floor_z + self.block_half_size
        block_on_plate = (
            torch.linalg.norm(local[:, :2], dim=1) + np.sqrt(2) * self.block_half_size
            <= self.plate_inner_radius - tol["block_inside_margin"]
        ) & ((local[:, 2] - expected_z).abs() <= tol["block_height_tolerance"])
        contact = torch.linalg.norm(self.scene.get_pairwise_contact_forces(self.block, self.plate), dim=1)
        block_on_plate &= contact > self.config["contact"]["force_threshold"]
        plate_xy = self.plate.pose.p[:, :2]
        plate_in_zone = (torch.linalg.norm(plate_xy - self.zone_xy, dim=1) + self.plate_radius
                         <= self.zone_radius - tol["zone_margin"])
        plate_on_table = (self.plate.pose.p[:, 2] - FRONT_TABLE_TOP_Z - self.plate_half_height).abs() <= tol["plate_height_tolerance"]
        grasped = self.agent.is_grasping(self.plate)
        released = ~grasped & (self.agent.finger_contact_force(self.plate) < tol["release_contact_force"])
        static = self.is_static(self.plate, tol["linear_velocity"], tol["angular_velocity"]) & self.is_static(
            self.block, tol["linear_velocity"], tol["angular_velocity"])
        return dict(
            block_plate_friction=self.block_plate_friction.clone(), block_on_plate=block_on_plate,
            block_loaded=self.block_loaded.clone(), transport_started=self.transport_started.clone(),
            block_plate_offset=torch.linalg.norm(local[:, :2], dim=1), plate_to_zone_dist=torch.linalg.norm(plate_xy - self.zone_xy, dim=1),
            plate_in_zone=plate_in_zone, plate_on_table=plate_on_table,
            plate_grasped=grasped, is_released=released, is_static=static,
            block_off_table=(self.block.pose.p[:, 2] < FRONT_TABLE_TOP_Z - 0.01) | ~on_table(self.block.pose.p[:, :2]),
            plate_off_table=(self.plate.pose.p[:, 2] < FRONT_TABLE_TOP_Z - 0.01) | ~on_table(plate_xy),
            failure_reason=self.failure_reason.clone(),
        )

    def _track(self, state, step):
        # A stable placement establishes the first stage; a brief contact while passing over the plate does not.
        loaded = state["block_on_plate"] & self.is_static(self.block, self.config["success"]["linear_velocity"],
                                                          self.config["success"]["angular_velocity"])
        self.block_loaded |= loaded
        plate_departed = torch.linalg.norm(self.plate.pose.p[:, :2] - self.plate_start_xy, dim=1) > 0.015
        self.transport_started |= self.block_loaded & (state["plate_grasped"] | plate_departed | ~state["plate_on_table"])
        missing = self.transport_started & ~state["block_on_plate"]
        self.lost_onset = torch.where(missing & (self.lost_steps == 0), step, self.lost_onset)
        self.lost_steps = torch.where(missing, self.lost_steps + 1, 0)

    def _outcome(self, state, step):
        ready = self.block_loaded & self.transport_started & state["block_on_plate"] & state["plate_in_zone"] & (
            state["plate_on_table"] & state["is_released"] & state["is_static"])
        lost = self.lost_steps >= self.config["contact"]["lost_debounce_steps"]
        off_table = state["block_off_table"] | state["plate_off_table"]
        timeout = (step >= self.config["episode"]["max_episode_steps"]) & ~(
            ready & (self.success_hold + 1 >= self.config["success"]["hold_steps"]))
        fail = lost | off_table | timeout
        self.failure_reason = torch.where((self.failure_reason == 0) & off_table, 2,
                                          torch.where((self.failure_reason == 0) & lost, 1,
                                                      torch.where((self.failure_reason == 0) & timeout, 3, self.failure_reason)))
        state["failure_reason"] = self.failure_reason.clone()
        onset = torch.where(lost & ~off_table, self.lost_onset, step)
        return ready, fail, onset

    def _get_obs_extra(self, info):
        obs = super()._get_obs_extra(info)
        if self.obs_mode_struct.use_state:
            obs.update(block_pose=self.block.pose.raw_pose, plate_pose=self.plate.pose.raw_pose,
                       zone_xy=self.zone_xy.clone())
        return obs
