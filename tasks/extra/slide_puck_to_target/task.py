"""SlidePuckToTarget: one push with the closed gripper, then the puck slides freely and must stop on the target."""

import numpy as np
import sapien
import torch

from env.fr3_table_env import FRONT_TABLE_TOP_Z, load_task_config, rgba
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from tasks.failure_env import FailureTaskEnv, on_table, table_bounds

CONFIG = load_task_config(__file__)
UPRIGHT = sapien.Pose(q=[np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0])


@register_env("SlidePuckToTarget-v1", max_episode_steps=CONFIG["episode"]["max_episode_steps"])
class SlidePuckToTargetFR3Env(FailureTaskEnv):
    """Push the puck once so that it comes to rest with its center inside the target disc.

    Constructor kwargs:
        target_distance: puck-to-target distance, 0.10-0.45 m (default 0.25); the direction is random.
        push_angle_noise_deg: the scripted push is rotated by +-this angle, sign drawn per episode (default 0).
        push_speed_scale: multiplies the scripted release speed (default 1.0).

    push_end_step is the step the gripper loses contact with the puck. failure_onset_step is the first step of the final
    run of steps, after push_end_step, in which the predicted resting point (current position plus the Coulomb
    stopping distance along the current velocity, speed^2 / (2 mu g)) lies outside the target or off the table; it
    is set once the puck rests outside the target, leaves the table, or the episode times out.
    """

    config = CONFIG
    PARAMS = dict(target_distance=0.25, push_angle_noise_deg=0.0, push_speed_scale=1.0)

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        objects = self.config["objects"]
        self.puck_radius = objects["puck_radius"]
        self.puck_half_height = objects["puck_half_height"]
        self.target_radius = objects["target_radius"]
        table_material = sapien.physx.PhysxMaterial(objects["table_friction"], objects["table_friction"], 0.0)
        for body in self.front_table._bodies:
            for shape in body.get_collision_shapes():
                shape.set_physical_material(table_material)
        friction = (objects["puck_friction"] + objects["table_friction"]) / 2
        self.deceleration = 9.81 * friction
        builder = self.scene.create_actor_builder()
        material = sapien.physx.PhysxMaterial(objects["puck_friction"], objects["puck_friction"], 0.0)
        builder.add_cylinder_collision(UPRIGHT, radius=self.puck_radius, half_length=self.puck_half_height, material=material)
        builder.add_cylinder_visual(UPRIGHT, radius=self.puck_radius, half_length=self.puck_half_height,
                                    material=sapien.render.RenderMaterial(base_color=rgba(objects["puck_color"])))
        builder.initial_pose = sapien.Pose(p=[0.0, -1.0, 0.1])
        self.puck = builder.build(name="puck")
        for body in self.puck._bodies:
            body.angular_damping = objects["puck_angular_damping"]
        builder = self.scene.create_actor_builder()
        builder.add_cylinder_visual(UPRIGHT, radius=self.target_radius, half_length=5e-4,
                                    material=sapien.render.RenderMaterial(base_color=rgba(objects["target_color"])))
        builder.initial_pose = sapien.Pose(p=[0.0, -1.2, 0.1])
        self.target = builder.build_kinematic(name="target")
        flags = lambda dtype=torch.bool, fill=0: torch.full((self.num_envs,), fill, dtype=dtype, device=self.device)
        self.target_xy = torch.zeros((self.num_envs, 2), device=self.device)
        self.push_angle_offset = flags(torch.float32)
        self.in_contact = flags()
        self.contact_force = flags(torch.float32)
        self.push_end_step = flags(torch.int32, -1)
        self.outside_since = flags(torch.int32, -1)
        self.task_objects = ((self.puck, self.puck_radius), (self.target, self.target_radius))

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        rand = self.config["randomization"]
        b = len(env_idx)
        self.in_contact[env_idx] = False
        self.contact_force[env_idx] = 0.0
        self.push_end_step[env_idx] = -1
        self.outside_since[env_idx] = -1
        d = self.target_distance
        back = self.puck_radius + rand["push_clearance"]
        low, high = table_bounds(rand["table_margin"])
        target_xy, u, sign = torch.zeros((b, 2)), torch.zeros((b, 2)), torch.zeros(b)
        for row, index in enumerate(env_idx.tolist()):
            rng = self._batched_episode_rng[index]
            for _ in range(10000):
                phi = rng.uniform(-np.pi, np.pi)
                direction = np.array([np.cos(phi), np.sin(phi)])
                target = rng.uniform([rand["x_range"][0], rand["y_range"][0]], [rand["x_range"][1], rand["y_range"][1]])
                if self._push_fits(target, direction, d + back, low, high):
                    break
            else:
                raise RuntimeError(f"no room for a {d} m push; lower target_distance or relax the randomization config")
            target_xy[row], u[row] = torch.from_numpy(target), torch.from_numpy(direction)
            sign[row] = -1.0 if rng.uniform() < 0.5 else 1.0
        self.target_xy[env_idx] = target_xy.to(self.device)
        self.push_angle_offset[env_idx] = (sign * self.push_angle_noise_deg).to(self.device)
        with torch.device(self.device):
            target_p = torch.full((b, 3), FRONT_TABLE_TOP_Z + 5e-4)
            target_p[:, :2] = target_xy
            self.target.set_pose(Pose.create_from_pq(p=target_p))
            puck_p = torch.full((b, 3), FRONT_TABLE_TOP_Z + self.puck_half_height)
            puck_p[:, :2] = target_xy - u * d
            self.puck.set_pose(Pose.create_from_pq(p=puck_p))
            self.puck.set_linear_velocity(torch.zeros((b, 3)))
            self.puck.set_angular_velocity(torch.zeros((b, 3)))

    def _push_fits(self, target, u, length, low, high):
        """Target, puck and push start on the table, the start within reach, and the hand path clear of the base."""
        rand = self.config["randomization"]
        start = target - u * length
        points = np.stack([target, target - u * self.target_distance, start])
        if not ((points >= low) & (points <= high)).all():
            return False
        if not bool(self._table_clear(points[:2], [[self.target_radius] * 2, [self.puck_radius] * 2]).all()):
            return False
        if not rand["min_radius"] <= np.linalg.norm(start) <= rand["max_radius"]:
            return False
        if not rand["min_radius"] <= np.linalg.norm(target) <= rand["max_radius"]:
            return False
        t = np.clip(-(start @ u) / length, 0.0, 1.0)
        return np.linalg.norm(start + u * length * t) >= rand["min_radius"] - 0.05

    def _gripper_puck_force(self):
        force = torch.linalg.norm(self.scene.get_pairwise_contact_forces(self.agent.hand, self.puck), axis=1)
        return torch.maximum(force, self.agent.finger_contact_force(self.puck))

    def _after_simulation_step(self):
        # Pushing contact is intermittent within a control step, so keep the largest force over its substeps.
        super()._after_simulation_step()
        self.contact_force = torch.maximum(self.contact_force, self._gripper_puck_force())

    def predicted_rest(self, position, velocity):
        """Coulomb stopping point: position + v_hat * |v|^2 / (2 a)."""
        return position + velocity * (torch.linalg.norm(velocity, axis=1, keepdim=True) / (2 * self.deceleration))

    def _measure(self):
        physics = self.config["physics"]
        p = self.puck.pose.p
        v = self.puck.linear_velocity[:, :2]
        contact = torch.maximum(self.contact_force, self._gripper_puck_force())
        rest = self.predicted_rest(p[:, :2], v)
        off_table = (p[:, 2] < FRONT_TABLE_TOP_Z + self.puck_half_height - physics["off_table_drop"]) | ~on_table(p[:, :2])
        return dict(
            puck_xy=p[:, :2],
            puck_velocity=v,
            puck_speed=torch.linalg.norm(v, axis=1),
            puck_to_target_dist=torch.linalg.norm(p[:, :2] - self.target_xy, axis=1),
            predicted_rest_dist=torch.linalg.norm(rest - self.target_xy, axis=1),
            predicted_rest_on_table=on_table(rest),
            gripper_puck_contact=contact > physics["contact_force"],
            push_end_step=self.push_end_step.clone(),
            push_angle_offset_deg=self.push_angle_offset.clone(),
            off_table=off_table,
        )

    def _track(self, state, step):
        self.contact_force[:] = 0.0
        contact = state["gripper_puck_contact"]
        self.push_end_step = torch.where(self.in_contact & ~contact, step, self.push_end_step)
        self.in_contact = contact
        state["push_end_step"] = self.push_end_step.clone()
        sliding = (self.push_end_step >= 0) & ~contact
        outside = (state["predicted_rest_dist"] > self.target_radius) | ~state["predicted_rest_on_table"] | state["off_table"]
        self.outside_since = torch.where(
            sliding & outside, torch.where(self.outside_since >= 0, self.outside_since, step), -1
        )

    def _outcome(self, state, step):
        at_rest = (self.push_end_step >= 0) & ~self.in_contact & (state["puck_speed"] < self.config["physics"]["rest_speed"])
        inside = state["puck_to_target_dist"] <= self.target_radius
        timeout = step >= self.config["episode"]["max_episode_steps"]
        fail = (at_rest & ~inside) | state["off_table"] | (timeout & ~(at_rest & inside))
        return at_rest & inside, fail, torch.where(self.outside_since >= 0, self.outside_since, step)
