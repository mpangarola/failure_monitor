"""Primitive construction and observable, release-based completion for replacement tasks."""

import numpy as np
import sapien
import torch
from mani_skill.utils.structs.pose import Pose
from env.fr3_table_env import FRONT_TABLE_TOP_Z, rgba
from tasks.failure_env import FailureTaskEnv


def boxes(builder, parts, color):
    material = sapien.render.RenderMaterial(base_color=rgba(color))
    for half, center in parts:
        pose = sapien.Pose(p=center)
        builder.add_box_collision(pose=pose, half_size=half, density=500)
        builder.add_box_visual(pose=pose, half_size=half, material=material)


def actor(env, name, parts, color, static=False):
    b = env.scene.create_actor_builder()
    boxes(b, parts, color)
    b.initial_pose = sapien.Pose(p=[0, -2, 0.1])
    return b.build_kinematic(name=name) if static else b.build(name=name)


def place(env, obj, xy, z, idx):
    p = torch.tensor([*xy, FRONT_TABLE_TOP_Z + z], device=env.device).repeat(
        len(idx), 1
    )
    obj.set_pose(Pose.create_from_pq(p=p))
    obj.set_linear_velocity(torch.zeros_like(p))
    obj.set_angular_velocity(torch.zeros_like(p))


class ReplacementEnv(FailureTaskEnv):
    event_keys = ()

    def _track(self, state, step):
        self.stage_ever = torch.maximum(self.stage_ever, state["stage"])
        for key in self.event_keys:
            active = state[key]
            self.event_counts[key] = torch.where(active, self.event_counts[key] + 1, 0)
            first = self.event_onsets[key]
            self.event_onsets[key] = torch.where(
                (self.event_counts[key] >= 5) & (first < 0), step - 4, first
            )

    def evaluate(self):
        info = super().evaluate()
        info["stage_ever"] = self.stage_ever.clone()
        for key in self.event_keys:
            info[key + "_onset_step"] = self.event_onsets[key].clone()
        return info

    def _outcome(self, state, step):
        return (
            state["ready"],
            state["off_table"] | (step >= self.config["episode"]["max_episode_steps"]),
            step,
        )

    def _load_scene(self, options):
        super()._load_scene(options)
        self.stage_ever = torch.zeros(
            self.num_envs, dtype=torch.int32, device=self.device
        )

        self.event_counts = {
            key: torch.zeros_like(self.stage_ever) for key in self.event_keys
        }
        self.event_onsets = {
            key: torch.full_like(self.stage_ever, -1) for key in self.event_keys
        }

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        self.stage_ever[env_idx] = 0
        for key in self.event_keys:
            self.event_counts[key][env_idx] = 0
            self.event_onsets[key][env_idx] = -1

    def released(self, obj):
        return self.agent.finger_contact_force(obj) < 0.5

    def still(self, obj):
        return self.is_static(obj, 0.015, 0.3)

    def upright(self, obj):
        return obj.pose.to_transformation_matrix()[:, 2, 2] > np.cos(np.deg2rad(8))
