"""Shared base for the failure-labelled FR3 tasks: variation kwargs, a human render camera, and online onset labels."""

import numpy as np
import sapien
import torch

from env.fr3_table_env import CONFIG as ENV_CONFIG, FRONT_TABLE_TOP_Z, FR3TableEnv, FR3TaskEnv, rgba
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils

FRONT_TABLE = ENV_CONFIG["tables"]["front"]
RENDER_SIZE = 512
PALETTE = ("red", "green", "blue", "yellow", "orange", "purple")


def table_bounds(margin):
    """(low, high) xy corners of the front table top shrunk by margin."""
    center = np.asarray(FRONT_TABLE["position"][:2])
    half = np.asarray(FRONT_TABLE["top_half_size"][:2]) - margin
    return center - half, center + half


def on_table(xy, margin=0.0):
    low, high = table_bounds(margin)
    low, high = torch.as_tensor(low, device=xy.device), torch.as_tensor(high, device=xy.device)
    return ((xy >= low) & (xy <= high)).all(dim=-1)


def build_box_group(scene, boxes, color, name, kinematic=True):
    """One actor made of (half_size, local position) boxes, used for the shelf and the bin."""
    builder = scene.create_actor_builder()
    material = sapien.render.RenderMaterial(base_color=rgba(color))
    for half_size, position in boxes:
        builder.add_box_collision(sapien.Pose(p=position), half_size=half_size)
        builder.add_box_visual(sapien.Pose(p=position), half_size=half_size, material=material)
    builder.initial_pose = sapien.Pose(p=[0.0, -2.0, 0.1])
    return builder.build_kinematic(name=name) if kinematic else builder.build_static(name=name)


class FailureTaskEnv(FR3TaskEnv):
    """FR3 task whose evaluate() returns success, fail, failure_onset_step and per-step diagnostics.

    Subclasses set PARAMS (constructor kwargs and defaults), implement _measure() for the raw per-step state and
    _track(state, step) for sticky flags and the onset, and fill success/fail in _outcome(state).
    Trackers run once per control step inside evaluate(), after the GPU state fetch, so labels are not a step late.
    """

    PARAMS: dict = {}
    failure_keys = ("fail",)

    def __init__(self, *args, **kwargs):
        for name, default in self.PARAMS.items():
            value = kwargs.pop(name, default)
            setattr(self, name, tuple(value) if isinstance(value, list) else value)
        super().__init__(*args, **kwargs)

    @property
    def instruction(self):
        return self.config["prompt"]["templates"][0]

    @property
    def params(self):
        return {name: getattr(self, name) for name in self.PARAMS}

    @property
    def _default_human_render_camera_configs(self):
        cameras = super()._default_human_render_camera_configs
        cameras = list(cameras) if isinstance(cameras, (list, tuple)) else [cameras]
        render = self.config["render_camera"]
        pose = sapien_utils.look_at(render["eye"], render["target"])
        return cameras + [CameraConfig("render_camera", pose, RENDER_SIZE, RENDER_SIZE, np.deg2rad(render["fov_degrees"]), 0.01, 10.0)]

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        zeros = lambda dtype=torch.int32, fill=0: torch.full((self.num_envs,), fill, dtype=dtype, device=self.device)
        self.failure_onset_step = zeros(fill=-1)
        self.success_hold = zeros()
        self.failed = zeros(torch.bool)
        self._tracked_step = -1

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        self.failure_onset_step[env_idx] = -1
        self.success_hold[env_idx] = 0
        self.failed[env_idx] = False
        self._tracked_step = self._control_step

    def _after_control_step(self):
        FR3TableEnv._after_control_step(self)

    def _option(self, options, key, env_idx, default=None):
        """Per-env reset option: a scalar for every env or a sequence indexed like env_idx."""
        if key not in options or options[key] is None:
            return [default] * len(env_idx)
        value = options[key]
        if isinstance(value, (list, tuple, np.ndarray, torch.Tensor)):
            return [value[i] for i in range(len(env_idx))]
        return [value] * len(env_idx)

    def _measure(self) -> dict:
        raise NotImplementedError

    def _track(self, state: dict, step: torch.Tensor):
        raise NotImplementedError

    def _outcome(self, state: dict, step: torch.Tensor) -> tuple:
        """Return (ready, fail, onset): ready counts towards the success hold, fail flags a failure this step and
        onset is its onset step, frozen the first time fail is set."""
        raise NotImplementedError

    def evaluate(self):
        state = self._measure()
        step = self.elapsed_steps.to(torch.int32)
        if self._tracked_step != self._control_step:
            self._tracked_step = self._control_step
            self._track(state, step)
            ready, fail, onset = self._outcome(state, step)
            self.success_hold = torch.where(ready & ~self.failed, self.success_hold + 1, 0)
            new = fail & ~self.failed
            self.failure_onset_step = torch.where(new, onset.to(torch.int32), self.failure_onset_step)
            self.failed |= fail
        success = (self.success_hold >= self.config["success"]["hold_steps"]) & ~self.failed
        timeout = (step >= self.config["episode"]["max_episode_steps"]) & ~success
        return dict(
            success=success,
            fail=self.failed.clone(),
            timeout=timeout,
            failure_onset_step=self.failure_onset_step.clone(),
            **{key: value for key, value in state.items()},
        )

    def _get_obs_extra(self, info: dict):
        return dict(tcp_pose=self.agent.tcp.pose.raw_pose)

    def compute_dense_reward(self, obs, action, info):
        return info["success"].float() - info["fail"].float()

    def compute_normalized_dense_reward(self, obs, action, info):
        return self.compute_dense_reward(obs, action, info)


def tabletop_z(half_height):
    return FRONT_TABLE_TOP_Z + half_height
