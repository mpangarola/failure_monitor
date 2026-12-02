"""Diffusion Policy (Chi et al., RSS 2023) on FR3 data: LeRobot's port of the paper's CNN U-Net with its real-world
image recipe (Table 7): observation horizon 2, 16 predicted actions, a ResNet-18 per camera trained from scratch with
GroupNorm and spatial softmax, random 90 % crops, a FiLM U-Net (256, 512, 1024; the paper's 67M parameters), 100
training and 16 DDIM inference steps. 10 of the 16 actions are executed (our 1 s decision; the paper executes 8).
Diffusion Policy has no language input, so one policy serves every task of the dataset with the task as a one-hot
appended to the state."""

import numpy as np

from policies.cartesian import model_state
from policies.common import CAMERAS

N_OBS_STEPS, HORIZON, ACTION_DIM = 2, 16, 7
IMAGE_SHAPE = (3, 224, 224)
CROP = (202, 202)  # 90 % of the 224 x 224 frames, as the paper's 288 x 216 crop of 320 x 240
FEATURE_SEED = 42


def make_model(state_dim, device="cuda", n_obs_steps=N_OBS_STEPS):
    from lerobot.common.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.common.policies.diffusion.modeling_diffusion import DiffusionModel
    from lerobot.configs.types import FeatureType, PolicyFeature

    config = DiffusionConfig(
        n_obs_steps=n_obs_steps, horizon=HORIZON, n_action_steps=10, device=device,
        input_features={"observation.state": PolicyFeature(FeatureType.STATE, (state_dim,)),
                        **{f"observation.{key}": PolicyFeature(FeatureType.VISUAL, IMAGE_SHAPE) for key in CAMERAS}},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (ACTION_DIM,))},
        crop_shape=CROP, use_separate_rgb_encoder_per_camera=True, down_dims=(256, 512, 1024),
        noise_scheduler_type="DDIM", num_train_timesteps=100, num_inference_steps=16,
    )
    return DiffusionModel(config).to(device)


def state_features(states, task, num_tasks):
    """(T, 8) [xyz, xyzw, width] states -> (T, 10 + num_tasks) [xyz, 6D rotation, width, task one-hot]."""
    one_hot = np.zeros((len(states), num_tasks), np.float32)
    one_hot[:, task] = 1
    return np.concatenate((model_state(states), one_hot), axis=1)


def min_max(values):
    values = np.asarray(values, np.float32).reshape(-1, np.shape(values)[-1])
    return {"min": values.min(0), "max": values.max(0)}


def normalize(values, stats):
    """LeRobot's MIN_MAX mode: [min, max] -> [-1, 1]."""
    return (2 * (values - stats["min"]) / np.maximum(stats["max"] - stats["min"], 1e-8) - 1).astype(np.float32)


def unnormalize(values, stats):
    return ((np.asarray(values) + 1) / 2 * np.maximum(stats["max"] - stats["min"], 1e-8) + stats["min"]).astype(np.float32)


class BottleneckFeatures:
    """Keeps the outputs of the U-Net's 1024-wide bottleneck blocks (the last down-block, mid-blocks 1 and 2) at their
    latest call, each averaged over its time positions: (3, 1024) after a sampling pass = the last denoising step."""

    def __init__(self, unet):
        self.outputs = {}
        blocks = [unet.down_modules[-1][1], unet.mid_modules[0], unet.mid_modules[1]]
        for i, block in enumerate(blocks):
            block.register_forward_hook(lambda module, args, out, i=i: self.outputs.__setitem__(i, out))

    def read(self):
        return np.stack([self.outputs[i][0].float().mean(-1).cpu().numpy() for i in sorted(self.outputs)])
