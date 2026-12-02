"""OpenPI input/output transforms for FR3 Cartesian LeRobot data."""

import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model

from policies.cartesian import anchored_actions, model_state

ACTION_DIM = 8

def make_fr3_example() -> dict:
    """Create a random input example matching the FR3 dataset."""
    return {
        "observation/state": np.random.rand(8),
        "observation/image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/external_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "prompt": "drag the white cube into the red zone",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = np.clip(255 * image, 0, 255).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class FR3Inputs(transforms.DataTransformFn):
    """Map FR3 Cartesian observations and anchored targets to pi0.5 inputs."""

    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        base_image = _parse_image(data["observation/image"])
        wrist_image = _parse_image(data["observation/wrist_image"])
        # Third camera (opposite external view) in pi0.5's otherwise unused third slot; without it, the slot stays masked.
        external = "observation/external_image" in data
        third = _parse_image(data["observation/external_image"]) if external else np.zeros_like(base_image)
        state = np.asarray(data["observation/state"], dtype=np.float32)
        inputs = {
            "state": model_state(state),
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": wrist_image,
                "right_wrist_0_rgb": third,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_ if external or self.model_type == _model.ModelType.PI0_FAST else np.False_,
            },
        }
        if "actions" in data:
            inputs["actions"] = anchored_actions(state, data["actions"])
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class FR3Outputs(transforms.DataTransformFn):
    """Strip padding to [dxyz, world rotation vector, gripper width]."""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][..., :7])}
