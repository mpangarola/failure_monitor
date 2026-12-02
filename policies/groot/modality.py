"""GR00T modality config of the FR3 data (policies/groot/convert.py), registered as NEW_EMBODIMENT; passed to GR00T's
launch_finetune.py as --modality-config-path. As GR00T's DROID config: the end effector as relative xyz + 6D rotation
(GR00T converts the absolute targets of the dataset to deltas from the current pose), the gripper width absolute."""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

HORIZON = 16  # predicted chunk (GR00T's fine-tuning default); the first 10 actions are executed

fr3_config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["front", "wrist", "external"]),
    "state": ModalityConfig(delta_indices=[0], modality_keys=["eef_9d", "gripper"]),
    "action": ModalityConfig(
        delta_indices=list(range(HORIZON)),
        modality_keys=["eef_9d", "gripper"],
        action_configs=[
            ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.EEF, format=ActionFormat.XYZ_ROT6D,
                         state_key="eef_9d"),
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
        ],
    ),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}

register_modality_config(fr3_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
