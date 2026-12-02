"""openpi training configs for fine-tuning pi0.5 on FR3 LeRobot datasets."""

import dataclasses
import json
import os
import pathlib

from typing_extensions import override

import flax.nnx as nnx
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME

import openpi.models.model as _model
import openpi.models.pi0_config as pi0_config
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.config as _config
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as _transforms

from policies.pi05 import policy as fr3_policy

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
OPENPI_DIR = pathlib.Path(os.environ.get("OPENPI_DIR", PROJECT_ROOT / "policies" / "pi05" / "openpi")).resolve()
OUTPUT_DIR = pathlib.Path(os.environ.get("PI05_OUTPUT_DIR", PROJECT_ROOT / "outputs" / "baselines" / "pi05")).resolve()
PI05_BASE = "gs://openpi-assets/checkpoints/pi05_base/params"
ACTION_HORIZON = 10
# Prompt + discretized state tokens are padded to this length (openpi's pi0.5 default is 200). Our longest prompt with
# the worst-case state is 73 tokens; padding is masked, so a shorter pad gives the same model and trains ~9% faster.
MAX_TOKEN_LEN = 96


def external_camera(repo_id):
    """Whether the converted dataset has the third camera (convert.py's external_image); None if it is not here."""
    info = HF_LEROBOT_HOME / str(repo_id) / "meta" / "info.json"
    return "external_image" in json.loads(info.read_text()).get("features", {}) if info.exists() else None


@dataclasses.dataclass(frozen=True)
class LeRobotFR3DataConfig(_config.DataConfigFactory):
    """Data pipeline for datasets written by policies/pi05/convert.py."""

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> _config.DataConfig:
        # The third camera (convert.py's external_image) is used when the converted dataset has it.
        external = external_camera(self.repo_id)
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": "image",
                        "observation/wrist_image": "wrist_image",
                        **({"observation/external_image": "external_image"} if external else {}),
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            inputs=[fr3_policy.FR3Inputs(model_type=model_config.model_type)],
            outputs=[fr3_policy.FR3Outputs()],
        )
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=_config.ModelTransformFactory()(model_config),
        )


def pi05_model(paligemma_variant, action_expert_variant):
    return pi0_config.Pi0Config(
        pi05=True,
        action_horizon=ACTION_HORIZON,
        discrete_state_input=True,
        max_token_len=MAX_TOKEN_LEN,
        paligemma_variant=paligemma_variant,
        action_expert_variant=action_expert_variant,
    )


CONFIGS = {
    # Full fine-tune from pi0.5 base; openpi lists roughly 70 GB+ of GPU memory.
    "pi05_fr3": dict(
        model=pi05_model("gemma_2b", "gemma_300m"),
        weight_loader=weight_loaders.CheckpointWeightLoader(PI05_BASE),
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=1_000, peak_lr=5e-5, decay_steps=30_000, decay_lr=5e-6),
        ema_decay=0.999,
        batch_size=32,
        num_train_steps=30_000,
    ),
    # LoRA fine-tune from pi0.5 base; openpi lists roughly 22.5 GB+ of GPU memory.
    "pi05_fr3_lora": dict(
        model=pi05_model("gemma_2b_lora", "gemma_300m_lora"),
        weight_loader=weight_loaders.CheckpointWeightLoader(PI05_BASE),
        freeze_filter=pi05_model("gemma_2b_lora", "gemma_300m_lora").get_freeze_filter(),
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=1_000, peak_lr=2.5e-5, decay_steps=30_000, decay_lr=2.5e-6),
        ema_decay=None,
        batch_size=32,
        num_train_steps=30_000,
        log_interval=50,
        save_interval=5_000,
        num_workers=8,  # data loading only (3 video streams per sample); same batches as openpi's default 2
        keep_period=5_000,  # keep every saved checkpoint (~9 GB each)
    ),
    # Tiny randomly initialized pi0.5 (openpi's "dummy" Gemma) that exercises the whole pipeline on small GPUs.
    "pi05_fr3_smoke": dict(
        model=pi05_model("dummy", "dummy"),
        weight_loader=weight_loaders.NoOpWeightLoader(),
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=2, peak_lr=5e-5, decay_steps=10, decay_lr=5e-6),
        ema_decay=None,
        batch_size=2,
        num_train_steps=10,
        log_interval=1,
        save_interval=10,
        num_workers=0,
        project_name="fr3-baselines-smoke",
    ),
}


def make_config(
    name, repo_id, exp_name, *, num_train_steps=None, batch_size=None, wandb=True, overwrite=False, project=None,
    fsdp_devices=1, keep_period=None, freeze_vision=False, seed=42, resume=False, num_workers=None,
):
    """Build an openpi TrainConfig for one of CONFIGS, writing assets and checkpoints under outputs/baselines/pi05."""
    settings = {"project_name": "manip_fail", "log_interval": 100, "save_interval": 1000, **CONFIGS[name], "seed": seed}
    if project is not None:
        settings["project_name"] = project
    if num_workers is not None:
        if num_workers < 0:
            raise ValueError("num_workers must be non-negative")
        settings["num_workers"] = num_workers
    if num_train_steps is not None:
        settings["num_train_steps"] = num_train_steps
        schedule = settings.get("lr_schedule", _optimizer.CosineDecaySchedule())
        warmup_steps = min(schedule.warmup_steps, max(0, num_train_steps // 10))
        settings["lr_schedule"] = dataclasses.replace(schedule, warmup_steps=warmup_steps, decay_steps=num_train_steps)
    if keep_period is not None:
        settings["keep_period"] = keep_period
    if freeze_vision:
        settings["freeze_filter"] = nnx.Any(settings.get("freeze_filter", nnx.Nothing), nnx_utils.PathRegex(".*PaliGemma/img.*"))
    if batch_size is not None:
        settings["batch_size"] = batch_size
    return _config.TrainConfig(
        name=name,
        exp_name=exp_name,
        data=LeRobotFR3DataConfig(repo_id=repo_id, base_config=_config.DataConfig(prompt_from_task=True)),
        assets_base_dir=str(OUTPUT_DIR / "assets"),
        checkpoint_base_dir=str(OUTPUT_DIR / "checkpoints"),
        wandb_enabled=wandb,
        overwrite=overwrite,
        resume=resume,
        fsdp_devices=fsdp_devices,
        **settings,
    )
