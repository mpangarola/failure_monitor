"""Serve a merged OpenVLA-OFT checkpoint with the protocol of policies/evaluate.RemotePolicy (OFT's environment).
The model predicts the anchored chunk directly. With --hidden, `hidden` = each Llama layer's mean over the vision,
state and prompt tokens, `action_hidden` = its mean over the parallel-decoded action-token positions.
--hidden-layers keeps only those decoder layers, sent as float16 (OFT: 32 layers x 4096 floats per stream would be
~1 MB per decision; the monitors read relative depths, e.g. 50 %, over the layers that were kept).

    python -m policies.openvla_oft.serve --checkpoint outputs/policies/openvla_oft/bench7nd_s42--30000_chkpt --port 8000
"""

import argparse
import json
import os
import sys
from threading import Lock
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from policies.cartesian import model_state
from policies.common import bounds_normalize, serve
from policies.openvla_oft.data import OFT_DIR, use_fr3_constants


class Activations:
    """Forward hooks on the Llama decoder layers (found by name, as FiLM wraps the model in PEFT)."""

    def __init__(self, vla, action_tokens, keep=None):
        layers = next(m for name, m in vla.named_modules() if name.endswith("language_model.model.layers"))
        self.outputs, self.action_tokens, self.keep = {}, action_tokens, keep
        for i, layer in enumerate(layers):
            layer.register_forward_hook(lambda module, args, out, i=i: self.outputs.__setitem__(i, out[0]))

    def read(self):
        """Sequence = [prefix (BOS, image patches, state token, prompt)] [action tokens] [stop]."""
        start = next(iter(self.outputs.values())).shape[1] - self.action_tokens - 1
        layers = [h[0].float() for i, h in sorted(self.outputs.items()) if self.keep is None or i in self.keep]
        prefix = np.stack([h[:start].mean(0).cpu().numpy() for h in layers])
        action = np.stack([h[start:start + self.action_tokens].mean(0).cpu().numpy() for h in layers])
        dtype = np.float32 if self.keep is None else np.float16
        return prefix.astype(dtype), action.astype(dtype)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="checkpoint dir after the LoRA merge")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--hidden", action="store_true")
    parser.add_argument("--hidden-layers", type=int, nargs="+", help="decoder layers to keep (float16), e.g. 0 8 16 24 31")
    args = parser.parse_args()
    constants = use_fr3_constants()
    sys.path.insert(0, str(OFT_DIR))
    from experiments.robot import openvla_utils
    from experiments.robot.openvla_utils import get_action_head, get_processor, get_proprio_projector, get_vla, get_vla_action

    # Match FR3 training ([min, max], constant state dimensions -> 0); actions are un-normalized by the model (BOUNDS).
    openvla_utils.normalize_proprio = bounds_normalize
    args.checkpoint = args.checkpoint.resolve()
    os.chdir(OFT_DIR)  # get_vla syncs the checkpoint's model code with OFT's, found by searching "./prismatic/"
    statistics = next(iter(json.loads((args.checkpoint / "dataset_statistics.json").read_text())))
    cfg = SimpleNamespace(model_family="openvla", pretrained_checkpoint=str(args.checkpoint), use_l1_regression=True,
                          use_diffusion=False, num_diffusion_steps_train=50, num_diffusion_steps_inference=50,
                          use_film=True, num_images_in_input=3, use_proprio=True, center_crop=True,
                          num_open_loop_steps=constants.NUM_ACTIONS_CHUNK, lora_rank=32, unnorm_key=statistics,
                          load_in_8bit=False, load_in_4bit=False)
    vla = get_vla(cfg)
    processor, action_head = get_processor(cfg), get_action_head(cfg, vla.llm_dim)
    proprio_projector = get_proprio_projector(cfg, vla.llm_dim, constants.PROPRIO_DIM)
    activations = (Activations(vla, constants.ACTION_DIM * constants.NUM_ACTIONS_CHUNK, args.hidden_layers)
                   if args.hidden else None)

    inference_lock = Lock()

    def predict(obs):
        # extra images are the keys containing "wrist", in order: wrist, then external (as in training)
        observation = {"full_image": np.asarray(obs["observation/image"]),
                       "wrist_image": np.asarray(obs["observation/wrist_image"]),
                       "wrist_external_image": np.asarray(obs["observation/external_image"]),
                       "state": model_state(np.asarray(obs["observation/state"], dtype=np.float32))}
        if not np.isfinite(observation["state"]).all():
            raise ValueError("OFT received a non-finite robot state")
        actions = get_vla_action(cfg, vla, processor, observation, obs["prompt"], action_head, proprio_projector,
                                 use_film=True)
        response = {"actions": np.asarray(actions, dtype=np.float32)}
        if response["actions"].shape != (constants.NUM_ACTIONS_CHUNK, constants.ACTION_DIM):
            raise ValueError(f"Unexpected OFT action shape {response['actions'].shape}")
        if not np.isfinite(response["actions"]).all():
            raise FloatingPointError("OFT produced a non-finite action chunk")
        if activations:
            response["hidden"], response["action_hidden"] = activations.read()
        return response

    def infer(obs):
        with inference_lock:
            return predict(obs)

    metadata = {"policy": "openvla-oft", "checkpoint": str(Path(args.checkpoint).resolve()), "hidden": args.hidden,
                "action_hidden": args.hidden, "hidden_layers": args.hidden_layers, "noise_key": True}  # deterministic L1 head: reruns repeat
    serve(infer, metadata, args.port)


if __name__ == "__main__":
    main()
