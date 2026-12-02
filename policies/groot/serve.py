"""Serve a fine-tuned GR00T checkpoint with the protocol of policies/evaluate.RemotePolicy (GR00T's environment).
GR00T returns absolute [xyz, 6D rotation] and width targets; they are sent as the anchored chunk the simulator executes.
With --hidden, every response also carries the activations for the failure monitor: `hidden` = each kept VLM layer's
mean over the valid vision-language tokens, `action_hidden` = each DiT block's mean over its tokens at the last
denoising step of a second action-head pass with fixed noise (seed 42, as pi0.5's action-expert features), so the
features do not change with the sampling noise; the executed actions and the noise sequence are untouched. With
--samples K, `samples` holds K more anchored chunks sampled from the same VLM output (SAFE's sample-consistency and
FIPER's action-chunk entropy), also drawn without touching the executed action's noise.

    python -m policies.groot.serve --checkpoint outputs/policies/groot/bench7nd_s42/checkpoint-15000 --port 8000 --hidden
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from policies.cartesian import anchored_actions, model_state, targets_from_rotation_6d
from policies.common import serve


class Activations:
    """Extra action-head passes after every action-head call, on copies of the untouched VLM output (the head normalizes
    it in place), with the random state restored afterwards: `samples` more sampled chunks, then (with `hidden`) the
    fixed-noise pass whose DiT outputs the forward hooks keep, beside the VLM layers' outputs."""

    def __init__(self, model, hidden=True, samples=0, noise_seed=42):
        self.mask, self.vlm, self.dit, self.sampled = None, {}, {}, []
        if hidden:
            model.backbone.register_forward_hook(lambda module, args, out: setattr(self, "mask", out["backbone_attention_mask"]))
            for i, layer in enumerate(model.backbone.model.language_model.layers):
                layer.register_forward_hook(lambda module, args, out, i=i: self.vlm.__setitem__(i, out[0] if isinstance(out, tuple) else out))
            for i, block in enumerate(model.action_head.model.transformer_blocks):
                # called once per denoising step: the last call (final step of the fixed-noise pass) is kept
                block.register_forward_hook(lambda module, args, out, i=i: self.dit.__setitem__(i, out))
        head, sample = model.action_head, model.action_head.get_action
        copy = lambda output: type(output)(data=dict(output))

        def get_action(backbone_output, action_input, options=None):
            untouched = copy(backbone_output)
            out = sample(backbone_output, action_input, options)
            with torch.random.fork_rng(devices=[head.device] if head.device.type == "cuda" else []):
                self.sampled = [sample(copy(untouched), action_input, options)["action_pred"].float().cpu().numpy()
                                for _ in range(samples)]
                if hidden:
                    torch.manual_seed(noise_seed)
                    sample(copy(untouched), action_input, options)
            return out

        head.get_action = get_action

    def read(self):
        mask = self.mask[0].float()[:, None]
        vlm = np.stack([((h[0].float() * mask).sum(0) / mask.sum()).cpu().numpy() for _, h in sorted(self.vlm.items())])
        dit = np.stack([h[0].float().mean(0).cpu().numpy() for _, h in sorted(self.dit.items())])
        return vlm.astype(np.float32), dit.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hidden", action="store_true", help="return VLM and action-head activations")
    parser.add_argument("--samples", type=int, help="also return this many sampled chunks (default: 32 with --hidden, "
                        "the smallest B of STAC, enough for SAFE's sample uncertainty; 0 otherwise)")
    args = parser.parse_args()
    if args.samples is None:  # monitor recordings (--hidden) always carry the samples STAC and uncertainty need
        args.samples = 32 if args.hidden else 0
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy import Gr00tPolicy

    policy = Gr00tPolicy(EmbodimentTag.NEW_EMBODIMENT, args.checkpoint, device=args.device, strict=True)
    language_key = policy.modality_configs["language"].modality_keys[0]
    activations = Activations(policy.model, args.hidden, args.samples) if args.hidden or args.samples else None

    def infer(obs):
        state = np.asarray(obs["observation/state"], dtype=np.float32)
        if "noise_key" in obs:  # counterfactual pairs: the same flow-matching noise for (episode seed, decision)
            torch.manual_seed(int(obs["noise_key"][0]) * 10_000 + int(obs["noise_key"][1]))
        model_input = model_state(state)
        frame = lambda key: np.asarray(obs[key], dtype=np.uint8)[None, None]
        action, _ = policy.get_action({
            "video": {"front": frame("observation/image"), "wrist": frame("observation/wrist_image"),
                      "external": frame("observation/external_image")},
            "state": {"eef_9d": model_input[None, None, :9], "gripper": model_input[None, None, 9:]},
            "language": {language_key: [[obs["prompt"]]]},
        })
        anchored = lambda a: anchored_actions(state, targets_from_rotation_6d(
            np.concatenate((a["eef_9d"][0], a["gripper"][0]), axis=-1)))
        response = {"actions": anchored(action)}
        if args.hidden:
            response["hidden"], response["action_hidden"] = activations.read()
        if args.samples:
            states = {"eef_9d": model_input[None, None, :9], "gripper": model_input[None, None, 9:]}
            response["samples"] = np.stack([anchored(policy.processor.decode_action(pred, policy.embodiment_tag, states))
                                            for pred in activations.sampled]).astype(np.float32)
        return response

    metadata = {"policy": "groot-n1.7", "checkpoint": str(Path(args.checkpoint).resolve()), "hidden": args.hidden,
                "action_hidden": args.hidden, "noise_key": True, "samples": args.samples}
    serve(infer, metadata, args.port)


if __name__ == "__main__":
    main()
