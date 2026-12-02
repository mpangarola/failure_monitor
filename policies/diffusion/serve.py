"""Serve a Diffusion Policy checkpoint (policies/diffusion/train.py) with the protocol of policies/evaluate.RemotePolicy,
in the openpi environment. The metadata asks for n_obs_steps = 2, so each request carries the frames and states at t-1
and t (0.1 s apart); the prompt selects the task one-hot. Actions come from 16 DDIM steps with the server's RNG, or
with `noise_key` (counterfactual pairs) from a generator seeded by (episode seed, decision).

With --hidden, every response also carries the activations for the failure monitor: `hidden` = the U-Net's global
conditioning (each observation step's ResNet keypoint features of the 3 cameras, state and task one-hot), as one
layer; `action_hidden` = the 1024-wide bottleneck of the U-Net (last down-block, mid-blocks 1 and 2), each averaged
over its time positions, at the last DDIM step of a second pass with fixed noise (seed 42; DDIM with eta 0 is then
deterministic), so the features do not change with the sampling noise. --samples K adds K more sampled chunks.

    python -m policies.diffusion.serve --checkpoint outputs/policies/diffusion/bench7_s42/step_200000.pt --hidden
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from policies.common import CAMERAS, serve
from policies.diffusion.model import (FEATURE_SEED, IMAGE_SHAPE, N_OBS_STEPS, BottleneckFeatures, make_model,
                                      normalize, state_features, unnormalize)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--hidden", action="store_true", help="return the conditioning and U-Net bottleneck activations")
    parser.add_argument("--samples", type=int, default=0, help="also return this many sampled chunks (e.g. 10, as SAFE)")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    n_obs_steps = checkpoint.get("n_obs_steps", N_OBS_STEPS)
    model = make_model(checkpoint["state_dim"], args.device, n_obs_steps)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    stats, prompts = checkpoint["stats"], checkpoint["prompts"]
    features = BottleneckFeatures(model.unet) if args.hidden else None

    def frames(obs, key):
        images = np.asarray(obs[f"observation/{key}"], dtype=np.uint8)
        images = torch.from_numpy(images.reshape(-1, *images.shape[-3:])[-n_obs_steps:]).permute(0, 3, 1, 2)
        if images.shape[-2:] != IMAGE_SHAPE[1:]:
            images = F.interpolate(images.float(), size=IMAGE_SHAPE[1:], mode="bilinear", antialias=True)
        return images.float() / 255

    def sample(condition, seed=None):
        generator = None if seed is None else torch.Generator(args.device).manual_seed(seed)
        chunk = model.conditional_sample(len(condition), global_cond=condition, generator=generator)
        return unnormalize(chunk.float().cpu().numpy(), stats["action"])

    @torch.no_grad()
    def infer(obs):
        if obs["prompt"] not in prompts:
            raise ValueError(f"unknown task prompt {obs['prompt']!r}; trained on {prompts}")
        states = np.asarray(obs["observation/state"], dtype=np.float32).reshape(-1, 8)[-n_obs_steps:]
        state = normalize(state_features(states, prompts.index(obs["prompt"]), len(prompts)), stats["state"])
        images = torch.stack([frames(obs, key) for key in CAMERAS], dim=1)  # (steps, cameras, 3, H, W)
        pad = lambda x: torch.cat([x[:1]] * (n_obs_steps - len(x)) + [x])  # a first request has one frame
        batch = {"observation.state": pad(torch.from_numpy(state))[None].to(args.device),
                 "observation.images": pad(images)[None].to(args.device)}
        condition = model._prepare_global_conditioning(batch)
        seed = int(obs["noise_key"][0]) * 10_000 + int(obs["noise_key"][1]) if "noise_key" in obs else None
        response = {"actions": sample(condition, seed)[0]}
        if args.samples:
            response["samples"] = sample(condition.expand(args.samples, -1))
        if args.hidden:
            sample(condition, FEATURE_SEED)
            response["hidden"] = condition.float().cpu().numpy()
            response["action_hidden"] = features.read().astype(np.float32)
        return response

    metadata = {"policy": "diffusion-policy", "checkpoint": str(args.checkpoint.resolve()), "hidden": args.hidden,
                "action_hidden": args.hidden, "noise_key": True, "samples": args.samples, "n_obs_steps": n_obs_steps}
    serve(infer, metadata, args.port)


if __name__ == "__main__":
    main()
