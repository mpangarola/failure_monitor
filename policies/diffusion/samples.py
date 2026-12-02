"""Sampled action chunks for the sampling-based baselines (STAC, SAFE's uncertainty scores) without re-running the
simulator: Diffusion Policy's sampler sees the observation only through the U-Net's global conditioning, which every
recording keeps (decisions/condition), so B chunks drawn from it are the chunks the policy would have sampled at that
decision. Writes `replay.h5` beside each trajectories.h5 (as monitor.replay): per episode `samples` (decisions, B, 16,
7) anchored [dxyz, rotation vector, width]. Checks each episode's first decision against the recorded plan, re-drawn
with the recording's noise seed (episode seed x 10000 + decision).

    python -m policies.diffusion.samples outputs/dp_dataset outputs/dp_calibration --samples 32 \
        --checkpoint nest_cups=outputs/checkpoints/dp/nest_cups_10000.pt ...
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from policies.cartesian import absolute_targets
from policies.diffusion.model import make_model, unnormalize


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", type=Path, nargs="+", help="folders with one sub-folder per task")
    parser.add_argument("--checkpoint", nargs="+", required=True, help="task=path, one per task")
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--batch", type=int, default=4096, help="chunks per sampling pass")
    parser.add_argument("--tolerance", type=float, default=1e-3, help="max |xyz| error of the re-drawn recorded plan (m)")
    parser.add_argument("--limit", type=int, help="episodes per recording (test)")
    parser.add_argument("--no-check", action="store_true", help="skip the re-drawn plan check (expert demos: their "
                        "recorded plan is not a seeded policy sample)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    for task, path in (pair.split("=", 1) for pair in args.checkpoint):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = make_model(checkpoint["state_dim"], args.device, checkpoint.get("n_obs_steps", 2))
        model.load_state_dict(checkpoint["model"])
        model.eval()
        stats = checkpoint["stats"]["action"]

        @torch.no_grad()
        def sample(condition, seed=None):
            generator = None if seed is None else torch.Generator(args.device).manual_seed(seed)
            chunks = model.conditional_sample(len(condition), global_cond=condition.to(args.device), generator=generator)
            return unnormalize(chunks.float().cpu().numpy(), stats)

        for root in args.roots:
            for source_path in sorted((root / task).rglob("trajectories.h5")):
                directory = source_path.parent
                details = json.loads((directory / "episodes.json").read_text())
                with h5py.File(source_path) as source, h5py.File(directory / "replay.h5", "a") as out:
                    out.attrs.update(samples=args.samples, checkpoint=str(path), source="recorded condition")
                    names = sorted(source, key=lambda n: int(n.split("_")[1]))[:args.limit]
                    for index, name in enumerate(names):
                        if name in out:
                            continue
                        d = source[name]["decisions"]
                        condition = torch.from_numpy(d["condition"][:].reshape(len(d["condition"]), -1))
                        error = float("nan")
                        if not args.no_check:  # the recorded plan, re-drawn with the recording's noise seed
                            seed = int(details[index]["seed"])
                            first = sample(condition[:1], seed * 10_000)[0, :d["predicted_action"].shape[1]]
                            error = np.abs(absolute_targets(d["state"][0, -1], first)[:, :3] - d["predicted_action"][0, :, :3]).max()
                        if error > args.tolerance:
                            raise RuntimeError(f"{directory}/{name}: re-drawn first plan differs by {error:.2e} m")
                        flat = condition.repeat_interleave(args.samples, 0)
                        chunks = np.concatenate([sample(flat[i:i + args.batch]) for i in range(0, len(flat), args.batch)])
                        chunks = chunks.reshape(len(condition), args.samples, *chunks.shape[1:])
                        out.create_dataset(f"{name}/samples", data=chunks)
                        print(f"{directory.relative_to(root)}/{name}: {len(condition)} decisions, first-plan error "
                              f"{error:.1e} m, sample spread {chunks.std(1).mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
