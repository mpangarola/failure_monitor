"""Fine-tune GR00T N1.7 on the FR3 dataset with GR00T's own launcher and recipe (run in GR00T's environment).

GR00T's post-training recipe is already parameter-efficient, so it uses no LoRA: the VLM (Cosmos-Reason2-2B) and its
vision encoder stay frozen, the projector and the flow-matching DiT action head are trained. The paper settings fit one
L40S at batch 64 (NVIDIA lists L40 for fine-tuning); the number of steps gives policies.common.SAMPLES samples.

    python -m policies.groot.train demos/groot/bench7nd_train --exp-name bench7nd_s42
"""

import argparse
import subprocess
import sys
from pathlib import Path

from policies.common import SAMPLES, wandb_env

GROOT_DIR = Path(__file__).resolve().parent / "Isaac-GR00T"
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "policies" / "groot"
BASE = "nvidia/GR00T-N1.7-3B"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path, help="GR00T-format dataset (policies/groot/convert.py)")
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--batch-size", type=int, default=64, help="GR00T fine-tuning default (LIBERO: 640 on 8 GPUs)")
    parser.add_argument("--samples", type=int, default=SAMPLES)
    parser.add_argument("--grad-accumulation", type=int, default=1, help="forward passes per optimizer step; the "
                        "effective batch stays --batch-size (e.g. 2 = two passes of 32 for 64, when 64 does not fit)")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--save-steps", type=int, default=5000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--steps", type=int, help="override samples // batch size (e.g. a smoke run)")
    parser.add_argument("--weights-only", action="store_true", help="checkpoints without optimizer state (12.5 GB "
                        "instead of 25 GB each for GR00T N1.7; such checkpoints cannot be resumed from)")
    parser.add_argument("--keep", type=int, default=1, help="checkpoints kept on disk (the newest)")
    parser.add_argument("--resume", action="store_true", help="continue from the latest full checkpoint-* in the run's "
                        "output folder (optimizer, scheduler and step restored)")
    args = parser.parse_args()
    if args.batch_size % args.grad_accumulation:
        parser.error("--batch-size must be a multiple of --grad-accumulation")
    steps = args.steps or args.samples // args.batch_size
    recipe = {"base": BASE, "trained": "projector + DiT action head (VLM and vision frozen, no LoRA)",
              "horizon": "16 predicted", "batch": f"{args.batch_size} ({args.grad_accumulation} pass(es))", "steps": steps, "samples": steps * args.batch_size,
              "lr": f"{args.learning_rate} cosine, warmup 5 %", "weight decay": 1e-5, "state dropout": 0.2,
              "augmentation": "color jitter (brightness 0.3, contrast 0.4, saturation 0.5, hue 0.08)"}
    wandb_env("groot-n1.7", args.dataset, recipe, tags=("groot",))
    command = [sys.executable, str(GROOT_DIR / "gr00t/experiment/launch_finetune.py"),
               "--base-model-path", BASE, "--dataset-path", str(args.dataset.resolve()),
               "--embodiment-tag", "NEW_EMBODIMENT", "--modality-config-path", str(Path(__file__).with_name("modality.py")),
               "--num-gpus", "1", "--output-dir", str(OUTPUT_DIR / args.exp_name), "--experiment-name", args.exp_name,
               "--global-batch-size", str(args.batch_size // args.grad_accumulation),
               "--gradient-accumulation-steps", str(args.grad_accumulation), "--max-steps", str(steps),
               "--learning-rate", str(args.learning_rate), "--weight-decay", "1e-5", "--warmup-ratio", "0.05",
               "--state-dropout-prob", "0.2", "--color-jitter-params", "brightness", "0.3", "contrast", "0.4",
               "saturation", "0.5", "hue", "0.08", "--save-steps", str(args.save_steps), "--save-total-limit", str(args.keep),
               "--dataloader-num-workers", str(args.workers), "--use-wandb", "--wandb-project", "manip_fail"]
    if args.resume:
        command.append("--resume-from-checkpoint")
    if args.weights_only:
        command.append("--save-only-model")
    subprocess.run(command, cwd=GROOT_DIR, check=True)


if __name__ == "__main__":
    main()
