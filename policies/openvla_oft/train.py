"""Fine-tune OpenVLA-7B with the OFT+ recipe on FR3 data (OFT's environment, under torchrun): LoRA r=32 on all linear
layers, parallel decoding with an L1-regression action head, FiLM language conditioning, the state through a projector,
three images (front, wrist, external), image augmentation, LR 5e-4 decayed 10x halfway (the 3-image ALOHA recipe).
Batch 2 x 16 accumulation = 32 per step (the ALOHA recipe's total; OFT reports ~25 GB at batch 1 and ~62 GB at 8 with
two images, so 2 per pass fits a 48 GB L40S with three); steps give policies.common.SAMPLES samples. Checkpoints keep
the LoRA adapter and heads; merge one before serving with OFT's vla-scripts/merge_lora_weights_and_save.py.

    torchrun --standalone --nnodes 1 --nproc-per-node 1 -m policies.openvla_oft.train demos/openvla_oft/fr3_bench7nd_train \
        --exp-name bench7nd_s42
"""

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

from policies.common import SAMPLES, wandb_env
from policies.openvla_oft.data import OFT_DIR, FR3BatchTransform, FR3Dataset, use_fr3_constants

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "policies" / "openvla_oft"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path, help="policies/openvla_oft/convert.py output")
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accumulation", type=int, default=16)
    parser.add_argument("--samples", type=int, default=SAMPLES)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--save-freq", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--steps", type=int, help="override samples // (batch x accumulation), e.g. a smoke run")
    parser.add_argument("--resume-step", type=int, help="resume the run from its <exp>--<step>_chkpt checkpoint (merged weights + FiLM backbone + heads; new LoRA on top, OFT's resume): the LR schedule continues (x0.1 after half the steps) and training stops at the same total step count")
    args = parser.parse_args()
    use_fr3_constants()
    sys.path.insert(0, str(OFT_DIR))
    spec = importlib.util.spec_from_file_location("oft_finetune", OFT_DIR / "vla-scripts/finetune.py")
    finetune = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(finetune)
    from torch.utils.data import DataLoader

    finetune.RLDSDataset, finetune.RLDSBatchTransform = FR3Dataset, FR3BatchTransform
    # OFT sets num_workers=0 because RLDS decodes in its own threads; our dataset decodes videos in workers
    finetune.DataLoader = lambda dataset, **kwargs: DataLoader(
        dataset, **{**kwargs, "num_workers": args.workers, "persistent_workers": args.workers > 0,
                    "prefetch_factor": 4 if args.workers > 0 else None})
    per_step = args.batch_size * args.grad_accumulation
    steps = args.steps or args.samples // per_step
    decay, lr, resume = steps // 2, args.learning_rate, {}
    if args.resume_step:  # OFT restarts its scheduler at 0 and counts log steps from resume_step
        checkpoint = OUTPUT_DIR / f"{args.exp_name}--{args.resume_step}_chkpt"
        if not checkpoint.is_dir():
            raise FileNotFoundError(checkpoint)
        resume = dict(resume=True, resume_step=args.resume_step)
        if args.resume_step >= decay:
            decay, lr = 10 ** 9, args.learning_rate * 0.1
        else:
            decay -= args.resume_step
    cfg = finetune.FinetuneConfig(
        vla_path=str(checkpoint) if args.resume_step else "openvla/openvla-7b",
        data_root_dir=args.dataset.resolve().parent, dataset_name=args.dataset.name,
        run_root_dir=OUTPUT_DIR, use_l1_regression=True, use_diffusion=False, use_film=True, num_images_in_input=3,
        use_proprio=True, batch_size=args.batch_size, learning_rate=lr,
        num_steps_before_decay=decay, grad_accumulation_steps=args.grad_accumulation, max_steps=steps,
        save_freq=args.save_freq, save_latest_checkpoint_only=False, image_aug=True, lora_rank=32,
        merge_lora_during_training=False, wandb_entity="mpangarola", wandb_project="manip_fail",
        run_id_override=args.exp_name, **resume)
    source = Path(str(np.load(args.dataset / "frames.npz")["source"]))
    recipe = {"base": "openvla/openvla-7b", "recipe": "OFT+ (parallel decoding, L1 regression head, FiLM, proprio)",
              "LoRA": "r 32, alpha 16, all linear layers", "images": "front, wrist, external (3)",
              "batch": f"{args.batch_size} x {args.grad_accumulation} accumulation", "steps": steps,
              "samples": steps * per_step, "lr": f"{args.learning_rate}, x0.1 at step {steps // 2}",
              "augmentation": "random crop 90 % + color jitter"}
    wandb_env("openvla-oft", source, recipe, tags=("openvla-oft", "lora"))
    # OFT copies its modeling_prismatic.py (multi-image vision backbone, action head hooks) into the downloaded base model
    # by searching "./prismatic/": run it from its repo, or the Hub's single-image model code is loaded instead
    os.chdir(OFT_DIR)
    getattr(finetune.finetune, "__wrapped__", finetune.finetune)(cfg)


if __name__ == "__main__":
    main()
