"""Train Diffusion Policy (policies/diffusion/model.py) on a FR3 LeRobot dataset (policies/pi05/convert.py), in the
openpi environment (LeRobot 0.1). Optimization as the paper's code: AdamW lr 1e-4, betas (0.95, 0.999), weight decay
1e-6, 500 warmup steps then cosine decay, batch 64 (its image tasks), and an EMA of the weights (power 0.75, at most
0.9999), which is what gets saved and served. 200k steps = 12.8M samples, LeRobot's reference Diffusion Policy run;
Diffusion Policy trains from scratch, so it does not use the VLAs' fine-tuning budget (policies.common.SAMPLES).

With --task <name> (tasks/<name>/config.yaml gives its prompts) only that task's episodes are used, one policy per
task as in the paper; the one-hot is then constant. Without it, one policy learns every task of the dataset.
--holdout-seeds N leaves out the demos recorded with reset seeds below N (split_manifest.json of the conversion): they
are never trained on, the sampled-chunk error is also logged on their frames (holdout/*), and the same scenes can be
evaluated closed loop with `policies.evaluate --seeds`. --obs-steps 1 trains without the previous frame and state.

Samples are every frame with at least 10 recorded actions ahead: the frames at t-1 and t (the first frame repeated at
the start) and the anchored chunk of the targets t..t+15 (the last target repeated past the end), as
policies.common.episodes. The video frames are decoded once into JPEG files under demos/diffusion/<dataset>, which
the loader workers decode (libjpeg-turbo, ~1 ms per 224 x 224 frame).

Speed: bf16 autocast, torch.compile of the U-Net and the ResNets, fused AdamW, the EMA as one foreach lerp, and no
GPU sync except every --log-steps. W&B gets the losses, gradient norm, learning rate, EMA decay, throughput, data
wait and GPU memory, the camera views of a sample, and every --eval-steps the EMA policy's sampled-chunk error on a
fixed set of training frames per task (position mm, rotation deg, gripper mm over the 10 executed actions).

    python -m policies.diffusion.train demos/lerobot/fr3/bench7_train --exp-name bench7_s42
"""

import argparse
import copy
import io
import json
import math
import re
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from policies.common import CAMERAS, episodes, read_jsonl, wandb_env
from policies.diffusion.model import (HORIZON, N_OBS_STEPS, make_model, min_max, normalize, state_features,
                                      unnormalize)

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs" / "policies" / "diffusion"
ACTION_STEPS = 10


def decode_episode(job):
    """JPEG bytes of every frame of one episode's video for each camera."""
    import av
    from PIL import Image

    paths, length = job
    out = {}
    for key, path in paths.items():
        with av.open(str(path)) as container:
            frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
        if len(frames) != length:
            raise ValueError(f"{path}: {len(frames)} frames, expected {length}")
        out[key] = []
        for frame in frames:
            buffer = io.BytesIO()
            Image.fromarray(frame).save(buffer, format="JPEG", quality=95)
            out[key].append(buffer.getvalue())
    return out


def build_cache(root, cache, workers):
    """cache/<camera>.bin (concatenated JPEGs, episodes in index order) and <camera>.offsets.npy (N + 1 offsets)."""
    if all((cache / f"{key}.offsets.npy").exists() for key in CAMERAS):
        return
    info = json.loads((root / "meta/info.json").read_text())
    rows = sorted(read_jsonl(root / "meta/episodes.jsonl"), key=lambda row: row["episode_index"])
    jobs = [({key: root / info["video_path"].format(episode_chunk=row["episode_index"] // info["chunks_size"],
                                                    video_key=key, episode_index=row["episode_index"])
              for key in CAMERAS}, row["length"]) for row in rows]
    cache.mkdir(parents=True, exist_ok=True)
    files = {key: open(cache / f"{key}.bin.tmp", "wb") for key in CAMERAS}
    offsets = {key: [0] for key in CAMERAS}
    with Pool(workers) as pool:
        for i, frames in enumerate(pool.imap(decode_episode, jobs, chunksize=4)):
            for key, jpegs in frames.items():
                for jpeg in jpegs:
                    files[key].write(jpeg)
                    offsets[key].append(offsets[key][-1] + len(jpeg))
            if i % 100 == 0:
                print(f"decoded {i + 1}/{len(jobs)} episodes", flush=True)
    for key, file in files.items():
        file.close()
        (cache / f"{key}.bin.tmp").rename(cache / f"{key}.bin")
        np.save(cache / f"{key}.offsets.npy", np.asarray(offsets[key], np.int64))


class Frames(Dataset):
    """Items: uint8 frames (steps, cameras, 3, H, W), oldest first, normalized states (steps, D) and chunk (16, 7)."""

    def __init__(self, root, cache, templates=None, n_obs_steps=N_OBS_STEPS, holdout_seeds=0, train_demos=None):
        """templates: keep only the prompts matching one of these (task config templates, {field} = one word).
        holdout_seeds: episodes recorded with a reset seed below it go to `self.holdout` instead of `self.items`.
        train_demos: train on only the first this many of the other episodes (lowest seeds; the rest are unused)."""
        self.n_obs_steps = n_obs_steps
        patterns = [re.compile(re.sub(r"\\\{\w+\\\}", r"\\w+", re.escape(t))) for t in templates or []]
        self.prompts = [row["task"] for row in read_jsonl(root / "meta/tasks.jsonl")
                        if templates is None or any(p.fullmatch(row["task"]) for p in patterns)]
        if not self.prompts:
            raise ValueError(f"no prompt of {root} matches {templates}")
        lengths = {row["episode_index"]: row["length"] for row in read_jsonl(root / "meta/episodes.jsonl")}
        start = dict(zip(sorted(lengths), np.cumsum([0] + [lengths[e] for e in sorted(lengths)])))
        seeds = episode_seeds(root, lengths) if holdout_seeds or train_demos else {}
        if train_demos:  # the first train_demos training episodes of these prompts, by reset seed
            mine = {row["episode_index"] for row in read_jsonl(root / "meta/episodes.jsonl")
                    if any(task in self.prompts for task in row["tasks"])}
            kept = set(sorted((e for e in mine if seeds[e] >= holdout_seeds), key=seeds.get)[:train_demos])
        states, chunks, items, holdout, train = [], [], [], [], []
        self.holdout_seeds = []
        for episode, prompt, episode_states, episode_chunks in episodes(root, HORIZON):
            if prompt not in self.prompts:
                continue
            held = bool(holdout_seeds) and seeds[episode] < holdout_seeds
            if train_demos and not held and episode not in kept:
                continue
            task = self.prompts.index(prompt)
            states.append(state_features(episode_states, task, len(self.prompts)))
            chunks.append(episode_chunks)
            rows = [(len(states) - 1, t, int(start[episode]), task) for t in range(len(episode_states) - ACTION_STEPS + 1)]
            (holdout if held else items).extend(rows)
            (self.holdout_seeds if held else train).append(seeds[episode] if held else len(states) - 1)
        # normalization from the training episodes only
        self.stats = {"state": min_max(np.concatenate([states[n] for n in train])),
                      "action": min_max(np.concatenate([chunks[n] for n in train]))}
        self.states = [normalize(s, self.stats["state"]) for s in states]
        self.chunks = [normalize(c, self.stats["action"]) for c in chunks]
        self.items = np.asarray(items, np.int64)  # one array: no copy-on-access in the loader workers
        self.holdout = np.asarray(holdout, np.int64).reshape(-1, 4)
        self.cache = cache
        self.offsets = {key: np.load(cache / f"{key}.offsets.npy") for key in CAMERAS}
        if len(self.offsets["image"]) - 1 != sum(lengths.values()):
            raise ValueError(f"{cache} does not match {root}; delete it to rebuild")
        self.files = None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.sample(self.items[i])

    def sample(self, item):
        if self.files is None:  # opened in each worker
            self.files = {key: np.memmap(self.cache / f"{key}.bin", dtype=np.uint8, mode="r") for key in CAMERAS}
        n, t, first, _ = item
        steps = [max(t - k, 0) for k in reversed(range(self.n_obs_steps))]
        images = torch.stack([torch.stack([self.image(key, first + s) for key in CAMERAS]) for s in steps])
        return {"observation.images": images, "observation.state": torch.from_numpy(self.states[n][steps]),
                "action": torch.from_numpy(self.chunks[n][t])}

    def image(self, key, index):
        from torchvision.io import decode_jpeg

        begin, end = self.offsets[key][index], self.offsets[key][index + 1]
        return decode_jpeg(torch.from_numpy(np.array(self.files[key][begin:end])))


def episode_seeds(root, lengths):
    """Episode index -> reset seed of its demo, from the conversion's split_manifest.json (rows in episode order)."""
    manifest = root.parent / root.name.rsplit("_", 1)[0] / "split_manifest.json"
    rows = [row for row in json.loads(manifest.read_text()) if row["split"] == root.name.rsplit("_", 1)[1]]
    if [row["frames"] for row in rows] != [lengths[e] for e in sorted(lengths)]:
        raise ValueError(f"{manifest} does not match the episodes of {root}")
    return {episode: int(row["seed"]) for episode, row in zip(sorted(lengths), rows)}


def to_device(batch, device):
    """uint8 frames -> floats in [0, 1] on the device (converted there: 4x less to copy)."""
    out = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
    out["observation.images"] = out["observation.images"].float() / 255
    out["action_is_pad"] = torch.zeros(out["action"].shape[:2], dtype=torch.bool, device=device)
    return out


def ema_decay(step, power=0.75, max_value=0.9999):
    """The paper code's EMA schedule (diffusers EMAModel, inv_gamma 1)."""
    return 0.0 if step <= 0 else min(max(1 - (1 + step) ** -power, 0.0), max_value)


def evaluation_set(data, items, per_task, seed=0):
    """A fixed set of frames of `items` (data.items: training frames; data.holdout: held-out demos), per_task each."""
    rng = np.random.default_rng(seed)
    tasks = items[:, 3]
    picks = [rng.choice(np.flatnonzero(tasks == task), per_task, replace=False) for task in np.unique(tasks)]
    batch = torch.utils.data.default_collate([data.sample(items[i]) for i in np.concatenate(picks)])
    return batch, np.repeat(np.unique(tasks), per_task)


@torch.no_grad()
def evaluate(ema, batch, tasks, data, device, amp, prefix="eval"):
    """Sampled-chunk error of the EMA policy (16 DDIM steps) over the 10 executed actions, overall and per task."""
    batch = to_device(batch, device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        condition = ema._prepare_global_conditioning(batch)
        sample = ema.conditional_sample(len(condition), global_cond=condition,
                                        generator=torch.Generator(device).manual_seed(0))
    predicted = unnormalize(sample.float().cpu().numpy(), data.stats["action"])[:, :ACTION_STEPS]
    target = unnormalize(batch["action"].cpu().numpy(), data.stats["action"])[:, :ACTION_STEPS]
    error = {"position_mm": 1000 * np.linalg.norm(predicted[..., :3] - target[..., :3], axis=-1).mean(-1),
             "rotation_deg": np.degrees(np.linalg.norm(predicted[..., 3:6] - target[..., 3:6], axis=-1)).mean(-1),
             "gripper_mm": 1000 * np.abs(predicted[..., 6] - target[..., 6]).mean(-1)}
    logs = {f"{prefix}/{key}": float(value.mean()) for key, value in error.items()}
    for task in np.unique(tasks):
        logs.update({f"{prefix}/{key}/{data.prompts[task]}": float(value[tasks == task].mean())
                     for key, value in error.items()})
    return logs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path, help="FR3 LeRobot dataset (policies/pi05/convert.py)")
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--task", help="train on this task only (tasks/<task>/config.yaml prompts), as the paper")
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--save-steps", type=int, default=25_000)
    parser.add_argument("--eval-steps", type=int, default=5_000)
    parser.add_argument("--log-steps", type=int, default=100)
    parser.add_argument("--workers", type=int, default=max(1, min(12, (os.cpu_count() or 2) - 1)))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--holdout-seeds", type=int, default=0,
                        help="leave out the demos with a reset seed below this (never trained on; holdout/* metrics)")
    parser.add_argument("--train-demos", type=int, help="train on only the first N demos (lowest reset seeds, after the "
                        "held-out ones); the others are not used")
    parser.add_argument("--obs-steps", type=int, default=N_OBS_STEPS, help="observation steps (2 = the paper, 1 = no history)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-amp", action="store_true", help="float32 instead of bf16 autocast")
    parser.add_argument("--no-compile", action="store_true", help="skip torch.compile")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    from diffusers.optimization import get_cosine_schedule_with_warmup

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    cuda = args.device.startswith("cuda")
    amp = cuda and not args.no_amp
    root = args.dataset.resolve()
    cache = ROOT / "demos" / "diffusion" / root.name
    build_cache(root, cache, args.workers)
    prompts = None
    if args.task:
        import yaml
        prompts = yaml.safe_load((ROOT / "tasks" / args.task / "config.yaml").read_text())["prompt"]["templates"]
    data = Frames(root, cache, prompts, args.obs_steps, args.holdout_seeds, args.train_demos)
    out = OUTPUT_DIR / args.exp_name
    if out.exists():
        parser.error(f"{out} exists; use a new --exp-name")
    out.mkdir(parents=True)

    model = make_model(data.states[0].shape[1], args.device, args.obs_steps)
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    parameters = sum(p.numel() for p in model.parameters())
    recipe = {"model": f"Diffusion Policy CNN U-Net (256, 512, 1024), ResNet-18 per camera from scratch, GroupNorm, "
              f"spatial softmax 32 keypoints, random crop 202x202 of 224, {parameters / 1e6:.1f}M parameters",
              "observations": f"{args.obs_steps} steps", "holdout seeds": sorted(data.holdout_seeds),
              "train demos": len({int(n) for n in data.items[:, 0]}), "horizon": f"{HORIZON} predicted, {ACTION_STEPS} executed",
              "task": args.task or "all, one-hot appended to the state", "batch": args.batch_size, "steps": args.steps,
              "diffusion": "100 training steps, 16 DDIM inference steps, epsilon prediction",
              "samples": args.steps * args.batch_size, "train samples": len(data),
              "lr": "1e-4 AdamW (0.95, 0.999), weight decay 1e-6, warmup 500, cosine", "ema": "power 0.75, max 0.9999",
              "precision": "bf16 autocast" if amp else "float32", "compile": not args.no_compile}
    if not args.no_wandb:
        import wandb
        wandb_env("diffusion-policy", root, recipe, tags=("diffusion", *([args.task] if args.task else [])))
        wandb.init(name=args.exp_name, config={**recipe, "seed": args.seed, "dataset": str(root), "output": str(out)})
    if not args.no_compile:
        model.unet = torch.compile(model.unet)
        for encoder in model.rgb_encoder:
            encoder.backbone = torch.compile(encoder.backbone)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.95, 0.999), eps=1e-8, weight_decay=1e-6,
                                  fused=cuda)
    schedule = get_cosine_schedule_with_warmup(optimizer, 500, args.steps)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True,
                        pin_memory=cuda, persistent_workers=args.workers > 0,
                        prefetch_factor=4 if args.workers > 0 else None)
    per_task = max(16, 128 // len(data.prompts))
    eval_batch, eval_tasks = evaluation_set(data, data.items, per_task)
    holdout_batch, holdout_tasks = evaluation_set(data, data.holdout, per_task) if len(data.holdout) else (None, None)
    model_parameters, ema_parameters = list(model.parameters()), list(ema.parameters())
    print(f"{len({int(n) for n in data.items[:, 0]})} training demos, {len(data)} samples, {len(data.holdout)} held out ({len(data.holdout_seeds)} demos), {len(data.prompts)} tasks, {parameters / 1e6:.1f}M parameters, {args.steps} steps, "
          f"{args.workers} workers, {'bf16' if amp else 'fp32'}, compile {not args.no_compile}", flush=True)

    def save(step):
        path = out / f"step_{step}.pt"
        torch.save({"model": ema.state_dict(), "stats": data.stats, "prompts": data.prompts, "step": step,
                    "state_dim": data.states[0].shape[1], "n_obs_steps": args.obs_steps, "dataset": str(root),
                    "holdout_seeds": sorted(data.holdout_seeds), "recipe": recipe}, path)
        print(f"saved {path}", flush=True)

    step, batches, wait = 0, iter(()), 0.0
    sums = torch.zeros(2, device=args.device)  # loss, gradient norm
    clock = time.perf_counter()
    while step < args.steps:
        fetched = time.perf_counter()
        try:
            batch = next(batches)
        except StopIteration:
            batches = iter(loader)
            continue
        wait += time.perf_counter() - fetched
        batch = to_device(batch, args.device)
        if step == 0 and not args.no_wandb:
            frames = batch["observation.images"][0, -1].permute(0, 2, 3, 1).cpu().numpy()
            wandb.log({"camera_views": [wandb.Image(f, caption=c) for f, c in zip(frames, CAMERAS.values())]}, step=0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss = model.compute_loss(batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model_parameters, float("inf"))
        optimizer.step()
        schedule.step()
        decay = ema_decay(step)
        with torch.no_grad():
            torch._foreach_lerp_(ema_parameters, model_parameters, 1 - decay)
        sums += torch.stack((loss.detach().float(), grad_norm.float()))
        step += 1
        if step % args.log_steps == 0:
            loss_mean, grad_mean = (sums / args.log_steps).tolist()
            elapsed = time.perf_counter() - clock
            if not math.isfinite(loss_mean):
                raise RuntimeError(f"loss {loss_mean} at step {step}")
            logs = {"train/loss": loss_mean, "train/grad_norm": grad_mean, "train/lr": schedule.get_last_lr()[0],
                    "train/ema_decay": decay, "perf/s_per_step": elapsed / args.log_steps,
                    "perf/samples_per_s": args.log_steps * args.batch_size / elapsed,
                    "perf/data_wait_fraction": wait / elapsed,
                    "perf/gpu_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else 0.0,
                    "train/epoch": step * args.batch_size / len(data)}
            if step % args.eval_steps == 0:
                logs.update(evaluate(ema, eval_batch, eval_tasks, data, args.device, amp))
                if holdout_batch is not None:
                    logs.update(evaluate(ema, holdout_batch, holdout_tasks, data, args.device, amp, "holdout"))
            print(f"step {step}: " + ", ".join(f"{k.replace('holdout/', 'holdout_').split('/')[-1]} {v:.4g}"
                                               for k, v in logs.items() if k.count("/") == 1), flush=True)
            if not args.no_wandb:
                wandb.log(logs, step=step)
            sums.zero_()
            wait, clock = 0.0, time.perf_counter()
        if step % args.save_steps == 0 or step == args.steps:
            save(step)


if __name__ == "__main__":
    main()
