"""Fine-tune pi0.5 on an FR3 LeRobot dataset with openpi; run inside the openpi environment."""

import argparse
import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME

import openpi.shared.nnx_utils as nnx_utils
import openpi.shared.normalize as normalize
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils

from policies.cartesian import model_state
from policies.common import episodes
from policies.pi05.config import CONFIGS, OPENPI_DIR, make_config


def load_openpi_script(name):
    """Import one of openpi's scripts/*.py, which are not part of the installed openpi package."""
    spec = importlib.util.spec_from_file_location(f"openpi_script_{name}", OPENPI_DIR / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compute_norm_stats(config):
    """Write the state/action statistics next to the config's assets: mean, std and 1 % / 99 % quantiles of the model
    state and of every element of the anchored chunks, the values openpi's scripts/compute_norm_stats.py gets through
    the data loader (FR3Inputs: model_state and anchored_actions), computed straight from the parquet files: a minute
    for 900k frames instead of 1.5 h, with exact quantiles."""
    data_config = config.data.create(config.assets_dirs, config.model)
    root = HF_LEROBOT_HOME / data_config.repo_id
    states, chunks = [], []
    for _, _, episode_states, episode_chunks in episodes(root, config.model.action_horizon):
        states.append(model_state(episode_states))
        chunks.append(episode_chunks.reshape(-1, episode_chunks.shape[-1]))
    if not states:
        raise ValueError(f"normalization needs at least one training frame under {root}")
    stats = {key: normalize.NormStats(mean=x.mean(0), std=x.std(0), q01=np.quantile(x, 0.01, axis=0),
                                      q99=np.quantile(x, 0.99, axis=0))
             for key, x in (("state", np.concatenate(states).astype(np.float64)),
                            ("actions", np.concatenate(chunks).astype(np.float64)))}
    output = config.assets_dirs / data_config.repo_id
    normalize.save(output, stats)
    print(f"wrote norm stats to {output}")


def fingerprint(root):
    files = sorted(path for folder in ("meta", "data", "videos") for path in (root / folder).rglob("*") if path.is_file())
    if not any(path.suffix == ".parquet" for path in files):
        raise FileNotFoundError(f"no LeRobot parquet frames under {root}")
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(root)).encode())
        file_digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                file_digest.update(block)
        digest.update(file_digest.digest())
    return digest.hexdigest()


def dataset_prompts(repo_id):
    """The task prompts of a LeRobot dataset (meta/tasks.jsonl), each with its number of episodes."""
    home = Path(os.environ.get("HF_LEROBOT_HOME", Path.home() / ".cache" / "huggingface" / "lerobot"))
    read = lambda name: [json.loads(line) for line in (home / repo_id / "meta" / name).read_text().splitlines() if line.strip()]
    episodes = [task for row in read("episodes.jsonl") for task in row["tasks"]]
    return [f"{row['task']} [{episodes.count(row['task'])} demos]" for row in read("tasks.jsonl")]


def check_prompt_length(config, repo_id):
    """openpi only warns and cuts the prompt when prompt + state tokens exceed max_token_len; refuse to train instead."""
    from openpi.models.tokenizer import PaligemmaTokenizer
    tokenizer = PaligemmaTokenizer(config.model.max_token_len)
    worst_state = np.full(10, 0.99)  # [xyz, 6D rotation, width], every value in a 3-digit bin
    home = Path(os.environ.get("HF_LEROBOT_HOME", Path.home() / ".cache" / "huggingface" / "lerobot"))
    for line in (home / repo_id / "meta" / "tasks.jsonl").read_text().splitlines():
        if line.strip():
            prompt = json.loads(line)["task"]
            n = int(tokenizer.tokenize(prompt, worst_state)[1].sum())
            if n >= config.model.max_token_len:
                raise ValueError(f"prompt needs {n} tokens, raise MAX_TOKEN_LEN ({config.model.max_token_len}): {prompt}")


def guard_run(config, *, resume, freeze_vision):
    home = Path(os.environ.get("HF_LEROBOT_HOME", Path.home() / ".cache" / "huggingface" / "lerobot"))
    repo_id = config.data.repo_id
    stats_path = config.assets_dirs / repo_id / "norm_stats.json"
    record_path = config.assets_dirs / repo_id / "runs" / f"{config.exp_name}.json"
    schedule = config.lr_schedule
    current = {
        "repo_id": repo_id,
        "dataset_fingerprint": fingerprint(home / repo_id),
        "norm_stats_sha256": hashlib.sha256(stats_path.read_bytes()).hexdigest(),
        "config": config.name,
        "discrete_state_input": config.model.discrete_state_input,
        "action_horizon": config.model.action_horizon,
        "num_train_steps": config.num_train_steps,
        "batch_size": config.batch_size,
        "lr_schedule": {key: getattr(schedule, key) for key in ("warmup_steps", "peak_lr", "decay_steps", "decay_lr")},
        "seed": config.seed,
        "freeze_vision": freeze_vision,
    }
    if resume:
        saved = json.loads(record_path.read_text()) if record_path.is_file() else {}
        changed = sorted(key for key in current.keys() | saved.keys() if saved.get(key) != current.get(key))
        if changed:
            raise RuntimeError(f"{', '.join(changed)} changed since {config.exp_name} started; cannot resume")
    else:
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_path.write_text(json.dumps(current, indent=2) + "\n")
    return current


def init_train_state_sharded(script, config, init_rng, mesh, *, resume):
    """openpi's scripts/train.py init_train_state, except pretrained weights reach the GPUs FSDP-sharded and frozen
    ones already in bfloat16.

    openpi replicates the loaded checkpoint (about 12 GB for pi0.5) onto every GPU before sharding it, so each GPU
    must hold the whole model; sharding the weights on the way in lets pi0.5 start on several smaller GPUs.
    """
    tx = script._optimizer.create_optimizer(config.optimizer, config.lr_schedule, weight_decay_mask=None)

    def init(rng, partial_params=None):
        rng, model_rng = jax.random.split(rng)
        model = config.model.create(model_rng)
        if partial_params is not None:
            graphdef, state = nnx.split(model)
            state.replace_by_pure_dict(partial_params)
            model = nnx.merge(graphdef, state)
        params = nnx.state(model)
        params = nnx_utils.state_map(params, config.freeze_filter, lambda p: p.replace(p.value.astype(jnp.bfloat16)))
        return training_utils.TrainState(
            step=0,
            params=params,
            model_def=nnx.graphdef(model),
            tx=tx,
            opt_state=tx.init(params.filter(config.trainable_filter)),
            ema_decay=config.ema_decay,
            ema_params=None if config.ema_decay is None else params,
        )

    train_state_shape = jax.eval_shape(init, init_rng)
    state_sharding = sharding.fsdp_sharding(train_state_shape, mesh, log=True)
    if resume:
        return train_state_shape, state_sharding
    partial_params = script._load_weights_and_validate(config.weight_loader, train_state_shape.params.to_pure_dict())
    frozen = set(train_state_shape.params.filter(config.freeze_filter).flat_state())
    cpu = jax.devices("cpu")[0]
    flat = traverse_util.flatten_dict(partial_params)
    for key in frozen & flat.keys():
        flat[key] = jax.device_put(flat[key], cpu).astype(jnp.bfloat16)
    partial_params = traverse_util.unflatten_dict(flat)
    partial_sharding = sharding.fsdp_sharding(partial_params, mesh)
    partial_params = jax.tree.map(jax.device_put, partial_params, partial_sharding)
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    train_state = jax.jit(
        init,
        donate_argnums=(1,),
        in_shardings=(replicated, partial_sharding),
        out_shardings=state_sharding,
    )(init_rng, partial_params)
    return train_state, state_sharding


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", choices=CONFIGS)
    parser.add_argument("--repo-id", required=True, help="LeRobot dataset written by policies/pi05/convert.py")
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None, help="data-loader processes (LoRA default: 8); tune for CPU/storage throughput")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing checkpoint folder with this name")
    parser.add_argument("--resume", action="store_true", help="resume only if dataset and normalization match")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--project", default=None, help="W&B project (default: the config's); WANDB_ENTITY selects the team")
    parser.add_argument("--fsdp-devices", type=int, default=1, help="GPUs to shard the model over; batch size must divide by it")
    parser.add_argument("--freeze-vision", action="store_true", help="also freeze the SigLIP image encoder (for 12 GB GPUs)")
    parser.add_argument("--keep-period", type=int, default=None, help="keep every checkpoint whose step is a multiple of this")
    parser.add_argument("--seed", type=int, default=42, help="training seed; run 3 seeds per method")
    args = parser.parse_args()
    if args.num_workers is not None and args.num_workers < 0:
        parser.error("--num-workers must be non-negative")

    build = lambda: make_config(
        args.config, args.repo_id, args.exp_name, num_train_steps=args.steps, batch_size=args.batch_size,
        wandb=not args.no_wandb, overwrite=args.overwrite, resume=args.resume,
        project=args.project, fsdp_devices=args.fsdp_devices,
        keep_period=args.keep_period, freeze_vision=args.freeze_vision, seed=args.seed,
        num_workers=args.num_workers,
    )
    config = build()
    if args.overwrite and args.resume:
        parser.error("--overwrite and --resume are mutually exclusive")
    if config.checkpoint_dir.exists() and not (args.overwrite or args.resume):
        parser.error(f"checkpoint already exists: {config.checkpoint_dir}; use --resume or a new EXP")
    if not args.resume:
        compute_norm_stats(config)
        config = build()
    if args.freeze_vision:
        print("warning: --freeze-vision freezes SigLIP, which the reference LoRA recipe trains; results are not comparable")
    check_prompt_length(config, args.repo_id)
    record = guard_run(config, resume=args.resume, freeze_vision=args.freeze_vision)
    prompts = dataset_prompts(args.repo_id)
    cameras = "front, wrist, external_left" if "observation/external_image" in str(config.data.create(
        config.assets_dirs, config.model).repack_transforms.inputs[0].structure) else "front, wrist"
    print(f"cameras: {cameras}\nprompts ({len(prompts)}):\n  " + "\n  ".join(prompts))
    os.environ.setdefault("WANDB_RUN_GROUP", args.repo_id)
    os.environ.setdefault("WANDB_ENTITY", "mpangarola")
    os.environ.setdefault("WANDB_TAGS", f"pi05,fr3,cartesian,state,{args.config}" + (",freeze-vision" if args.freeze_vision else ""))
    os.environ.setdefault("WANDB_NOTES", (
        f"FR3 π0.5 {args.config}; dataset {args.repo_id}; anchored Cartesian targets; "
        f"state input {config.model.discrete_state_input} (xyz, 6D rotation, width); "
        f"horizon {config.model.action_horizon}; freeze vision {args.freeze_vision}; seed {config.seed}; "
        f"batch {config.batch_size}; steps {config.num_train_steps}; "
        f"dataset SHA256 {record['dataset_fingerprint']}; norm stats SHA256 {record['norm_stats_sha256']}; "
        f"cameras {cameras}; prompts ({len(prompts)}): " + " | ".join(prompts)
    ))
    script = load_openpi_script("train")
    script.init_train_state = functools.partial(init_train_state_sharded, script)
    script.main(config)


if __name__ == "__main__":
    main()
