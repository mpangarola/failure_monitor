"""Serve a trained pi0.5 checkpoint over openpi's websocket protocol; run inside the openpi environment."""

import argparse
import logging
from pathlib import Path

from openpi.policies import policy_config
from openpi.serving import websocket_policy_server


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--registered-config", action="store_true", help="use the exact config registered in the training OpenPI checkout")
    parser.add_argument("--checkpoint", required=True, help="step folder, e.g. outputs/baselines/pi05/checkpoints/pi05_fr3_lora/<exp>/29999")
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1", help="bind address; use 0.0.0.0 for remote clients")
    parser.add_argument("--hidden", action="store_true", help="also return the pooled PaliGemma activations used by the P² probe")
    parser.add_argument("--action-hidden", action="store_true", help="with --hidden, also return fixed-noise action-expert activations")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)

    if args.registered_config:
        from openpi.training.config import get_config
        config = get_config(args.config)
    else:
        from policies.pi05.config import make_config
        config = make_config(args.config, args.repo_id, exp_name="serve", wandb=False)
    from policies.pi05.config import external_camera
    from policies.pi05.hidden import HiddenPolicy, SeededPolicy
    policy = policy_config.create_trained_policy(config, args.checkpoint)
    # external_camera lets the client refuse a 2-camera evaluation of a 3-camera checkpoint (and the reverse), which
    # FR3Inputs would otherwise run with a black or unexpected third image; noise_key = per-episode sampling noise.
    metadata = {**(policy.metadata or {}), "checkpoint": str(Path(args.checkpoint).resolve()), "config": args.config,
                "repo_id": args.repo_id, "hidden": args.hidden or args.action_hidden,
                "external_camera": external_camera(args.repo_id), "noise_key": True}
    if args.hidden or args.action_hidden:
        policy = HiddenPolicy(policy, metadata, action_expert=args.action_hidden)
        metadata = policy.metadata
    else:
        policy = SeededPolicy(policy)
    server = websocket_policy_server.WebsocketPolicyServer(policy=policy, host=args.host, port=args.port, metadata=metadata)
    server.serve_forever()


if __name__ == "__main__":
    main()
