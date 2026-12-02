"""Run the standard evaluator for OFT and publish the recording only after numerical checks pass."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np


def audit(directory, checkpoint=None):
    manifest = json.loads((directory / "manifest.json").read_text())
    metadata = manifest["metadata"]
    if metadata["policy_family"] != "openvla-oft":
        raise ValueError("Expected an OFT recording")
    if checkpoint and Path(metadata["checkpoint"]).resolve() != checkpoint.resolve():
        raise ValueError("Recording checkpoint differs from requested checkpoint")
    episodes = json.loads((directory / "episodes.json").read_text())
    if not episodes or len(episodes) != metadata["episodes"] or len(episodes) != len(manifest["episodes"]):
        raise ValueError("Incomplete episode list")
    with h5py.File(directory / "trajectories.h5") as file:
        if len(file) != len(episodes):
            raise ValueError("Incomplete trajectory recording")
        for result, episode in zip(episodes, manifest["episodes"]):
            if any(result[k] != episode[k] for k in ("seed", "success", "steps")):
                raise ValueError(f"Episode metadata differs for seed {result['seed']}")
            group = file[episode["episode_id"]]
            for name, n in (("decisions/predicted_action", episode["decision_count"]),
                            ("actions/executed", episode["steps"]), ("obs/qpos", episode["steps"])):
                if (name == "decisions/predicted_action" and n == 0 and metadata.get("simulator_assistance")
                        and name not in group and np.all(group["meta/decision_id"][:] == -1)):
                    continue
                if n == 0 or len(group[name]) != n:
                    raise ValueError(f"Incomplete {group.name}/{name}")
            def check(name, value):
                if isinstance(value, h5py.Dataset) and value.dtype.kind == "f" and not np.isfinite(value[:]).all():
                    raise ValueError(f"Non-finite values in {group.name}/{name}")
            group.visititems(check)
    successes = sum(bool(e["success"]) for e in episodes)
    recorded_rate = json.loads((directory / "metrics.json").read_text())["success_rate"]
    if not np.isclose(recorded_rate, successes / len(episodes)):
        raise ValueError("Success rate differs from the recorded outcomes")
    return successes, len(episodes)


def main():
    from policies import evaluate
    from tasks import ENV_CLASSES

    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--closed-start", action="store_true")
    parser.add_argument("--task", required=True)
    parser.add_argument("--expected-checkpoint", required=True, type=Path)
    parser.add_argument("--record-dir", required=True, type=Path)
    args, rest = parser.parse_known_args()
    if args.closed_start and args.task != "sort_then_stack":
        parser.error("--closed-start applies to sort_then_stack")
    if args.record_dir.exists():
        parser.error(f"{args.record_dir} already exists")
    if args.closed_start:
        ENV_CLASSES[args.task].config["randomization"].setdefault("gripper_initial_open_probability", None)
        rest.extend(["--override", "randomization.gripper_initial_open_probability=0"])
    args.record_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{args.record_dir.name}-", dir=args.record_dir.parent))
    print(f"Recording to {stage} until validation completes", flush=True)
    sys.argv[1:] = ["--task", args.task, "--expected-checkpoint", str(args.expected_checkpoint),
                    "--record-dir", str(stage), *rest]
    evaluate.main()
    successes, total = audit(stage, args.expected_checkpoint)
    stage.rename(args.record_dir)
    print(f"{args.task}: {successes}/{total} successes, all recorded trajectories finite", flush=True)


if __name__ == "__main__":
    main()
