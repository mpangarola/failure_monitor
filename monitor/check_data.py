"""Checks that a policy's monitor data meets the benchmark protocol (monitor/benchmark.py PROTOCOL) before training:
per task, enough confirmed failures (100), policy successes (65 = 45 training + 20 evaluation) and expert demos (200)
in the dataset, 30 clean calibration successes on their own seeds (800000 + 1000 x task index), no seed shared between
the three sets, one policy checkpoint per task across dataset and calibration, and the same activation layers and
widths everywhere. Loading every episode with monitor.data also checks that each executed action is its decision's
predicted chunk. Writes <out>/data_check.md and exits non-zero on any failed check.

    python -m monitor.check_data --dataset outputs/dp_dataset --demos outputs/dp_demos \
        --calibration outputs/dp_calibration --out outputs/dp_calibration
"""

import argparse
import json
import sys
from pathlib import Path

from monitor import data

TASKS = ["pour_marbles", "nest_cups", "sort_then_stack", "load_drawer_and_close", "put_blocks_in_bin",
         "carry_stack_to_shelf"]
INDEX = TASKS + ["insert_block_in_slot"]  # calibration seed blocks, as monitor/record_calibration.sh


def checkpoints(root):
    """Checkpoint file names in the manifests of every recording under root."""
    return {Path(json.loads(p.read_text())["metadata"].get("checkpoint", "?")).name for p in root.rglob("manifest.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--demos", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", default=TASKS)
    parser.add_argument("--failures", type=int, default=100)
    parser.add_argument("--successes", type=int, default=65)
    parser.add_argument("--demo-count", type=int, default=200)
    parser.add_argument("--calibration-successes", type=int, default=30)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    lines = ["| Task | confirmed failures | policy successes | demos | calibration successes | checkpoint | widths | problems |",
             "|---|---|---|---|---|---|---|---|"]
    bad = []
    for task in args.tasks:
        problems = []
        main_eps = data.load_rollouts([args.dataset / task], slice(None), slice(None), task=task)
        demos = data.load_rollouts([args.demos / task], slice(None), slice(None), task=task)
        calib = data.load_rollouts([args.calibration / task], slice(None), slice(None), task=task)
        kind = lambda e: Path(e["id"]).parent.parent.name
        failures = [e for e in main_eps if e["failed"] and e["reviewed"]]
        ok = [e for e in main_eps if not e["failed"] and not e["suboptimal"] and kind(e) == "real"]
        cal_ok = [e for e in calib if not e["failed"] and not e["suboptimal"]]
        start = 800000 + 1000 * INDEX.index(task)
        if len(failures) < args.failures:
            problems.append(f"{len(failures)} confirmed failures < {args.failures}")
        if len(ok) < args.successes:
            problems.append(f"{len(ok)} policy successes < {args.successes}")
        if len(demos) < args.demo_count or not all(e["demo"] for e in demos):
            problems.append(f"{len(demos)} demos (expected {args.demo_count} expert demos)")
        if len(cal_ok) < args.calibration_successes:
            problems.append(f"{len(cal_ok)} calibration successes < {args.calibration_successes}")
        if any(not start <= e["seed"] < start + 1000 for e in calib):
            problems.append(f"calibration seeds outside {start}-{start + 999}")
        seeds = [{e["seed"] for e in s} for s in (main_eps, demos, calib)]
        if seeds[0] & seeds[2] or seeds[1] & seeds[2] or seeds[0] & seeds[1]:
            problems.append("a seed is shared between dataset, demos and calibration")
        ckpt = checkpoints(args.dataset / task) | checkpoints(args.calibration / task)
        if len(ckpt) != 1:
            problems.append(f"checkpoints differ: {sorted(ckpt)}")
        widths = {tuple((k, v.shape[1:]) for k, v in sorted(e["z"].items())) for e in main_eps + demos + calib}
        if len(widths) != 1:
            problems.append(f"activation widths differ: {sorted(widths)}")
        lines.append(f"| {task} | {len(failures)} | {len(ok)} | {len(demos)} | {len(cal_ok)} | {', '.join(sorted(ckpt))} | "
                     f"{'; '.join(f'{k} {s}' for k, s in next(iter(widths)))} | {'; '.join(problems) or 'ok'} |")
        bad += [f"{task}: {p}" for p in problems]
        print(lines[-1], flush=True)
    lines += ["", "All checks passed." if not bad else "FAILED:\n" + "\n".join(f"- {b}" for b in bad)]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "data_check.md").write_text("\n".join(lines) + "\n")
    print(lines[-1])
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
