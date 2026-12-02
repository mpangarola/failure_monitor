"""Settings search for our method without touching the benchmark's evaluation: every run is monitor.run_split --tune
(the split's evaluation episodes left out, an inner evaluation set drawn from its training pool), in the general and
unseen-failures settings of monitor.benchmark, one setting changed at a time from the benchmark's. Score = mean of the
two settings' inner live AUROC (mean over tasks) of the forward_mil head.

    python -m monitor.tune --out outputs/tuning/dp --seeds 0
    python -m monitor.tune --out outputs/tuning/dp --seeds 0 --report
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from monitor.benchmark import OURS, POLICIES, PROTOCOL, TASKS

CONFIGS = {  # name -> extra arguments after the benchmark's own (later flags override earlier ones)
    "base": "",
    "task_norm": "--task-norm",
    "prefix_0": "--prefix-negatives 0",
    "prefix_4": "--prefix-negatives 4",
    "dims_16": "--residual-dims 16",
    "dims_64": "--residual-dims 64",
    "residual_raw": "--residual raw",
    "hidden_128": "--hidden 128",
    "hidden_512": "--hidden 512",
    "pooling_hybrid": "--pooling hybrid",
    "ae_layer_mid": "--action-layer 1",
    "wm_nll": "--wm-loss nll",
    "wd_1e-3": "--weight-decay 1e-3",
    "lr_3e-4": "--lr 3e-4",
    "head_100": "--head-epochs 100",
    "demos_50": "--demos-per-task 50",
    "demos_0": "--demos-per-task 0",
    "knn_10": "--knn 10",  # adds forward_knn and forward_residual_knn beside the heads
    # combinations of the best single changes (seed 0 search, 2026-11-25), confirmed on seeds 0-2
    "h512_h100": "--hidden 512 --head-epochs 100 --knn 10",
    "combo": "--hidden 512 --head-epochs 100 --residual-dims 64 --action-layer 1 --pooling hybrid --knn 10",
    # the final setting plus the success-only novelty scores (forward_novelty, forward_mil+novelty)
    "combo_novelty": "--hidden 512 --head-epochs 100 --residual-dims 64 --action-layer 1 --pooling hybrid --knn 10 "
                     "--success-scores 10",
    # MIL trained on the live alarm's causal attention score (user 2026-11-25), alone and with hybrid's Top-K loss
    "combo_causal": "--hidden 512 --head-epochs 100 --residual-dims 64 --action-layer 1 --pooling causal_attention "
                    "--knn 10 --success-scores 10",
    # + a 2-step world model (forward2_mil on [observation, r^2], multi_mil on [observation, r^1, r^2]; user 2026-11-25)
    "combo_h2": "--hidden 512 --head-epochs 100 --residual-dims 64 --action-layer 1 --pooling hybrid --horizons 1 2 "
                "--knn 10 --success-scores 10",
    # Deep SAD head (one distance-from-normal score, failures push the boundary; user 2026-11-25)
    "combo_sad": "--hidden 512 --head-epochs 100 --residual-dims 64 --action-layer 1 --pooling sad "
                 "--knn 10 --success-scores 10",
    "combo_sad_sn": "--hidden 512 --head-epochs 100 --residual-dims 64 --action-layer 1 --pooling sad --sad-spectral "
                    "--knn 10 --success-scores 10",
    "combo_sad_top05": "--hidden 512 --head-epochs 100 --residual-dims 64 --action-layer 1 --pooling sad --sad-topk 0.05 "
                       "--knn 10 --success-scores 10",
    "combo_sad_top0": "--hidden 512 --head-epochs 100 --residual-dims 64 --action-layer 1 --pooling sad --sad-topk 0 "
                      "--knn 10 --success-scores 10",
    # Deep SAD overnight search (user 2026-11-25): one setting changed at a time, plus two combinations
    "combo_sad_dim8": "--hidden 512 --head-epochs 100 --residual-dims 64 --action-layer 1 --pooling sad --knn 10 --success-scores 10 --sad-dim 8",
    "combo_sad_dim128": "--hidden 512 --head-epochs 100 --residual-dims 64 --action-layer 1 --pooling sad --knn 10 --success-scores 10 --sad-dim 128",
    "combo_sad_eta03": "--hidden 512 --head-epochs 100 --residual-dims 64 --action-layer 1 --pooling sad --knn 10 --success-scores 10 --sad-eta 0.3",
    "combo_sad_eta3": "--hidden 512 --head-epochs 100 --residual-dims 64 --action-layer 1 --pooling sad --knn 10 --success-scores 10 --sad-eta 3",
    "combo_sad_h12": "--hidden 512 --head-epochs 100 --residual-dims 64 --action-layer 1 --pooling sad --knn 10 --success-scores 10 --horizons 1 2",
    "combo_sad_topk0_eta3": "--hidden 512 --head-epochs 100 --residual-dims 64 --action-layer 1 --pooling sad --knn 10 --success-scores 10 --sad-topk 0 --sad-eta 3",
    "combo_sad_sn_top0": "--hidden 512 --head-epochs 100 --residual-dims 64 --action-layer 1 --pooling sad --knn 10 --success-scores 10 --sad-spectral --sad-topk 0",
    # the paper baselines on the same tuning splits (user 2026-11-25: compare the variants with the baselines)
    **{f"base_{m}": f"--baseline {m}" for m in ("fiper", "embedding", "safe", "fail_detect", "p2")},
    "combo_causal_hybrid": "--hidden 512 --head-epochs 100 --residual-dims 64 --action-layer 1 --pooling causal_hybrid "
                           "--knn 10 --success-scores 10",
}
# The final setting (Deep SAD on [observation, 1-, 2-, 4-step residuals], the condition-matched protocol of the paper
# tables) and one change at a time, no architecture change (user 2026-11-29: tune it for pi0.5, keep generalization).
# --layer / --action-layer after the policy's own feature flags override them.
FINAL = ("--hidden 512 --head-epochs 100 --residual-dims 64 --pooling sad --horizons 1 2 4 --only-heads multi_mil "
         "--exclude-failure-types slow stuck never_contacted --match-conditions "
         "--success-conditions real natural noise_1cm noise_05cm clutter friction_008 friction_015")
CONFIGS.update({"final": FINAL, **{f"final_{k}": f"{FINAL} {v}" for k, v in {
    "vlm6": "--layer 6", "vlm14": "--layer 14", "vlm18": "--layer 18",
    "ae6": "--action-layer 6", "ae14": "--action-layer 14", "ae18": "--action-layer 18",
    "dims32": "--residual-dims 32", "dims128": "--residual-dims 128",
    "saddim16": "--sad-dim 16", "saddim64": "--sad-dim 64", "eta03": "--sad-eta 0.3", "eta3": "--sad-eta 3",
    "h12": "--horizons 1 2", "h1248": "--horizons 1 2 4 8",
    "hidden256": "--hidden 256", "ep50": "--head-epochs 50", "ep200": "--head-epochs 200"}.items()}})


def runs(args):
    preset = POLICIES[args.policy]
    common = (f"--dataset {preset['dataset']} --demo-root {preset['demo_root']} --tasks {' '.join(TASKS)} {PROTOCOL} "
              f"--threads {args.threads} {preset['features']} {OURS} --tune")
    common = common.replace(" --calibration-successes 30", "")
    out = []
    for name in args.configs:
        for seed in args.seeds:
            base = f"--split-seed {seed} --seed {seed} {common} {CONFIGS[name]}"
            out.append((args.out / name / "general" / f"seed_{seed}", base))
            out += [(args.out / name / f"unseenfail_{t}" / f"seed_{seed}", f"{base} --holdout {t} --holdout-successes")
                    for t in TASKS]
    return out


def run(job):
    out, arguments = job
    if (out / "summary.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "run.log", "w") as log:
        status = subprocess.call([sys.executable, "-m", "monitor.run_split", "--out", str(out), *shlex.split(arguments)],
                                 stdout=log, stderr=subprocess.STDOUT,
                                 env={**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    print(f"{'done' if status == 0 else 'FAILED'}: {out}", flush=True)


def report(args):
    lines = ["| Config | Head | General | Unseen failures | Score | runs |", "|---|---|---|---|---|---|"]
    scores = {}
    for name, HEAD in ((n, h) for n in args.configs for h in args.heads):
        general, unseen = [], []
        for seed in args.seeds:
            f = args.out / name / "general" / f"seed_{seed}" / "summary.json"
            if f.exists():
                s = json.loads(f.read_text())
                if f"{HEAD} [{TASKS[0]}]" not in s:
                    continue
                general.append(np.mean([s[f"{HEAD} [{t}]"]["live_auroc"] for t in TASKS]))
            for t in TASKS:
                f = args.out / name / f"unseenfail_{t}" / f"seed_{seed}" / "summary.json"
                if f.exists() and HEAD in (s := json.loads(f.read_text())):
                    unseen.append(s[HEAD]["live_auroc"])
        done = len(general) + len(unseen)
        if not done:
            continue
        g, u = (np.mean(v) if v else np.nan for v in (general, unseen))
        scores[name, HEAD] = (g + u) / 2
        lines.append(f"| {name} | {HEAD} | {g:.3f} | {u:.3f} | {scores[name, HEAD]:.3f} | "
                     f"{done}/{len(args.seeds) * (1 + len(TASKS))} |")
    print("\n".join(lines))
    (args.out / "report.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", default="dp", choices=list(POLICIES))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--heads", nargs="+", default=["forward_mil"], help="heads to report")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if not args.report:
        # A general run (every task at once) takes ~5.4 GB of GPU memory, too much beside another run on an 8 GB GPU:
        # the per-task runs go args.jobs at a time, then the general runs one at a time.
        jobs = runs(args)
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(run, [j for j in jobs if j[0].parent.name != "general"]))
        for job in (j for j in jobs if j[0].parent.name == "general"):
            run(job)
    report(args)


if __name__ == "__main__":
    main()
