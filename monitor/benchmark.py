"""Full monitor benchmark of one policy: our method and the paper baselines on the same splits (monitor.run_split), for
  - general: one monitor trained on every task, evaluated on each task's held-out episodes;
  - unseen: leave one task out, with a scalability curve: k failures + k policy successes of the held-out task added
    to training, for every k in --shots (0 = the task never seen);
  - unseen_failures: leave one task out, but its training-split successes (policy successes and expert demos) join
    training for every method, none of its failures (a new task comes with demos; its failures are unseen).
Runs go to <out>/<method>/general/seed_<s>, <out>/<method>/unseen_<task>/shots_<k>/seed_<s> and
<out>/<method>/unseenfail_<task>/seed_<s> (finished runs are
skipped, so the script can be stopped and restarted); then every metric (live AUROC; TPR, TNR, balanced accuracy and
recoveries flagged at each task's threshold from its 30 calibration successes) is aggregated over seeds into
<out>/report.md, report.json and table.tex.

    python -m monitor.benchmark --policy dp --out outputs/benchmark/dp
    python -m monitor.benchmark --policy pi05 --dataset pi_dataset --demo-root pi_demos --out monitor_pi/benchmark \
        --methods ours safe embedding --seeds 0 1 2 --shots 0 5 10 20 30 --jobs 4 --gpu-jobs 1
    python -m monitor.benchmark --policy dp --out outputs/benchmark/dp --report   # aggregate only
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

# load_drawer_and_close left out (user 2026-11-26: too hard to get visible failures; pi0.5 fails it by stalling)
TASKS = ["pour_marbles", "nest_cups", "sort_then_stack", "put_blocks_in_bin", "carry_stack_to_shelf"]
OURS = "--kinds forward --pooling attention --prefix-negatives 2 --residual relative --residual-dims 32"
# Per policy: recordings, expert-demo activations, calibration successes (30 per task, seeds 800000 + 1000 x task index,
# monitor/record_calibration.sh; they set every method's alarm thresholds) and the feature layers.
POLICIES = {
    "dp": dict(dataset="data/diffusion_policy/rollouts", demo_root="data/diffusion_policy/expert_demos",
               calibration="data/diffusion_policy/calibration",
               features="--layer 0 --action-layer -1 --safe-layer -1 --ood-layer -1 --fd-layer 0 --fiper-layer 0"),
    "pi05": dict(dataset="data/pi05/rollouts", demo_root="data/pi05/expert_demos", calibration="data/pi05/calibration",
                 features="--layer 10 --action-layer 10 --safe-layer -1 --ood-layer -1 --fd-layer -1 --fiper-layer -1"),
    "groot": dict(dataset="data/groot/rollouts", demo_root="data/groot/expert_demos", calibration="data/groot/calibration",
                  features="--layer 50% --action-layer -1 --safe-layer -1 --ood-layer -1 --fd-layer -1 --fiper-layer -1"),
    "openvla_oft": dict(dataset="data/openvla_oft/rollouts", demo_root="data/openvla_oft/expert_demos",
                        calibration="data/openvla_oft/calibration",
                        features="--layer 50% --action-layer -1 --safe-layer -1 --ood-layer -1 --fd-layer -1 --fiper-layer -1"),
}
# The data protocol of every task and policy: 80 failures (72 train + 8 validation) and 45 policy successes (40 + 5) for
# training, 20 + 20 for evaluation (run_split defaults), plus 200 expert demos and 30 calibration successes.
PROTOCOL = "--train-failures 80 --eval-failures 20 --eval-successes 20 --train-successes 45 --calibration-successes 30"
BASELINES = ["safe", "embedding", "fail_detect", "fiper", "p2"]
SAMPLED = ["stac", "uncertainty"]  # need sampled chunks (replay.h5, e.g. policies.diffusion.samples): not by default
GPU = {"ours", "safe", "fail_detect", "fiper"}  # embedding and p2 run on CPU
MAIN = {"ours": "forward_mil"}  # the head that is "Ours" in table.tex
METRICS = ("live_auroc", "tpr", "tnr", "balanced", "recoveries_flagged")  # run_split summary.json, live scoring


def jobs(args):
    """(output dir, run_split arguments, method) of every run, general first, then unseen by increasing k."""
    common = (f"--dataset {args.dataset} --demo-root {args.demo_root} --calibration {args.calibration} "
              f"--tasks {' '.join(args.tasks)} {PROTOCOL} "
              f"--threads {args.threads} {args.features} {args.extra}")
    out = []
    for method in args.methods:
        own = OURS + " " + args.ours_args if method == "ours" else f"--baseline {method} {args.baseline_args}"
        for seed in args.seeds:
            base = f"--split-seed {seed} --seed {seed} {common} {own}"
            if "general" in args.settings:
                out.append((args.out / method / "general" / f"seed_{seed}", base, method))
            if "unseen" in args.settings:
                for k in args.shots:
                    for task in args.holdouts:
                        out.append((args.out / method / f"unseen_{task}" / f"shots_{k}" / f"seed_{seed}",
                                    f"{base} --holdout {task}" + (f" --holdout-shots {k}" if k else ""), method))
            if "unseen_failures" in args.settings:
                for task in args.holdouts:
                    out.append((args.out / method / f"unseenfail_{task}" / f"seed_{seed}",
                                f"{base} --holdout {task} --holdout-successes", method))
    order = lambda job: ((0, 0) if job[0].parent.name == "general" else (1, 0) if job[0].parent.name.startswith("unseenfail_")
                         else (2, int(job[0].parent.name.split("_")[1])))
    return sorted(out, key=order)


def run(job, args):
    out, arguments, method = job
    if (out / "summary.json").exists():
        return "skipped"
    out.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "monitor.run_split", "--out", str(out), *shlex.split(arguments)]
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), PYTHONHASHSEED="0", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    if method not in GPU:
        env["CUDA_VISIBLE_DEVICES"] = ""
    with open(f"{out}.log", "w") as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    status = "done" if code == 0 else f"FAILED ({Path(f'{out}.log').read_text().strip().splitlines()[-1][:200]})"
    print(f"{status}: {out}", flush=True)
    return status


def collect(args):
    """Every finished run -> rows (method, head, setting, k, task, seed, metrics)."""
    rows = []
    for summary in sorted(args.out.glob("*/*/**/seed_*/summary.json")):
        parts = summary.relative_to(args.out).parts
        method, seed = parts[0], int(parts[-2].split("_")[1])
        for key, metrics in json.loads(summary.read_text()).items():
            if "(own normalization)" in key:
                continue
            head, _, task = key.partition(" [")
            if parts[1] == "general":
                row = dict(setting="general", k=None, task=task.rstrip("]"))
            elif parts[1].startswith("unseenfail_"):
                row = dict(setting="unseen_failures", k=None, task=parts[1][len("unseenfail_"):])
            else:
                row = dict(setting="unseen", k=int(parts[2].split("_")[1]), task=parts[1][len("unseen_"):])
            rows.append(dict(row, method=method, head=head, seed=seed, **{m: metrics.get(m) for m in METRICS}))
    return rows


def split_check(args):
    """Every method must see the identical split per (setting, task, k, seed): hash of each run's (episode, role) list.
    Returns the mismatching run keys."""
    import hashlib
    hashes = {}
    for protocol in args.out.glob("*/*/**/seed_*/protocol.json"):
        parts = protocol.relative_to(args.out).parts
        roles = sorted((e["id"], e["role"]) for e in json.loads(protocol.read_text())["episodes"])
        hashes.setdefault("/".join(parts[1:-1]), {})[parts[0]] = hashlib.sha1(repr(roles).encode()).hexdigest()
    return sorted(key for key, by_method in hashes.items() if len(set(by_method.values())) > 1)


def common_seeds(rows, setting, k, tasks, methods):
    """Seeds every method finished on every task of this setting: the only seeds any method is averaged over."""
    done = lambda m, s: {r["task"] for r in rows if r["method"] == m and r["seed"] == s and r["setting"] == setting
                         and r["k"] == k} >= set(tasks)
    return sorted(s for s in {r["seed"] for r in rows} if all(done(m, s) for m in methods))


def mean(values):
    values = [v for v in values if v is not None]
    return (float(np.mean(values)), float(np.std(values))) if values else (None, None)


def report(args):
    rows = collect(args)
    if not rows:
        print("no finished runs")
        return
    heads = sorted({(r["method"], r["head"]) for r in rows}, key=lambda h: (h[0] != "ours", h))
    fmt = lambda m: "--" if m[0] is None else f"{m[0]:.3f} ± {m[1]:.3f}"
    pick = lambda **kw: [r for r in rows if all(r[k] == v for k, v in kw.items())]

    methods = sorted({r["method"] for r in rows})

    def task_mean(method, head, metric, seeds, **kw):
        """Per seed, the mean over tasks; then mean ± std over the seeds every method finished."""
        per_seed = {}
        for r in pick(method=method, head=head, **kw):
            if r["seed"] in seeds:
                per_seed.setdefault(r["seed"], []).append(r[metric])
        return mean([np.mean([v for v in values if v is not None]) for values in per_seed.values()
                     if any(v is not None for v in values)])

    mismatched = split_check(args)
    config = json.loads((args.out / "config.json").read_text()) if (args.out / "config.json").exists() else {}
    summary, lines = {}, [f"# Monitor benchmark: {args.policy}", "",
                          f"Code {config.get('git_commit', '?')}{' (uncommitted changes)' if config.get('git_dirty') else ''}. "
                          "Every method is trained and scored by monitor.run_split on the identical split (same seeds, "
                          "same training / validation / evaluation episodes, same few-shot episodes, nested over k), "
                          "selects its settings on the validation episodes only, and is scored with the same metrics and "
                          "the same threshold rule. A setting is averaged only over the seeds that every method finished.",
                          "", "Split check: " + ("identical split for every method in every run" if not mismatched else
                          f"**MISMATCH in {len(mismatched)} runs: {', '.join(mismatched[:5])}**"), "",
                          "Mean over tasks, then mean ± std over seeds. Live monitors: an episode's score is the highest "
                          "online score while it runs. AUROC on the evaluation episodes; TPR / TNR / balanced accuracy and "
                          "recoveries flagged at each task's threshold, the 95th percentile of its calibration successes.", ""]
    settings = [("general", None)] if "general" in args.settings else []
    settings += [("unseen", k) for k in args.shots] if "unseen" in args.settings else []
    settings += [("unseen_failures", None)] if "unseen_failures" in args.settings else []
    for setting, k in settings:
        title = {"general": "General (one monitor, all tasks)",
                 "unseen_failures": "Unseen failures (the new task's successes in training, none of its failures)"
                 }.get(setting, f"Unseen task, {k} + {k} shots")
        seeds = common_seeds(rows, setting, k, args.tasks if setting == "general" else args.holdouts, methods)
        lines += [f"## {title}", "", f"Seeds: {', '.join(map(str, seeds)) or 'none finished by every method yet'}", "", "| Method | Head | AUROC | TPR | TNR | Bal. acc. | recoveries | " +
                  " | ".join(t.split("_")[0] for t in (args.tasks if setting == "general" else args.holdouts)) + " |",
                  "|---|---|---|---|---|---|---|" + "---|" * len(args.tasks if setting == "general" else args.holdouts)]
        for method, head in heads:
            kw = dict(setting=setting, k=k)
            metrics = {m: task_mean(method, head, m, seeds, **kw) for m in METRICS}
            if metrics["live_auroc"][0] is None:
                continue
            summary.setdefault(f"{setting}" + (f"_{k}" if k is not None else ""), {})[f"{method}/{head}"] = metrics
            per_task = [mean([r["live_auroc"] for r in pick(method=method, head=head, task=t, **kw)
                              if r["seed"] in seeds])[0]
                        for t in (args.tasks if setting == "general" else args.holdouts)]
            lines.append(f"| {method} | {head} | " + " | ".join(fmt(metrics[m]) for m in METRICS) + " | "
                         + " | ".join("--" if v is None else f"{v:.2f}" for v in per_task) + " |")
        lines.append("")
    if "unseen" in args.settings and len(args.shots) > 1:
        lines += ["## Scalability on unseen tasks (AUROC vs shots)", "",
                  "| Method | Head | " + " | ".join(f"k={k}" for k in args.shots) + " |", "|---|---|" + "---|" * len(args.shots)]
        for method, head in heads:
            values = [summary.get(f"unseen_{k}", {}).get(f"{method}/{head}", {}).get("live_auroc", (None,))[0]
                      for k in args.shots]
            if any(v is not None for v in values):
                lines.append(f"| {method} | {head} | " + " | ".join("--" if v is None else f"{v:.3f}" for v in values) + " |")
        lines.append("")
    (args.out / "report.md").write_text("\n".join(lines))
    (args.out / "report.json").write_text(json.dumps(summary, indent=1))
    table(args, summary, heads)
    print("\n".join(lines))


def table(args, summary, heads):
    """LaTeX rows (General, Unseen with k = 0) of this policy, AUROC x 100, best per column in bold."""
    keep = [(m, h) for m, h in heads if m != "ours" or h == MAIN["ours"]]
    cols = [(c, t) for c, t in (("general", "General"), ("unseen_0", "Unseen"), ("unseen_failures", "Unseen failures"))
            if c in summary]
    value = lambda c, m, h: summary.get(c, {}).get(f"{m}/{h}", {}).get("live_auroc", (None,))[0]
    best = {c: max([v for m, h in keep if (v := value(c, m, h)) is not None], default=None) for c, _ in cols}
    cell = lambda c, m, h: ("--" if (v := value(c, m, h)) is None else
                            (r"\textbf{%.1f}" if v == best[c] else "%.1f") % (100 * v))
    name = lambda m, h: "Ours" if m == "ours" else f"{m} ({h})"
    rows = [f"{name(m, h).replace('_', ' ')} & " + " & ".join(cell(c, m, h) for c, _ in cols) + r" \\" for m, h in keep]
    (args.out / "table.tex").write_text(f"% {args.policy}: " + " & ".join(t for _, t in cols) + "\n" + "\n".join(rows) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", required=True, help=f"preset of paths and layers: {', '.join(POLICIES)} "
                        "(any other name: give --dataset, --demo-root, --calibration and --features)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", help="annotated recordings, one folder per task (default: the preset's)")
    parser.add_argument("--demo-root", help="expert-demo activations, one folder per task (default: the preset's)")
    parser.add_argument("--calibration", help="calibration successes, one folder per task (default: the preset's)")
    parser.add_argument("--features", help="feature-layer arguments of run_split (default: the preset's)")
    parser.add_argument("--tasks", nargs="+", default=TASKS)
    parser.add_argument("--holdouts", nargs="+", help="tasks to leave out (default: every task)")
    parser.add_argument("--settings", nargs="+", default=["general", "unseen", "unseen_failures"],
                        choices=["general", "unseen", "unseen_failures"])
    parser.add_argument("--shots", type=int, nargs="+", default=[0, 5, 10, 20, 30],
                        help="k failures + k policy successes of the held-out task added to training")
    parser.add_argument("--methods", nargs="+", default=["ours", *BASELINES], choices=["ours", *BASELINES, *SAMPLED])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--ours-args", default="", help="extra arguments of our method (e.g. '--hidden 1024')")
    parser.add_argument("--baseline-args", default="", help="extra arguments of the baselines (e.g. '--safe-epochs 500')")
    parser.add_argument("--extra", default="", help="extra run_split arguments for every run (e.g. '--train-failures 60')")
    parser.add_argument("--jobs", type=int, default=2, help="parallel CPU runs (embedding, p2)")
    parser.add_argument("--gpu-jobs", type=int, default=1, help="parallel GPU runs (ours, safe, fail_detect, fiper)")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads per run")
    parser.add_argument("--dry-run", action="store_true", help="print the runs and exit")
    parser.add_argument("--report", action="store_true", help="only aggregate the finished runs")
    args = parser.parse_args()
    preset = POLICIES.get(args.policy, {})
    for key in ("dataset", "demo_root", "calibration", "features"):
        if getattr(args, key) is None:
            if key not in preset:
                parser.error(f"--{key.replace('_', '-')} is required for policy {args.policy!r}")
            setattr(args, key, preset[key])
    args.holdouts = args.holdouts or args.tasks
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.report:
        git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
        import torch
        config = dict(vars(args), out=str(args.out), git_commit=git("rev-parse", "HEAD"),
                      git_dirty=bool(git("status", "--porcelain", "--", "monitor")), python=sys.version.split()[0],
                      torch=torch.__version__, numpy=np.__version__)
        previous = args.out / "config.json"
        if previous.exists():
            old = json.loads(previous.read_text())
            changed = [k for k in ("dataset", "demo_root", "calibration", "features", "tasks", "ours_args", "baseline_args", "extra")
                       if old.get(k) != config[k]]
            if changed:
                parser.error(f"{args.out} was run with different {', '.join(changed)}: use another --out")
        previous.write_text(json.dumps(config, indent=1))
        todo = jobs(args)
        (args.out / "runs.txt").write_text("".join(f"{o}\t{a}\n" for o, a, _ in todo))
        print(f"{len(todo)} runs ({sum((o / 'summary.json').exists() for o, _, _ in todo)} finished)", flush=True)
        if args.dry_run:
            for out, arguments, _ in todo:
                print(f"python -m monitor.run_split --out {out} {arguments}")
            return
        with ThreadPoolExecutor(args.jobs) as cpu, ThreadPoolExecutor(args.gpu_jobs) as gpu:
            futures = [(gpu if method in GPU else cpu).submit(run, (out, a, method), args) for out, a, method in todo]
            failed = sum(f.result().startswith("FAILED") for f in futures)
        print(f"{failed} runs failed" if failed else "all runs finished", flush=True)
    report(args)


if __name__ == "__main__":
    main()
