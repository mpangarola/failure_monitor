"""Multi-task study: every ablation of our method and every paper baseline, per task, plus multitask training and
leave-one-task-out transfer, in one command per stage. Runs are skipped when their metrics.json exists, so a stage can
be rerun after an interruption, and split across machines with --shard i/n.

    python -m monitor.study --out outputs/failure_wm/study \
        --task carry_stack_to_shelf=outputs/failure_wm/pairs29999,outputs/failure_wm/rollouts_29999 \
        --task put_blocks_in_bin=outputs/failure_wm/put29999 --stage protocol
    python -m monitor.study ... --stage ours --jobs 3 --shard 0/2      # machine A
    python -m monitor.study ... --stage ours --jobs 3 --shard 1/2      # machine B
    python -m monitor.study ... --stage baselines --jobs 2
    python -m monitor.study ... --stage transfer --jobs 3
    python -m monitor.study ... --stage report                         # ensembles + report.md

Stages: `protocol` writes the episode folds of each task, of all tasks together (`all`) and of every task left out
(`without_<task>`); `ours` the variants below on each task and on `all`; `baselines` the paper baselines likewise;
`transfer` the final method and the baselines trained without a task and scored on it, with and without its own
normalization; `report` seed ensembles and report.md (paired bootstrap against the final method).
"""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from monitor import data

# The final head: attention MIL with prefix negatives on [z^VLM, the world-model residual relative to the observed
# change, kept to its 32 main directions] (consistency.Shape); `rawresidual` is the residual vector as it was before.
RESIDUAL = '--residual relative --residual-dims 32'
HEAD = f'--pooling attention --prefix-negatives 2 {RESIDUAL}'
# Our method and its ablations: name -> method.py arguments (several heads per run; see consistency.py).
VARIANTS = {
    'final': f'--kinds forward forward_vlm joint --horizons 1 2 --feature-heads {HEAD}',
    'noprefix': f'--kinds forward forward_vlm --pooling attention {RESIDUAL}',
    'topk': f'--kinds forward forward_vlm --pooling topk:0.2 --prefix-negatives 2 {RESIDUAL}',
    'sws': f'--kinds forward forward_vlm --pooling sws_sg:0.2 --prefix-negatives 2 {RESIDUAL}',
    'rawresidual': '--kinds forward forward_vlm --pooling attention --prefix-negatives 2',
    'relative': '--kinds forward forward_vlm --pooling attention --prefix-negatives 2 --residual relative',
    'nocrossfit': f'--kinds forward forward_vlm --no-cross-fit {HEAD}',
    'nll': f'--kinds forward forward_vlm --horizons 1 2 --wm-loss nll {HEAD}',
    **{f'layer{L}': f'--kinds forward forward_vlm --layer {L} --action-layer 10 {HEAD}' for L in (2, 14, 18)},
    **{f'curve{round(100 * f)}': f'--kinds forward forward_vlm --train-fraction {f} {HEAD}' for f in (1 / 3, 2 / 3)},
}
# Paper baselines: name -> monitor.baselines.run arguments (layers: -1 = last, 56% = pi0.5's layer 10).
BASELINES = {
    'safe_ae': 'safe --safe-family action_expert --safe-layer -1',
    'safe_vlm': 'safe --safe-family vlm --safe-layer 56%',
    'fail_detect': 'fail_detect',
    'fail_detect_l10': 'fail_detect --fd-layer 56%',
    'p2': 'p2',
    'embedding_vlm': 'embedding --ood-family vlm --ood-layer 56%',
    'embedding_ae': 'embedding --ood-family action_expert --ood-layer -1',
    'fiper': 'fiper',
}
# SAFE's uncertainty baselines (`uncertainty`) need sampled chunks or token probabilities in the recordings (serve with
# --samples, or MolmoAct): run them per policy with `make baselines-monitor METHOD=uncertainty`.
# Rows of the report: label -> (run, config, method); the first is the reference.
ROWS = {
    'ours: VLM + AE WM residual': ('final', 'consistency', 'forward_mil'),
    'ours: VLM + VLM WM residual': ('final', 'consistency', 'forward_vlm_mil'),
    'ours: VLM + both WM residuals': ('final', 'consistency', 'dual_mil'),
    'ours: VLM + joint WM residual': ('final', 'consistency', 'joint_mil'),
    'ours: VLM + AE WM residual, H = 2': ('final', 'consistency', 'forward2_mil'),
    'features: VLM only': ('final', 'consistency', 'vlm_mil'),
    'residual: raw vector': ('rawresidual', 'consistency', 'forward_mil'),
    'residual: relative, every direction': ('relative', 'consistency', 'forward_mil'),
    'features: AE only': ('final', 'consistency', 'ae_mil'),
    'features: VLM + AE activation': ('final', 'consistency', 'vlm_ae_mil'),
    'no prefix negatives': ('noprefix', 'consistency', 'forward_mil'),
    'Top-K pooling': ('topk', 'consistency', 'forward_mil'),
    'SWS pooling': ('sws', 'consistency', 'forward_mil'),
    'no cross-fitting': ('nocrossfit', 'consistency', 'forward_mil'),
    'Gaussian NLL world model': ('nll', 'consistency', 'forward_mil'),
    **{f'VLM layer {L}': (f'layer{L}', 'consistency', 'forward_mil') for L in (2, 14, 18)},
    **{f'{p} % of training episodes': (f'curve{p}', 'consistency', 'forward_mil') for p in (33, 67)},
    'SAFE-MLP (AE last)': ('safe_ae', 'safe', 'safe_mlp'), 'SAFE-LSTM (AE last)': ('safe_ae', 'safe', 'safe_lstm'),
    'SAFE-MLP (VLM 56 %)': ('safe_vlm', 'safe', 'safe_mlp'), 'SAFE-LSTM (VLM 56 %)': ('safe_vlm', 'safe', 'safe_lstm'),
    'FAIL-Detect logpZO': ('fail_detect', 'fail_detect', 'logpzo'), 'FAIL-Detect RND': ('fail_detect', 'fail_detect', 'rnd'),
    'FAIL-Detect logpZO (VLM 56 %)': ('fail_detect_l10', 'fail_detect', 'logpzo'),
    'P² (uses time)': ('p2', 'p2', 'p2'), 'clock only (control)': ('p2', 'p2', 'clock'),
    'FIPER (RND-OE and ACE)': ('fiper', 'fiper', 'fiper'), 'FIPER RND-OE': ('fiper', 'fiper', 'rnd_oe'),
    'FIPER ACE': ('fiper', 'fiper', 'ace'),
    **{f'{label} ({family})': (f'embedding_{run}', 'embedding', method)
       for run, family in (('ae', 'AE last'), ('vlm', 'VLM 56 %'))
       for label, method in (('Mahalanobis', 'mahalanobis'), ('kNN cosine', 'knn_cosine'),
                             ('kNN Euclidean', 'knn_euclid'), ('PCA-KMeans', 'pca_kmeans'))},
}


def protocol(sources, out, folds=5, fold_seed=0):
    """Episode folds of the given (task, rollout dirs) sources, as train.py --label-only would write them."""
    episodes = [e for task, dirs in sources for e in data.load_rollouts(dirs, 10, 10, task=task, keep_excluded=True)
                if data.windows(e, 1) is not None]
    n_fail = sum(e['failed'] for e in episodes)
    if min(n_fail, len(episodes) - n_fail) < 2 * folds:
        print(f'{out}: skipped, {len(episodes) - n_fail} successes and {n_fail} failures are too few for {folds} folds '
              '(the task can still be a transfer target)', flush=True)
        return
    fold_of = data.folds(episodes, folds, fold_seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'protocol.json').write_text(json.dumps(dict(
        sources=[dict(task=task, rollouts=[str(d) for d in dirs]) for task, dirs in sources],
        rollouts=[str(d) for _, dirs in sources for d in dirs], folds=folds, fold_seed=fold_seed, label_only=True,
        vlm_layer=10, action_layer=10, top_k=0.2,
        episodes=[dict(id=e['id'], seed=e['seed'], failed=e['failed'], fold=int(f)) for e, f in zip(episodes, fold_of)]), indent=1))
    print(f'{out}: {len(episodes)} episodes, {sum(e["failed"] for e in episodes)} failures', flush=True)


def jobs(args, tasks):
    """(output dir, command, evaluate reference) of every run of the stage."""
    seeds, root, py = args.seeds, args.out, [sys.executable, '-m']
    out = []
    groups = [g for g in [*tasks, 'all'] if (root / g / 'protocol' / 'protocol.json').exists()]
    if args.stage in ('ours', 'baselines'):
        table = VARIANTS if args.stage == 'ours' else BASELINES
        for group in groups:
            for name, extra in table.items():
                for s in seeds:
                    run = root / group / f'{name}_seed{s}'
                    module = 'monitor.method' if args.stage == 'ours' else 'monitor.baselines.run'
                    head = [str(root / group / 'protocol')] if args.stage == 'ours' else [str(root / group / 'protocol'), *extra.split()[:1]]
                    rest = extra.split() if args.stage == 'ours' else extra.split()[1:]
                    out.append((run, [*py, module, *head, *rest, '--seed', str(s), '--out', str(run)]))
    if args.stage == 'transfer':
        for task, dirs in tasks.items():
            if not (root / f'without_{task}' / 'protocol' / 'protocol.json').exists():
                continue
            target = ['--target-rollouts', *map(str, dirs), '--target-task', task]
            like = str(root / f'without_{task}' / 'protocol')
            for s in seeds:
                for name, extra in (('final', VARIANTS['final']), ('final_tnorm', VARIANTS['final'] + ' --target-norm 5')):
                    run = root / f'without_{task}' / f'{name}_seed{s}'
                    out.append((run, [*py, 'monitor.method', like, *extra.split(), *target, '--seed', str(s), '--out', str(run)]))
                for name, extra in BASELINES.items():
                    run = root / f'without_{task}' / f'{name}_seed{s}'
                    method, *rest = extra.split()
                    out.append((run, [*py, 'monitor.baselines.run', like, method, *rest, *target, '--seed', str(s), '--out', str(run)]))
    return [(run, command + args.extra.split()) for run, command in out]


def execute(run, command, dry):
    if (run / 'metrics.json').exists():
        return f'skip {run}'
    if dry:
        return ' '.join(command)
    run.parent.mkdir(parents=True, exist_ok=True)
    with open(f'{run}.log', 'w') as log:
        ok = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode == 0
        ok = ok and subprocess.run([sys.executable, '-m', 'monitor.evaluate', str(run), '--reference', 'none'],
                                   stdout=log, stderr=subprocess.STDOUT).returncode == 0
    return f'{"done" if ok else "FAILED"} {run}'


def paired(root, group, rows, seeds, rng):
    """Markdown rows: seed-mean metrics, the ensemble AUROC, and the paired bootstrap ΔAUROC against the first row."""
    from monitor.evaluate import rank_auroc
    load = lambda run: json.loads((root / group / run / 'metrics.json').read_text())
    bags = lambda run, c, m: {r['id']: (r['bag'], r['failed']) for f in json.loads((root / group / run / 'results.json').read_text())[c]
                              for r in f['methods'][m]['scores']['test'] if not r.get('excluded')}
    ref = next(iter(rows.values()))
    lines = ['| method | AUROC (seeds / ensemble) | Δ vs ours (seeds better / worse) | length-strat. | conformal 5 %: FPR / TPR / ≤2 s '
             '| FAIL-Detect band α 0.05: bal. acc. | target: FPR carry thr. / recal. k = 5 FPR / TPR |', '|---|---|---|---|---|---|---|']
    for label, (run, c, m) in rows.items():
        runs = [f'{run}_seed{s}' for s in seeds]
        if not all((root / group / r / 'metrics.json').exists() for r in runs):
            continue
        d = [load(r)[c] for r in runs]
        if any(m not in v['methods'] for v in d):  # e.g. FIPER's ace / fiper without sampled chunks
            continue
        x = [v['methods'][m] for v in d]
        t = [v.get('target', {}).get(m) for v in d]
        mean = lambda f: float(np.mean([f(v) for v in x]))
        ens = root / group / f'{run}_ensemble' / 'metrics.json'
        ens = json.loads(ens.read_text())[c]['methods'][m]['auroc'] if ens.exists() else float('nan')
        deltas = []
        for s in seeds:
            a, b = bags(f'{run}_seed{s}', c, m), bags(f'{ref[0]}_seed{s}', ref[1], ref[2])
            ids = sorted(set(a) & set(b))
            y = np.array([b[i][1] for i in ids], int)
            xa, xb = np.array([a[i][0] for i in ids]), np.array([b[i][0] for i in ids])
            boot = np.array([rank_auroc(xa[j], y[j]) - rank_auroc(xb[j], y[j])
                             for j in (rng.integers(0, len(ids), len(ids)) for _ in range(1000))])
            deltas.append((boot.mean(), (boot > 0).mean()))
        better, worse = sum(p > .975 for _, p in deltas), sum(p < .025 for _, p in deltas)
        target = ('—' if t[0] is None else f'{np.mean([v["carry_fpr"] for v in t]):.2f} / {np.mean([v["recal_fpr"] for v in t]):.2f} / '
                  f'{np.mean([v["recal_tpr"] for v in t]):.2f}')
        lines.append(f'| {label} | {mean(lambda v: v["auroc"]):.3f} / {ens:.3f} | {np.mean([a for a, _ in deltas]):+.3f} ({better} / {worse}) '
                     f'| {mean(lambda v: v["length_stratified_auroc"]):.2f} | {mean(lambda v: v["alarms"]["peak"]["fpr"]):.2f} / '
                     f'{mean(lambda v: v["alarms"]["peak"]["tpr"]):.2f} / {mean(lambda v: v["alarms"]["peak"]["caught_within"] or 0):.2f} '
                     f'| {mean(lambda v: v["conformal"]["0.05"]["balanced_accuracy"]):.3f} | {target} |')
    return lines


def report(args, tasks):
    groups = [g for g in [*tasks, 'all', *(f'without_{t}' for t in tasks)] if (args.out / g).exists()]
    for group in groups:  # seed ensembles
        for run in sorted({run for run, _, _ in ROWS.values()} | {'final_tnorm'}):
            members = [args.out / group / f'{run}_seed{s}' for s in args.seeds]
            ens = args.out / group / f'{run}_ensemble'
            if all((m / 'metrics.json').exists() for m in members) and not (ens / 'metrics.json').exists():
                subprocess.run([sys.executable, '-m', 'monitor.ensemble', *map(str, members), '--out', str(ens)], check=True)
                subprocess.run([sys.executable, '-m', 'monitor.evaluate', str(ens), '--reference', 'none'],
                               check=True, stdout=subprocess.DEVNULL)
    rng = np.random.default_rng(0)
    lines = ['# Multi-task study', '', f'Seeds {args.seeds}; Δ: paired bootstrap ΔAUROC against the first row, per seed.', '']
    for group in groups:
        rows = ROWS
        if group.startswith('without_'):
            rows = {'ours: VLM + AE WM residual': ('final', 'consistency', 'forward_mil'),
                    'ours, own-task normalization (5 successes)': ('final_tnorm', 'consistency', 'forward_mil'),
                    **{k: v for k, v in ROWS.items() if v[0] in BASELINES}}
        lines += [f'## {group}', ''] + paired(args.out, group, rows, args.seeds, rng) + ['']
    (args.out / 'report.md').write_text('\n'.join(lines))
    print(args.out / 'report.md')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--task', action='append', required=True, help='<task>=<rollout dir>[,<rollout dir>...]')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stage', required=True, choices=['protocol', 'ours', 'baselines', 'transfer', 'report'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--jobs', type=int, default=1, help='runs in parallel on this machine')
    parser.add_argument('--shard', default='0/1', help='i/n: run every n-th job starting at i (split across machines)')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--extra', default='', help='arguments appended to every run (e.g. short epochs for a smoke test)')
    args = parser.parse_args()
    tasks = {}
    for spec in args.task:
        name, dirs = spec.split('=', 1)
        tasks[name] = [Path(d) for d in dirs.split(',')]
    if args.stage == 'protocol':
        for task, dirs in tasks.items():
            protocol([(task, dirs)], args.out / task / 'protocol')
        if len(tasks) > 1:
            protocol(list(tasks.items()), args.out / 'all' / 'protocol')
            for task in tasks:
                protocol([(t, d) for t, d in tasks.items() if t != task], args.out / f'without_{task}' / 'protocol')
        return
    if args.stage == 'report':
        return report(args, tasks)
    i, n = map(int, args.shard.split('/'))
    todo = jobs(args, tasks)[i::n]
    with ThreadPoolExecutor(args.jobs) as pool:
        for line in pool.map(lambda job: execute(*job, args.dry_run), todo):
            print(line, flush=True)


if __name__ == '__main__':
    main()
