"""Train and evaluate the monitor per task on the annotated policy data and the expert demos (2026-11-20 protocol).

Per task, after the annotations (monitor.annotate) are applied (exclusions, verdicts, cuts) and simulator blow-ups are
dropped (monitor.data):
- failures = the annotated, confirmed failures, shuffled: `--train-failures` (80) for training, `--eval-failures` (20)
  for evaluation, the rest unused;
- successes = the policy's own successful rollouts, shuffled: `--eval-successes` (20) for evaluation, the rest for
  training, plus every expert demo of the task (policies/diffusion/demo_activations.py, training only);
- validation (early stopping) = `--val-fraction` of the training failures and policy successes;
- `suboptimal` episodes (annotated so, or an injected / pushed / perturbed episode the policy still finished) are scored with the evaluation set and reported
  apart (false alarms on recoveries), never trained on.
With --baseline <name>, a paper baseline (monitor/baselines: safe, embedding, fail_detect, fiper, p2, ...) is
trained and scored on exactly the same split instead. The method is monitor.consistency (default: the final head, attention MIL with prefix negatives on [z^VLM, relative
world-model residual, 32 directions]); results.json has the same layout as method.py's, protocol.json lists every
episode with its role, summary.json the evaluation AUROC per head.

With --tasks alone, one general model is trained on every task's training split and evaluated on each task's
evaluation set (rows `<head> [<task>]`). With --tasks ... --holdout <task>, the model is trained on the other tasks' splits (same roles, same seed) and evaluated
on the held-out task's evaluation set: with the training tasks' normalization, and again with the held-out task's own
normalization from its training-role successes (outcome only, no failure label; `(own normalization)` rows).

    python -m monitor.run_split --rollouts outputs/dp_dataset/pour_marbles --demos outputs/dp_demos/pour_marbles \
        --task pour_marbles --out outputs/monitor/dp/pour_marbles --kinds forward --layer 0 --action-layer -1 \
        --pooling attention --prefix-negatives 2 --residual relative --residual-dims 32
"""

import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from monitor import data
from monitor.method import method_arguments
from monitor.baselines.run import METHODS as BASELINES
from monitor.model import auroc
from monitor.timing import online


def seed_everything(seed):
    """Python, NumPy and torch (CPU and CUDA) seeded and cuDNN deterministic, for every method alike."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# Condition families of the recording sets (--match-conditions): the environment conditions a success can share with
# a failure; injected / pushed sets (a fault during an otherwise natural run) count as natural.
FAMILY = {'real': 'natural', 'natural': 'natural', 'noise_1cm': 'noise', 'noise_05cm': 'noise', 'clutter': 'clutter',
          'friction_008': 'friction', 'friction_015': 'friction'}


def matched_successes(episodes, failures, policy_ok, args, kind, rng):
    """(eval successes, training successes) drawn so that, within the evaluation and within the training split, the
    successes come from each condition family in the proportion of that split's failures (largest remainder), so the
    recording condition carries no information about the outcome. A family without enough successes gives all it has
    and natural successes fill the rest (printed). policy_ok is already shuffled; the order within a family is kept."""
    family = lambda i: FAMILY.get(kind(episodes[i]), 'natural')
    pools = {}
    for i in policy_ok:
        pools.setdefault(family(i), []).append(i)
    used = {f: 0 for f in pools}
    task = Path(episodes[failures[0]]['id']).parent.parent.parent.name if failures else None

    def draw(split_failures, n):
        counts = {}
        for i in split_failures:
            counts[family(i)] = counts.get(family(i), 0) + 1
        exact = {f: n * c / len(split_failures) for f, c in counts.items()}
        want = {f: int(x) for f, x in exact.items()}
        for f in sorted(exact, key=lambda f: exact[f] - want[f], reverse=True)[:n - sum(want.values())]:
            want[f] += 1
        out, short = [], 0
        for f, k in sorted(want.items()):
            pool = pools.get(f, [])
            take = pool[used.get(f, 0):used.get(f, 0) + k]
            used[f] = used.get(f, 0) + len(take)
            out += take
            short += k - len(take)
        if short:  # natural first, then the families with the most successes left (printed: the match is partial)
            for f in ['natural'] + sorted((f for f in pools if f != 'natural'), key=lambda f: used.get(f, 0) - len(pools[f])):
                pool = pools.get(f, [])
                take = pool[used.get(f, 0):used.get(f, 0) + short]
                used[f] = used.get(f, 0) + len(take)
                out += take
                if take:
                    print(f'match-conditions {task}: {len(take)} successes short in some family, filled from {f}', flush=True)
                short -= len(take)
                if not short:
                    break
        print(f'match-conditions {task}: failures {dict(sorted(counts.items()))} -> successes '
              f'{dict(sorted(((f, sum(family(i) == f for i in out)) for f in {family(i) for i in out})))}', flush=True)
        return [out[j] for j in rng.permutation(len(out))]

    n_train = args.train_successes if args.train_successes is not None else len(policy_ok) - args.eval_successes
    eval_ok = draw(failures[args.train_failures:args.train_failures + args.eval_failures], args.eval_successes)
    train_ok = draw(failures[:args.train_failures], n_train)
    return eval_ok, train_ok


def roles(episodes, args):
    """Role of every episode: train / val / eval / suboptimal / unused, shuffled with args.split_seed."""
    rng = np.random.default_rng(args.split_seed)
    kind = lambda e: Path(e['id']).parent.parent.name  # <set>/batch_<n>/traj_<i>: real, inject_late, drop_..., push_...
    ok_kinds = set(getattr(args, 'success_conditions', None) or ('real', 'natural'))
    for e in episodes:  # a disturbed episode the policy still finished is a recovery, not a training success
        # successes count from --success-conditions: `real` (DP, pi0.5 datasets), `natural` (GR00T / failgen batches
        # without a condition) and, when given, the failure conditions themselves (noise_1cm, clutter: successes from the
        # same conditions as the failures, so the condition alone is no failure signal); injected / pushed sets stay recoveries
        e['suboptimal'] = e['suboptimal'] or (not e['failed'] and not e['demo'] and kind(e) not in ok_kinds)
    pick = lambda idx: [idx[j] for j in rng.permutation(len(idx))]
    skip = set(getattr(args, 'exclude_failure_types', None) or ())  # e.g. slow / stuck: not visible failures
    failures = pick([i for i, e in enumerate(episodes) if e['failed'] and e['reviewed'] and e.get('failure_type') not in skip])
    policy_ok = pick([i for i, e in enumerate(episodes) if not e['failed'] and not e['demo'] and not e['suboptimal']])
    demos = [i for i, e in enumerate(episodes) if e['demo']]
    if len(failures) < args.train_failures + args.eval_failures:
        raise ValueError(f'{len(failures)} confirmed failures, {args.train_failures + args.eval_failures} needed')
    role = {i: 'unused' for i in range(len(episodes))}
    role.update({i: 'suboptimal' for i, e in enumerate(episodes) if e['suboptimal']})
    train_fail = failures[:args.train_failures]
    role.update({i: 'eval' for i in failures[args.train_failures:args.train_failures + args.eval_failures]})
    if getattr(args, 'match_conditions', False):  # successes drawn per condition family like each split's failures
        eval_ok, train_ok = matched_successes(episodes, failures, policy_ok, args, kind, rng)
    else:
        eval_ok, train_ok = policy_ok[:args.eval_successes], policy_ok[args.eval_successes:]
    role.update({i: 'eval' for i in eval_ok})
    if args.train_successes is not None:  # the same number of policy successes (train + validation) for every task
        if len(train_ok) < args.train_successes:
            raise ValueError(f'{len(train_ok)} policy successes after evaluation, {args.train_successes} needed')
        train_ok = train_ok[:args.train_successes]
    if getattr(args, 'tune', False):
        # Tuning: this split's evaluation episodes and recoveries are left out entirely, and an inner evaluation set
        # (20 failures, 15 policy successes) is drawn from its training pool, so settings are chosen without them.
        role.update({i: 'unused' for i in role if role[i] in ('eval', 'suboptimal')})
        role.update({i: 'eval' for i in train_fail[:20] + train_ok[:15]})
        train_fail, train_ok = train_fail[20:], train_ok[15:]
    if getattr(args, 'demos_per_task', None) is not None:  # data mix: only the first n expert demos train
        demos = demos[:args.demos_per_task]
    for group in (train_fail, train_ok):
        n_val = round(args.val_fraction * len(group))
        role.update({i: 'val' for i in group[:n_val]})
        role.update({i: 'train' for i in group[n_val:]})
    role.update({i: 'train' for i in demos})
    return role


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--rollouts', type=Path, nargs='+', help='annotated policy recordings of the task')
    parser.add_argument('--demos', type=Path, nargs='*', default=[], help='expert-demo recordings of the task')
    parser.add_argument('--task')
    parser.add_argument('--tasks', nargs='+', help='leave-one-out: train on these tasks (<dataset>/<task>, '
                        '<demo-root>/<task>) except --holdout, evaluate on the held-out task only')
    parser.add_argument('--holdout')
    parser.add_argument('--holdout-shots', type=int, default=0, help='few-shot: also train on this many failures and '
                        'this many policy successes of the held-out task (drawn from its training split)')
    parser.add_argument('--holdout-successes', action='store_true', help='unseen failures: the held-out task\'s '
                        'training-split successes (policy successes and demos) join training; none of its failures do')
    parser.add_argument('--dataset', type=Path, default=Path('outputs/dp_dataset'))
    parser.add_argument('--calibration', type=Path, help='calibration recordings, one folder per task (e.g. '
                        'outputs/dp_calibration): per task, the first --calibration-successes policy successes by seed '
                        'are scored and set the alarm thresholds only (never trained on, not used for early stopping)')
    parser.add_argument('--calibration-successes', type=int, default=30)
    parser.add_argument('--demo-root', type=Path, default=Path('outputs/dp_demos'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--train-failures', type=int, default=80)
    parser.add_argument('--eval-failures', type=int, default=20)
    parser.add_argument('--eval-successes', type=int, default=20)
    parser.add_argument('--val-fraction', type=float, default=0.1)
    parser.add_argument('--success-conditions', nargs='+', default=['real', 'natural'], help='recording sets whose '
                        'successes are policy successes (the rest are recoveries, scored apart)')
    parser.add_argument('--match-conditions', action='store_true', help='draw the evaluation and training successes '
                        'per condition family (FAMILY) in the proportion of each split\'s failures')
    parser.add_argument('--exclude-failure-types', nargs='*', default=[], help='annotated failure types left out of the '
                        'failures (e.g. slow stuck: not visible failures); they are not used at all')
    parser.add_argument('--train-successes', type=int, help='policy successes for training + validation per task (the first '
                        'ones of the shuffled order; the rest unused); default: every one not in evaluation')
    parser.add_argument('--tune', action='store_true', help='settings search: leave this split\'s evaluation episodes '
                        'out and evaluate on an inner set from its training pool (20 failures, 15 successes per task)')
    parser.add_argument('--demos-per-task', type=int, help='expert demos per task in training (default: all)')
    parser.add_argument('--split-seed', type=int, default=0)
    parser.add_argument('--folds', type=int, default=5, help='cross-fitting folds of the world models')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--patience', type=int, default=100)
    parser.add_argument('--threads', type=int, default=8, help='torch CPU threads')
    method_arguments(parser)
    parser.add_argument('--baseline', choices=list(BASELINES), help='run this paper baseline (monitor/baselines) on '
                        'the same split instead of our method')
    modules = {name: importlib.import_module(f'monitor.baselines.{path}') for name, path in BASELINES.items()}
    for module in modules.values():
        module.add_arguments(parser)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    seed_everything(args.seed)
    from monitor.consistency import consistency

    # Calibration successes, picked before the split: the first --calibration-successes policy successes by seed of each
    # task's calibration folder. The folder may link to batches of the dataset itself (pi0.5: held-out natural
    # successes of its recordings); the picked episodes (same file and trajectory) are then left out of the dataset pool.
    calibration, reserved = [], set()
    same = lambda e: (str((Path(e['source']) / 'trajectories.h5').resolve()), e['id'].rsplit('/', 1)[1])
    # the annotations of the recording a linked calibration batch points to (an `exclude` or failure verdict there holds)
    note = lambda e: data.annotations_for(Path(same(e)[0]).parent).get(same(e)[1], {})
    if args.calibration:
        for task in args.tasks or [args.task]:
            loaded = data.load_rollouts([args.calibration / task], slice(None), slice(None), task=task)
            ok = sorted((e for e in loaded if not (e['failed'] or e['demo'] or e['suboptimal'] or note(e).get('exclude')
                                                   or note(e).get('verdict') in ('failure', 'suboptimal'))),
                        key=lambda e: e['seed'])
            if len(ok) < args.calibration_successes:
                raise ValueError(f'{task}: {len(ok)} calibration successes, {args.calibration_successes} needed')
            for e in ok[:args.calibration_successes]:
                e['task'] = task
                calibration.append(e)
                reserved.add(same(e))
    unreserved = lambda loaded: [e for e in loaded if same(e) not in reserved]
    if args.tasks:  # leave one task out
        episodes, role = [], {}
        for task in args.tasks:
            loaded = unreserved(data.load_rollouts([args.dataset / task, args.demo_root / task], slice(None), slice(None),
                                                   task=task))
            for i, r in roles(loaded, args).items():
                # Held-out task: its training successes only calibrate the normalization (no failure label is used).
                r = (r if r in ('eval', 'suboptimal') else 'calib' if r in ('train', 'val') and not loaded[i]['failed']
                     else 'pool' if r in ('train', 'val') else 'unused') if task == args.holdout else (r if r in ('train', 'val') or not args.holdout
                                                                    else 'unused')
                role[len(episodes) + i] = r
            for e in loaded:
                e['task'] = task
            episodes += loaded
        if args.holdout_shots:  # few-shot: k labelled failures and k policy successes of the held-out task join training
            # Nested draws: the first k of one fixed order per group (seeded by the split seed only), so the k = 5
            # episodes are part of the k = 10 ones and every method gets the same ones.
            for j, group in enumerate(([i for i in role if role[i] == 'pool'],
                                       [i for i in role if role[i] == 'calib' and not episodes[i]['demo']])):
                if len(group) < args.holdout_shots:
                    raise ValueError(f'{len(group)} held-out episodes for {args.holdout_shots} shots')
                order = np.random.default_rng([args.split_seed, j]).permutation(sorted(group))
                role.update({int(i): 'train' for i in order[:args.holdout_shots]})
        if args.holdout_successes:  # the new task's normal behaviour is known, its failures are not
            role.update({i: 'train' for i in role if role[i] == 'calib'})
        args.task = (f'holdout_{args.holdout}' + (f'_{args.holdout_shots}shot' if args.holdout_shots else '')
                     if args.holdout else 'all_tasks')
    else:
        episodes = unreserved(data.load_rollouts([*args.rollouts, *args.demos], slice(None), slice(None), task=args.task))
        role = roles(episodes, args)
    for e in calibration:  # appended after the split: every other role stays the same
        role[len(episodes)] = 'calibration'
        episodes.append(e)
    train, val = [np.array([i for i in role if role[i] == r]) for r in ('train', 'val')]
    test = np.array([i for i in role if role[i] in ('eval', 'suboptimal', 'calibration')])
    target = []
    if args.holdout and not args.holdout_successes:  # the held-out task scored again with its own normalization (from its calibration successes),
        # as copies: consistency normalizes per episode index, so the copies must not share indices with `test`.
        originals = [*[i for i in role if role[i] == 'calib'], *test]
        target = list(range(len(episodes), len(episodes) + len(originals)))
        episodes = episodes + [dict(episodes[i]) for i in originals]
        role.update({j: role[i] for j, i in zip(target, originals)})
        args.target_calib = target[:len(originals) - len(test)]
        args.target_norm = len(args.target_calib)
    folds = np.full(len(episodes), -1)
    folds[train] = data.folds([episodes[i] for i in train], args.folds, args.seed)
    count = lambda r, failed: sum(role[i] == r and episodes[i]['failed'] == failed for i in role)
    print(f"{args.task}: train {count('train', True)} failures / {count('train', False)} successes "
          f"({sum(episodes[i]['demo'] for i in train)} demos), val {count('val', True)} / {count('val', False)}, "
          f"eval {count('eval', True)} / {count('eval', False)}, suboptimal {count('suboptimal', False)}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    args.fold = 0
    methods = (modules[args.baseline].run(episodes, train, val, test, folds, target, args) if args.baseline
               else consistency(episodes, train, val, test, folds, args, target))
    by_split = {'test': {episodes[i]['id']: i for i in test}, 'target': {episodes[i]['id']: i for i in target}}
    summary = {}
    for name, result in methods.items():
        for split, label in (('test', ''), ('target', ' (own normalization)')):
            rows = result['scores'].get(split, [])
            by_id = by_split[split]
            # A general model (--tasks, no --holdout) is reported per task: thresholds and AUROC within each task.
            task_of = lambda r: episodes[by_id[r['id']]].get('task', args.task)
            for task in sorted({task_of(r) for r in rows}):
                key = name + label + (f' [{task}]' if args.tasks and not args.holdout else '')
                evaluation = [r for r in rows if role[by_id[r['id']]] == 'eval' and task_of(r) == task]
                if not evaluation:
                    continue
                recoveries = [r for r in rows if role[by_id[r['id']]] == 'suboptimal' and task_of(r) == task]
                threshold = np.quantile([r['bag'] for r in evaluation if not r['failed']], 0.95)  # 5 % false alarms
                # Live monitor (monitor.timing.online): the episode score is the highest online score; the alarm
                # threshold is the 95th percentile of the task's calibration successes (none given: no TPR / TNR).
                live = {r['id']: float(online(r).max()) for r in rows}
                calibration = [live[r['id']] for r in rows if role[by_id[r['id']]] == 'calibration' and task_of(r) == task]
                tau = np.quantile(calibration, 0.95) if calibration else None
                tpr = float(np.mean([live[r['id']] > tau for r in evaluation if r['failed']])) if calibration else None
                tnr = float(np.mean([live[r['id']] <= tau for r in evaluation if not r['failed']])) if calibration else None
                summary[key] = dict(
                    live_auroc=auroc([live[r['id']] for r in evaluation], [r['failed'] for r in evaluation]),
                    tpr=tpr, tnr=tnr, balanced=(tpr + tnr) / 2 if calibration else None,
                    recoveries_flagged=(float(np.mean([live[r['id']] > tau for r in recoveries]))
                                        if calibration and recoveries else None),
                    eval_auroc=auroc([r['bag'] for r in evaluation], [r['failed'] for r in evaluation]),
                    caught_at_5pct_false_alarms=float(np.mean([r['bag'] > threshold for r in evaluation if r['failed']])),
                    suboptimal_flagged=float(np.mean([r['bag'] > threshold for r in recoveries])) if recoveries else None)
                print(f"  {key:60s} eval AUROC {summary[key]['eval_auroc']:.3f}", flush=True)
    settings = json.loads(json.dumps(vars(args), default=str))
    (args.out / 'protocol.json').write_text(json.dumps(dict(settings, episodes=[
        dict(id=e['id'], seed=e['seed'], failed=e['failed'], demo=e['demo'], role=role[i]) for i, e in enumerate(episodes)]),
        indent=1))
    (args.out / 'results.json').write_text(json.dumps({'consistency': [dict(methods=methods)]}))
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
