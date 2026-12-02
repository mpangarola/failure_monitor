"""Cross-fitted consistency models and MIL heads (monitor.consistency) on the same episodes and folds as a
train.py run; results.json (config `consistency`) for evaluate.py. Also the shared loading and fold loop of
monitor.baselines.run.

    uv run --locked python -m monitor.method outputs/failure_wm/ablations_label_only/main_seed0 \
        --kinds forward --out outputs/failure_wm/ablations_label_only/cons_seed0 --seed 0
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from monitor import data
from monitor.model import (AttentionHead, FailureHead, SADHead, attention_pool, causal_attention_pool, mil_loss,
                           parse_pooling, sad_loss)
from monitor.train import balanced, fit


def trained(episodes, train, val, test, model, make, args, name, target=()):
    """MIL training of `model` on padded inputs from make(idx) -> (x, mask); val/test (and `target`, another task's
    episodes) rows scored with args.pooling. `hybrid` trains one AttentionHead with the attention and the Top-K MIL
    losses together (bag = attention, online alarms on its window scores). With --prefix-negatives n, each epoch adds n
    random prefixes of every training success as extra negative bags (outcome labels only)."""
    device = torch.device(getattr(args, 'device', 'cpu'))
    labels = lambda idx: torch.tensor([float(episodes[i]['failed']) for i in idx])
    (x_tr, m_tr), (x_va, m_va) = make(train), make(val)
    y_tr, y_va = labels(train), labels(val)
    model.to(device)
    x_tr, m_tr, x_va, m_va, y_tr, y_va = (t.to(device) for t in (x_tr, m_tr, x_va, m_va, y_tr, y_va))
    attention = args.pooling in ('attention', 'hybrid', 'causal_attention', 'causal_hybrid', 'sad')
    topk = parse_pooling('topk:0.2')
    pool = None if attention else parse_pooling(args.pooling)
    if args.pooling in ('causal_attention', 'causal_hybrid'):  # trained as deployed: the live alarm's episode score
        bag_of = lambda x, m: causal_attention_pool(model(x), m, model.logits(x))
    else:
        bag_of = (lambda x, m: model.bag(x, m)) if attention else (lambda x, m: pool(model(x), m))
    bag_loss = lambda x, m, y: mil_loss(bag_of(x, m), y, balanced(y)) + (
        mil_loss(topk(model(x), m), y, balanced(y)) if args.pooling in ('hybrid', 'causal_hybrid') else 0)
    if args.pooling == 'sad':  # Deep SAD: distances from a centre fixed on the training successes (model.SADHead)
        model.set_center(x_tr[y_tr == 0], m_tr[y_tr == 0])
        bag_loss = lambda x, m, y: sad_loss(model, x, m, y, topk=getattr(args, 'sad_topk', 0.2),
                                            eta=getattr(args, 'sad_eta', 1.0))
    generator = torch.Generator().manual_seed(args.seed)
    ok = torch.nonzero(y_tr == 0).flatten()
    positions = torch.arange(m_tr.shape[1], device=device)[None]

    def train_loss():
        loss = bag_loss(x_tr, m_tr, y_tr)
        if args.prefix_negatives and args.pooling != 'sad':  # sad pulls every success window already
            rows = ok.repeat(args.prefix_negatives)
            n = m_tr[rows].sum(1)
            cut = 1 + (torch.rand(len(rows), generator=generator).to(device) * n).long()  # prefix of 1..n windows
            p = bag_of(x_tr[rows], m_tr[rows] & (positions < cut[:, None]))
            loss = loss + mil_loss(p, torch.zeros(len(rows), device=device), torch.full((len(rows),), 1 / len(rows), device=device))
        return loss
    fixed = getattr(args, 'head_epochs', None)  # a fixed training length instead of early stopping on validation
    best, history = fit(model, train_loss, lambda: bag_loss(x_va, m_va, y_va), args, fixed or args.epochs,
                        fixed or args.patience, keep_last=bool(fixed))
    model.cpu()
    out = {}
    for split, idx in (('val', val), ('test', test), ('target', target)):
        if not len(idx):
            continue
        x, mask = make(idx)
        with torch.no_grad():
            out[split] = scored(episodes, idx, model(x), mask, args.pooling, model.logits(x) if attention else None)
    return dict(scores=out, pooling=args.pooling, method=name, val_loss=best, history=history, inference_ms=float('nan'))


def padded(arrays):
    """List of (windows, ...) arrays -> zero-padded (episodes, max windows, ...) tensor and validity mask."""
    longest = max(len(a) for a in arrays)
    x = torch.zeros(len(arrays), longest, *arrays[0].shape[1:])
    mask = torch.zeros(len(arrays), longest, dtype=torch.bool)
    for j, a in enumerate(arrays):
        x[j, :len(a)], mask[j, :len(a)] = torch.from_numpy(a), True
    return x, mask


def rows(episodes, idx, scores, mask):
    out = []
    for j, i in enumerate(idx):
        e, n = episodes[i], int(mask[j].sum())
        out.append(dict(id=e['id'], seed=e['seed'], failed=e['failed'], onset=e['onset'],
                        fall=e.get('fall', e['onset'] is not None), excluded=e.get('excluded', False), steps=e['steps'], friction=e['friction'],
                        window=scores[j, :n].tolist(), weights=None, time=data.windows(e, 1)['time'].tolist()))
    return out


def scored(episodes, idx, scores, mask, pooling, logits=None):
    """Rows with bag scores; with attention pooling, `logits` (episodes, windows) are the attention logits, kept per row."""
    with torch.no_grad():
        bag = (causal_attention_pool(scores, mask, logits) if pooling in ('causal_attention', 'causal_hybrid')
               else attention_pool(scores, mask, logits) if pooling in ('attention', 'hybrid', 'sad')
               else parse_pooling(pooling)(scores, mask))
    out = [dict(r, bag=float(b)) for r, b in zip(rows(episodes, idx, scores, mask), bag)]
    if logits is not None:
        for j, r in enumerate(out):
            r['logits'] = logits[j, :len(r['window'])].tolist()
    return out


def head(inputs, args):
    """MIL head for args.pooling: AttentionHead for 'attention' and 'hybrid', otherwise FailureHead."""
    if args.pooling == 'sad':
        return SADHead(inputs, args.hidden, dim=getattr(args, 'sad_dim', 32), spectral=getattr(args, 'sad_spectral', False))
    return (AttentionHead(inputs, args.hidden) if args.pooling in ('attention', 'hybrid', 'causal_attention', 'causal_hybrid')
            else FailureHead(inputs, args.hidden))


def common_arguments(parser):
    """Arguments shared by method.py and monitor.baselines.run."""
    parser.add_argument('like', type=Path, help='train.py run whose episodes and folds are reused')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--target-rollouts', type=Path, nargs='+', help='also score another task\'s rollouts with every '
                        'fold\'s models (split `target`, for evaluate.py\'s transfer table)')
    parser.add_argument('--target-task', default='put_blocks_in_bin')
    parser.add_argument('--train-fraction', type=float, default=1.0, help='learning curve: keep this fraction of every '
                        "fold's training episodes (whole reset-seed groups, by --seed)")
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--patience', type=int, default=100)


def run_folds(args, config, method):
    """Load the `like` run's episodes (all layers) and folds, plus the target task's episodes (fold -1, never trained
    on); call method(episodes, train, val, test, folds, target) -> methods per fold; write protocol.json and
    results.json to args.out. A protocol with `sources` (rollouts and task per source) spans several tasks."""
    torch.set_num_threads(4)
    protocol = json.loads((args.like / 'protocol.json').read_text())
    fold_of = {r['id']: r['fold'] for r in protocol['episodes']}
    sources = protocol.get('sources') or [dict(rollouts=protocol['rollouts'], task=data.TASK)]
    loaded = [e for src in sources for e in data.load_rollouts(src['rollouts'], slice(None), slice(None), task=src['task'],
                                                               keep_excluded=protocol.get('label_only', False))]
    episodes = [e for e in loaded if e['id'] in fold_of]
    if len(episodes) != len(fold_of):
        raise ValueError(f'{len(episodes)} of {len(fold_of)} protocol episodes found')
    folds = np.array([fold_of[e['id']] for e in episodes])
    target = []
    if args.target_rollouts:
        extra = data.load_rollouts(args.target_rollouts, slice(None), slice(None), task=args.target_task, keep_excluded=True)
        target = list(range(len(episodes), len(episodes) + len(extra)))
        episodes, folds = episodes + extra, np.concatenate([folds, np.full(len(extra), -1)])
        print(f'{len(extra)} {args.target_task} target episodes, {sum(e["failed"] for e in extra)} failures', flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    settings = json.loads(json.dumps(vars(args), default=str))
    (args.out / 'protocol.json').write_text(json.dumps({**protocol, **settings, 'top_k': 0.2}, indent=2))
    results = {}
    for fold in range(protocol['folds']):
        args.fold = fold
        train, val, test = data.split(folds[:len(folds) - len(target)], fold, protocol['folds'])
        if args.train_fraction < 1:
            groups = sorted({episodes[i]['seed'] for i in train})
            keep = set(np.random.default_rng(args.seed).permutation(groups)[:max(1, round(args.train_fraction * len(groups)))].tolist())
            train = np.array([i for i in train if episodes[i]['seed'] in keep])
        methods = method(episodes, train, val, test, folds, target)
        empty = dict(val_success={}, test_success={}, test_failure={})
        results.setdefault(config, []).append(dict(world_model=empty, methods=methods))
        print(f'{config} fold {fold} done', flush=True)
    (args.out / 'results.json').write_text(json.dumps(results))


def method_arguments(parser):
    """The consistency method's settings (method.py and monitor.run_split)."""
    parser.add_argument('--layer', type=data.layer_arg, default=10, help='VLM layer, an index or a relative depth such as '
                        '50%% (and the default action-expert layer)')
    parser.add_argument('--action-layer', dest='ae_layer', type=data.layer_arg, help='action-side layer (index or relative depth)')
    parser.add_argument('--head-epochs', type=int, help='train the MIL heads for exactly this many epochs and keep the '
                        'last (default: early stopping on the validation loss); the world models keep early stopping')
    parser.add_argument('--kinds', nargs='+', default=['forward', 'cross'], choices=['forward', 'forward_vlm', 'joint', 'cross'],
                        help='consistency models to fit')
    parser.add_argument('--no-cross-fit', action='store_true', help='ablation: one world model on all training successes')
    parser.add_argument('--feature-heads', action='store_true', help='also ae_mil and vlm_ae_mil (no world model)')
    parser.add_argument('--target-norm', type=int, default=0, help='normalize the target task with the statistics of k '
                        'of its successes (0 = carry statistics)')
    parser.add_argument('--wm-arch', choices=['mlp', 'linear', 'copy', 'delta', 'deep'], default='mlp',
                        help='world-model architecture (consistency.Regressor; capacity sweep)')
    parser.add_argument('--wm-hidden', type=int, default=None, help='world-model width (default --hidden)')
    parser.add_argument('--wm-loss', choices=['mse', 'nll'], default='mse', help='world-model loss: mean squared error, '
                        'or Gaussian negative log-likelihood with standardized residuals')
    parser.add_argument('--residual', choices=['raw', 'relative'], default='raw', help='residual given to the heads: '
                        'the raw vector, or divided by the size of the observed change (see consistency.Shape)')
    parser.add_argument('--residual-dims', type=int, default=0, help='keep this many main directions of the residual '
                        '(0 = all of it)')
    parser.add_argument('--only-heads', nargs='+', help='train only these heads (e.g. multi_mil forward_mil)')
    parser.add_argument('--head-pooling', nargs='+', metavar='HEAD=POOLING', help='per-head pooling, e.g. '
                        'forward_mil=hybrid while --pooling sad trains the others')
    parser.add_argument('--horizons', type=int, nargs='+', default=[1], help='also H-step forward models for H > 1 '
                        '(forward<H>_mil, and multi_mil with all of them)')
    parser.add_argument('--pooling', default='topk:0.2', help='topk:<fraction>, sws:<alpha>, sws_sg:<alpha>, attention, '
                        'hybrid (attention bag + Top-K loss), causal_attention (trained on the live alarm\'s causal '
                        'attention score), causal_hybrid (causal_attention + the Top-K loss) or sad (Deep SAD: distance from a '
                        'centre of the successes, failures pushed away; model.SADHead)')
    parser.add_argument('--sad-spectral', action='store_true', help='sad: distance-preserving embedding (spectral '
                        'normalization + residual blocks, as SNGP / DUE), so unseen inputs stay away from the centre')
    parser.add_argument('--sad-topk', type=float, default=0.2, help='sad: also push the top fraction of a failure\'s '
                        'windows (0: the attention bag alone)')
    parser.add_argument('--sad-dim', type=int, default=32, help='sad: embedding size of the distance space')
    parser.add_argument('--sad-eta', type=float, default=1.0, help='sad: weight of the failures\' push against the '
                        'successes\' pull (Deep SAD\'s eta)')
    parser.add_argument('--route-layers', type=int, nargs='+', help='layer routing over these layers (VLM l with action-'
                        'expert l): forward_l<l>_mil per layer, best_layer_mil, static_mix_mil and routed_mil')
    parser.add_argument('--prefix-negatives', type=int, default=0, help='random prefixes of each training success added '
                        'as negative bags per epoch')
    parser.add_argument('--task-norm', action='store_true', help='standardize each task by its own training successes '
                        '(pooled statistics for a task without training successes)')
    parser.add_argument('--novelty', type=int, default=0, help='k > 0: add each window\'s residual novelty for its task '
                        '(mean distance to the k nearest residual windows of the task\'s training successes, standardized)')
    parser.add_argument('--knn', type=int, default=0, help='k > 0: also score each window by kNN on the heads\' inputs: '
                        'mean distance to the k nearest training-success windows minus to the k nearest training-failure '
                        'windows (<kind>_residual_knn on the residual, <kind>_knn on [observation, residual])')
    parser.add_argument('--success-scores', type=int, default=0, help='k > 0: also score without any failure label: '
                        '<kind>_novelty (each window\'s residual novelty, see --novelty; live = its trailing mean over 5 '
                        'windows) and <kind>_mil+novelty (the larger of the MIL head\'s and the novelty\'s live scores, '
                        'each standardized per task on the validation successes); the heads themselves are unchanged')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='where the world models and heads train (results are scored on the CPU)')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common_arguments(parser)
    method_arguments(parser)
    args = parser.parse_args()
    from monitor.consistency import consistency
    run_folds(args, 'consistency', lambda episodes, train, val, test, folds, target:
              consistency(episodes, train, val, test, folds, args, target))


if __name__ == '__main__':
    main()
