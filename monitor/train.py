"""Stage A (residual latent world model on successes) and stage B (MIL head, Top-K or SWS pooling) over episode folds.

    uv run --locked python -m monitor.train --rollouts outputs/temporal_eval17500_hidden \
        --out outputs/failure_wm/run --configs vlm
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from monitor import data
from monitor.model import (METHODS, FailureHead, WorldModel, head_inputs, input_dim, mil_loss,
                                        parse_pooling, sws_weights)


def tensors(episode, config, norms, horizon):
    """Normalized window tensors of one episode: z_t, flattened actions, z_{t+H}, and the window end step."""
    w = data.windows(episode, horizon)
    z = data.features(episode, config, norms)
    return dict(z=torch.from_numpy(z[w['start']]), z_future=torch.from_numpy(z[w['end']]),
                actions=torch.from_numpy(data.normalized_actions(w['actions'], norms, horizon)), time=w['time'])


def fit(model, loss_fn, val_fn, args, epochs, patience, keep_last=False):
    """Full-batch AdamW; keep the parameters with the lowest validation loss (or, with keep_last, those of the last
    epoch: a fixed training length, no early stopping). Returns the kept parameters' validation loss and the curves."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best, best_state, since = float('inf'), None, 0
    history = dict(train=[], val=[], best_epoch=0)
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss = loss_fn()
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            value = float(val_fn())
        history['train'].append(float(loss))
        history['val'].append(value)
        if value < best - 1e-6:
            best, best_state, since = value, {k: v.clone() for k, v in model.state_dict().items()}, 0
            history['best_epoch'] = epoch
        elif (since := since + 1) >= patience:
            break
    if keep_last:
        history['best_epoch'] = len(history['val']) - 1
        best = history['val'][-1]
    else:
        model.load_state_dict(best_state)
    model.eval()
    return best, history


def family_slices(config, norms, episode):
    """Column slice of each feature family in data.features(episode, config, norms)."""
    out, start = {}, 0
    for name in data.CONFIGS[config]:
        width = norms[name](episode['z'][name][:1]).shape[1]
        out[name] = slice(start, start + width)
        start += width
    return out


def wm_metrics(model, items, slices=None):
    """Future-latent MSE (per dimension, normalized units), cosine to z_{t+H}, cosine of predicted vs true change,
    and the copy baseline z_hat = z_t; also per feature family when there are several."""
    if not items:
        return None
    z, zf, a = (torch.cat([t[k] for t in items]) for k in ('z', 'z_future', 'actions'))
    with torch.no_grad():
        zh = model(z, a)
    cos = torch.nn.functional.cosine_similarity
    measure = lambda zh, z, zf: dict(mse=float(((zh - zf) ** 2).mean()), copy_mse=float(((z - zf) ** 2).mean()),
                                     cosine=float(cos(zh, zf).mean()), delta_cosine=float(cos(zh - z, zf - z).mean()))
    out = dict(measure(zh, z, zf), windows=len(z))
    if slices and len(slices) > 1:
        out['families'] = {name: measure(zh[:, c], z[:, c], zf[:, c]) for name, c in slices.items()}
    return out


def stage_a(episodes, train, val, test, config, args, out, norms=None, name='world_model.pt'):
    """Normalization from training successes only (or the given `norms`), then the world model on successful
    transitions."""
    successes = [i for i in train if not episodes[i]['failed']]
    norms = norms or data.fit_normalizers([episodes[i] for i in successes], config)
    items = {i: tensors(episodes[i], config, norms, args.horizon) for i in (*train, *val, *test)}
    cat = lambda idx, key: torch.cat([items[i][key] for i in idx])
    tr = [i for i in successes]
    va = [i for i in val if not episodes[i]['failed']] or tr
    z_dim, a_dim = items[tr[0]]['z'].shape[1], items[tr[0]]['actions'].shape[1]
    slices = family_slices(config, norms, episodes[tr[0]])
    torch.manual_seed(args.seed)
    model = WorldModel(z_dim, a_dim, args.hidden)
    z, zf, a = cat(tr, 'z'), cat(tr, 'z_future'), cat(tr, 'actions')
    vz, vzf, va_ = cat(va, 'z'), cat(va, 'z_future'), cat(va, 'actions')
    start = time.perf_counter()
    _, history = fit(model, lambda: ((model(z, a) - zf) ** 2).sum(1).mean(),
                     lambda: ((model(vz, va_) - vzf) ** 2).sum(1).mean(), args, args.wm_epochs, args.patience)
    history['seconds'] = time.perf_counter() - start
    group = lambda idx, failed: [items[i] for i in idx if episodes[i]['failed'] == failed]
    metrics = {'train_success': wm_metrics(model, group(train, False), slices),
               'val_success': wm_metrics(model, group(val, False), slices),
               'test_success': wm_metrics(model, group(test, False), slices),
               'test_failure': wm_metrics(model, group(test, True), slices),
               'history': history, 'parameters': sum(p.numel() for p in model.parameters())}
    torch.save(dict(state=model.state_dict(), norms={k: v.state() for k, v in norms.items()}, config=config,
                    z_dim=z_dim, action_dim=a_dim, hidden=args.hidden, horizon=args.horizon,
                    layers=dict(vlm=args.vlm_layer, action_expert=args.action_layer)), out / name)
    return metrics


class Ensemble(torch.nn.Module):
    """Mean prediction of several world models."""

    def __init__(self, models):
        super().__init__()
        self.models = torch.nn.ModuleList(models)

    def forward(self, z, a):
        return torch.stack([m(z, a) for m in self.models]).mean(0)


def cross_fit(episodes, train, val, test, fold_of, config, args, out):
    """One world model per training fold, trained on the other training folds' successes with the full model's
    normalization. Returns episode index -> world model that never saw it: its own fold's model for training episodes,
    the mean of all of them for validation and test episodes."""
    _, norms, _ = load_world_model(out / 'world_model.pt')
    models = {}
    for j in sorted(set(fold_of[train].tolist())):
        stage_a(episodes, train[fold_of[train] != j], val, test, config, args, out, norms, f'world_model_cf{j}.pt')
        models[j] = load_world_model(out / f'world_model_cf{j}.pt')[0]
    ensemble = Ensemble(list(models.values())).eval()
    return lambda i: models.get(int(fold_of[i]), ensemble)


def load_world_model(path):
    ckpt = torch.load(path, weights_only=False)
    model = WorldModel(ckpt['z_dim'], ckpt['action_dim'], ckpt['hidden'])
    model.load_state_dict(ckpt['state'])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, {k: data.Normalizer(**v) for k, v in ckpt['norms'].items()}, ckpt


def extra_features(episodes, idx, extra, norm, horizon):
    """Extra per-decision features at each window end: the observed VLM activation z^VLM_{t+H} (`vlm`, e.g. beside an
    action-expert world model); `vlm_shuffled` takes it from another episode of the same split (same size and
    statistics, no correspondence) as a capacity control."""
    key = extra.removesuffix('_shuffled')
    partner = {i: idx[(j + 1) % len(idx)] if extra.endswith('_shuffled') else i for j, i in enumerate(idx)}
    out = []
    for i in idx:
        end = data.windows(episodes[i], horizon)['end']
        d = norm(episodes[partner[i]]['z'][key])
        out.append(torch.from_numpy(d[np.minimum(end, len(d) - 1)]))
    return out


def bags(episodes, idx, method, config, norms, model, horizon, extra=None, extra_norm=None):
    """Padded (episodes, windows, features) head inputs with a validity mask; the world model stays frozen. `model`
    is a world model, or a function episode index -> world model (cross-fitting)."""
    x = []
    extras = extra_features(episodes, idx, extra, extra_norm, horizon) if extra else [None] * len(idx)
    for i, e in zip(idx, extras):
        t = tensors(episodes[i], config, norms, horizon)
        with torch.no_grad():
            m = model if isinstance(model, torch.nn.Module) else model(i)
            v = head_inputs(method, t['z'], t['z_future'], m(t['z'], t['actions']))
        x.append(v if e is None else torch.cat([v, e], dim=1))
    longest = max(len(v) for v in x)
    padded = torch.zeros(len(x), longest, x[0].shape[1])
    mask = torch.zeros(len(x), longest, dtype=torch.bool)
    for j, v in enumerate(x):
        padded[j, :len(v)], mask[j, :len(v)] = v, True
    labels = torch.tensor([float(episodes[i]['failed']) for i in idx])
    return padded, mask, labels


def balanced(labels):
    n_fail = labels.sum().clamp(min=1)
    n_ok = (1 - labels).sum().clamp(min=1)
    return torch.where(labels > 0, 0.5 / n_fail, 0.5 / n_ok)


def variant_name(method, pooling, args, extra=None):
    """`method[extra]+pooling`; the default Top-K pooling and no extra keep the plain method name."""
    name = method + (f'[{extra}]' if extra else '')
    return name if pooling == f'topk:{args.top_k:g}' else f'{name}+{pooling}'


def stage_b(episodes, train, val, test, method, config, args, out, pooling, extra=None, cross=None):
    """MIL head trained from scratch with one pooling on the frozen world model's features; returns window scores,
    bag scores, SWS weights of val/test episodes, and the loss curves."""
    model, norms, ckpt = load_world_model(out / 'world_model.pt')
    extra_norm = None
    if extra:
        key = extra.removesuffix('_shuffled')
        extra_norm = data.Normalizer.fit([episodes[i]['z'][key] for i in train if not episodes[i]['failed']])
    make = lambda idx: bags(episodes, idx, method, config, norms, cross or model, args.horizon, extra, extra_norm)
    tr, va = make(train), make(val)
    pool = parse_pooling(pooling)
    inputs = tr[0].shape[2]
    loss = lambda b: mil_loss(pool(head(b[0]), b[1]), b[2], balanced(b[2]))
    start = time.perf_counter()
    torch.manual_seed(args.seed)
    head = FailureHead(inputs, args.hidden)
    best, history = fit(head, lambda: loss(tr), lambda: loss(va), args, args.mil_epochs, args.patience)
    history['seconds'] = time.perf_counter() - start
    torch.save(dict(state=head.state_dict(), method=method, config=config, inputs=inputs, extra=extra,
                    extra_norm=extra_norm.state() if extra_norm else None, hidden=args.hidden, pooling=pooling),
               out / f'mil_{variant_name(method, pooling, args, extra)}.pt')
    scores = {}
    for split, idx in (('val', val), ('test', test)):
        x, mask, _ = make(idx)
        with torch.no_grad():
            s = head(x)
            bag = pool(s, mask)
            alpha = float(pooling.split(':')[1]) if pooling.startswith('sws') else None
            weights = sws_weights(s, mask, alpha) if alpha else None
        for j, i in enumerate(idx):
            e = episodes[i]
            n = int(mask[j].sum())
            scores.setdefault(split, []).append(dict(
                id=e['id'], seed=e['seed'], failed=e['failed'], onset=e['onset'], fall=e.get('fall', e['onset'] is not None),
                excluded=e.get('excluded', False), steps=e['steps'], friction=e['friction'], bag=float(bag[j]),
                window=s[j, :n].tolist(),
                weights=weights[j, :n].tolist() if weights is not None else None,
                time=data.windows(e, args.horizon)['time'].tolist()))
    return dict(scores=scores, pooling=pooling, method=method + (f'[{extra}]' if extra else ''), val_loss=best,
                history=history, parameters=sum(p.numel() for p in head.parameters()),
                inference_ms=inference_ms(model, head, method, ckpt, inputs - input_dim(method, ckpt['z_dim'])))


def inference_ms(model, head, method, ckpt, extra_dim=0, repeats=200):
    """CPU latency of one online window: world-model prediction plus head, batch of one."""
    z, a, e = torch.zeros(1, ckpt['z_dim']), torch.zeros(1, ckpt['action_dim']), torch.zeros(1, extra_dim)
    run = lambda: head(torch.cat([head_inputs(method, z, z, model(z, a) if method in ('world_model', 'wm_residual') else None), e], 1))
    with torch.no_grad():
        for _ in range(10):
            run()
        start = time.perf_counter()
        for _ in range(repeats):
            run()
    return 1e3 * (time.perf_counter() - start) / repeats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--rollouts', type=Path, nargs='+', required=True, help='directories searched for recordings')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--configs', nargs='+', default=list(data.CONFIGS), choices=list(data.CONFIGS))
    parser.add_argument('--methods', nargs='+', default=list(METHODS), choices=[*METHODS, 'wm_residual'],
                        help='MIL head inputs: activation z_{t+H}, world_model [z_t, z_hat, residual], wm_residual')
    parser.add_argument('--vlm-layer', type=data.layer_arg, default=10, help='index or relative depth, e.g. 50%%')
    parser.add_argument('--action-layer', type=data.layer_arg, default=10, help='index or relative depth, e.g. 50%%')
    parser.add_argument('--horizon', type=int, default=1, help='H in policy decisions (one decision = 10 actions, 1 s)')
    parser.add_argument('--top-k', type=float, default=0.2, help='fraction of valid windows in the Top-K mean')
    parser.add_argument('--poolings', nargs='+', help='MIL poolings, each trained from scratch: topk:<fraction>, '
                        'sws:<alpha> (differentiable SWS), sws_sg:<alpha> (SWS with stop-gradient weights); '
                        'default topk:<--top-k>')
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--fold-seed', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--wm-epochs', type=int, default=2000)
    parser.add_argument('--mil-epochs', type=int, default=500)
    parser.add_argument('--patience', type=int, default=100)
    parser.add_argument('--mil-extras', nargs='+', default=['none'],
                        choices=('none', 'vlm', 'vlm_shuffled'),
                        help='extra MIL inputs: the observed VLM activation z^VLM_{t+H} (e.g. beside an action-expert '
                        'world model), or a shuffled-episode control')
    parser.add_argument('--cross-fit', action='store_true', help='world-model inputs of each training episode come '
                        'from a world model trained without its fold (one per training fold); validation and test use '
                        'their mean, so residuals mean the same in training and at test time')
    parser.add_argument('--label-only', action='store_true', help='train on episode outcomes alone: keep every '
                        'episode, including annotation-excluded ones; annotations are then used only by evaluate.py '
                        '(onset metrics, and excluded episodes are left out of the test metrics)')
    parser.add_argument('--max-steps', type=int, help='cut every episode at this control step (removes the length cue)')
    parser.add_argument('--train-folds', type=int, help='train on only this many of the training folds (learning curve)')
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f'{args.out} is not empty')
    torch.set_num_threads(4)
    args.poolings = args.poolings or [f'topk:{args.top_k:g}']
    for pooling in args.poolings:
        parse_pooling(pooling)

    needed = {name for config in args.configs for name in data.CONFIGS[config]}
    needed |= {'vlm'} if {'vlm', 'vlm_shuffled'} & set(args.mil_extras) else set()
    loaded = data.load_rollouts(args.rollouts, args.vlm_layer, args.action_layer, keep_excluded=args.label_only)
    if args.max_steps:
        loaded = [data.truncate(e, args.max_steps) for e in loaded]
    episodes = [e for e in loaded if needed <= set(e['z']) and data.windows(e, args.horizon) is not None]
    if len(episodes) < len(loaded):
        print(f'using {len(episodes)} of {len(loaded)} episodes: the rest lack {sorted(needed)} or are shorter than H')
    n_fail = sum(e['failed'] for e in episodes)
    if min(n_fail, len(episodes) - n_fail) < args.folds:
        parser.error(f'{len(episodes) - n_fail} successes and {n_fail} failures cannot fill {args.folds} stratified folds')
    fold_of = data.folds(episodes, args.folds, args.fold_seed)
    args.out.mkdir(parents=True, exist_ok=True)
    protocol = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    protocol['rollouts'] = [str(p) for p in args.rollouts]
    protocol.update(episodes=[dict(id=e['id'], seed=e['seed'], failed=e['failed'], fold=int(f))
                              for e, f in zip(episodes, fold_of)])
    (args.out / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    results = {}
    for config in args.configs:
        for fold in range(args.folds):
            train, val, test = data.split(fold_of, fold, args.folds)
            if args.train_folds:
                kept = [(fold + 2 + j) % args.folds for j in range(args.train_folds)]
                train = train[np.isin(fold_of[train], kept)]
            out = args.out / config / f'fold_{fold}'
            out.mkdir(parents=True, exist_ok=True)
            wm = stage_a(episodes, train, val, test, config, args, out)
            cross = None
            if args.cross_fit and {'world_model', 'wm_residual'} & set(args.methods):
                cross = cross_fit(episodes, train, val, test, fold_of, config, args, out)
                _, norms, _ = load_world_model(out / 'world_model.pt')
                err = lambda idx, failed: float(np.mean([((t['z_future'] - cross(i)(t['z'], t['actions'])) ** 2).mean().item()
                                                         for i in idx if episodes[i]['failed'] == failed
                                                         for t in [tensors(episodes[i], config, norms, args.horizon)]]))
                wm['crossfit_mse'] = dict(train_success=err(train, False), train_failure=err(train, True),
                                          test_success=err(test, False), test_failure=err(test, True))
                print(f'{config} fold {fold}: cross-fitted MSE {wm["crossfit_mse"]}', flush=True)
            row = dict(world_model=wm, methods={})
            for method in args.methods:
                for pooling in args.poolings:
                    for extra in (None if e == 'none' else e for e in args.mil_extras):
                        row['methods'][variant_name(method, pooling, args, extra)] = stage_b(
                            episodes, train, val, test, method, config, args, out, pooling, extra,
                            cross if method in ('world_model', 'wm_residual') else None)
            results.setdefault(config, []).append(row)
            print(f'{config} fold {fold}: wm test-success mse {wm["test_success"]["mse"]:.3f} '
                  f'(copy {wm["test_success"]["copy_mse"]:.3f})', flush=True)
    (args.out / 'results.json').write_text(json.dumps(results))
    print(f'saved {args.out}')


if __name__ == '__main__':
    main()
