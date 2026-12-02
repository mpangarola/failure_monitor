"""Cross-fitted consistency models on frozen policy activations (method.py): no episode is scored by a
model that was trained on it, and no time input is used.

Each model is fitted on training successes and predicts one quantity of a window (decision k -> k+1):
- `forward`: the action-expert world model, [z^AE_k, a_k] -> z^AE_{k+1};
- `forward_vlm`: the VLM world model, [z^VLM_k, a_k] -> z^VLM_{k+1};
- `joint`: one world model of both, [z^VLM_k, z^AE_k, a_k] -> [z^VLM_{k+1}, z^AE_{k+1}];
- `cross`: perception -> intent, z^VLM_{k+1} -> z^AE_{k+1}.

One model per training fold is trained on the other training folds' successes; training episodes are predicted by
their own fold's model, validation, test and target-task episodes by the mean of all of them. Per kind, the MIL heads are
(outcome labels only, pooled with --pooling):
- `<kind>_mil`: on [z^VLM_{k+1}, residual];
- `<kind>_residual_mil`: on the residual alone.
With `forward` and `forward_vlm`, `dual_mil` is the head on [z^VLM_{k+1}, r^AE, r^VLM] (two separate world models).
`vlm_mil` is the reference head on z^VLM_{k+1} alone. `--action-layer` picks the action-expert layer (default
`--layer`). With `--horizons 1 2 4`, H-step forward models [z^AE_{k+1-H}, a_{k+1-H}, ..., a_k] -> z^AE_{k+1} are fitted
the same way (direct prediction, one model per H; windows with fewer than H past decisions get a zero residual), giving
`forward<H>_mil` on [z^VLM_{k+1}, r^H] and `multi_mil` on [z^VLM_{k+1}, r^1, r^2, ...]; each residual uses only
executed actions, so it is causal. `--wm-loss nll` fits every model with the Gaussian negative log-likelihood (mean and
per-dimension variance) and uses the standardized residual (y - mu) / sigma; the default is the mean squared error.
`--no-cross-fit` (ablation) fits one model on all training successes instead. `--feature-heads` adds `ae_mil` on
z^AE_{k+1} and `vlm_ae_mil` on [z^VLM_{k+1}, z^AE_{k+1}]. `--residual relative` divides each window's residual by the
size of the observed change of the predicted quantity (the error of predicting that nothing changes), so idle windows
no longer look well predicted, and `--residual-dims n` keeps the residual's n main directions on the training
successes, whitened (see `Shape`); the default is the raw residual vector. Every fold's models are saved to
`fold_<i>/models.pt` (normalization, world-model members, residual shaping, heads) for monitor.ConsistencyMonitor.
`--target-norm k` normalizes the target task with its own statistics, from k of its successes (no failure labels),
which are then left out of the target scores. `--route-layers 4 8 10 14 18` adds layer routing (see `routed`): one
world model per layer and an online router (model.LayerRouter) that weights the layers per window.
"""

import argparse
import json

import numpy as np
import torch

from monitor import data
from monitor.model import LayerRouter, mlp
from monitor.method import head, padded, scored, trained
from monitor.train import fit


def window_layer(e, key, layers):
    """Per-decision features of one family at its layer (all-layer recordings), or as loaded."""
    z = e['z'][key]
    return z[:, data.layer_index(layers[key], z.shape[1])] if z.ndim == 3 else z


def window_arrays(e, layers, norms):
    """Normalized per-window arrays of one episode: z^VLM_k, z^VLM_{k+1}, z^AE_k, z^AE_{k+1}, a_k."""
    w = data.windows(e, 1)
    pick = lambda key: e['z'][key][:, data.layer_index(layers[key], e['z'][key].shape[1])] if e['z'][key].ndim == 3 else e['z'][key]
    v, a = norms['vlm'](pick('vlm')), norms['action_expert'](pick('action_expert'))
    return dict(v0=v[w['start']], v1=v[w['end']], a0=a[w['start']], a1=a[w['end']], act=norms['actions'](w['actions']))


def io(kind, x):
    """(input, target) of one kind from window arrays."""
    if kind == 'forward':
        return np.concatenate([x['a0'], x['act']], 1), x['a1']
    if kind == 'forward_vlm':
        return np.concatenate([x['v0'], x['act']], 1), x['v1']
    if kind == 'joint':
        return np.concatenate([x['v0'], x['a0'], x['act']], 1), np.concatenate([x['v1'], x['a1']], 1)
    if kind == 'cross':
        return x['v1'], x['a1']
    raise ValueError(kind)


def change(kind, x):
    """Observed change of the quantity a kind predicts over the window, or None when it has no previous value
    (`cross` maps perception to intent at the same decision)."""
    if kind == 'forward':
        return x['a1'] - x['a0']
    if kind == 'forward_vlm':
        return x['v1'] - x['v0']
    if kind == 'joint':
        return np.concatenate([x['v1'] - x['v0'], x['a1'] - x['a0']], 1)
    return None


class Shape:
    """The residual as the MIL head sees it. `relative`: each window's residual divided by the norm of the observed
    change (+ 1e-3), i.e. the error relative to predicting no change; the raw error is small whenever the activations
    barely move, as in the idle tail of a failed episode. `dims` > 0: the projection on the residual's `dims` main
    directions over the training successes, each scaled to unit variance there."""

    def __init__(self, relative=False, dims=0, mean=None, basis=None, scale=None):
        self.relative, self.dims, self.mean, self.basis, self.scale = relative, dims, mean, basis, scale

    def scaled(self, residual, delta):
        if not self.relative or delta is None:
            return residual
        return residual / (np.linalg.norm(delta, axis=1, keepdims=True) + 1e-3)

    def fit(self, bank):
        if self.dims:
            self.mean = bank.mean(0)
            _, values, vectors = np.linalg.svd(bank - self.mean, full_matrices=False)
            self.basis, self.scale = vectors[:self.dims].T.copy(), values[:self.dims] / np.sqrt(len(bank))

    def __call__(self, residual, delta):
        r = self.scaled(residual, delta)
        return ((r - self.mean) @ self.basis / self.scale if self.dims else r).astype(np.float32)

    def state(self):
        return dict(relative=self.relative, dims=self.dims, mean=self.mean, basis=self.basis, scale=self.scale)


class Regressor(torch.nn.Module):
    """World model predicting the target from x = [z_k, actions] (z_k first); with `gaussian` also a per-dimension
    log-variance (clamped to [-6, 6]). `arch` (world-model capacity sweep): `mlp` (default, 2 hidden layers), `linear`,
    `copy` (no model: predicts z_k, i.e. that nothing changes), `delta` (z_k + mlp(x)), `deep` (4 hidden layers with
    layer norm, z_k + f(x))."""

    def __init__(self, inputs, outputs, hidden=256, gaussian=False, arch='mlp'):
        super().__init__()
        self.outputs, self.gaussian, self.arch = outputs, gaussian, arch
        width = 2 * outputs if gaussian else outputs
        if arch == 'linear':
            self.f = torch.nn.Linear(inputs, width)
        elif arch == 'deep':
            layers, n = [], inputs
            for _ in range(4):
                layers += [torch.nn.Linear(n, hidden), torch.nn.LayerNorm(hidden), torch.nn.GELU()]
                n = hidden
            self.f = torch.nn.Sequential(*layers, torch.nn.Linear(hidden, width))
        elif arch in ('mlp', 'delta'):
            self.f = mlp(inputs, width, hidden)
        elif arch != 'copy':
            raise ValueError(arch)

    def forward(self, x):
        if self.arch == 'copy':
            return x[:, :self.outputs], torch.zeros_like(x[:, :self.outputs])
        out = self.f(x)
        mu = out[:, :self.outputs]
        if self.arch in ('delta', 'deep'):
            mu = mu + x[:, :self.outputs]
        return mu, out[:, self.outputs:].clamp(-6, 6) if self.gaussian else torch.zeros_like(mu)

    def loss(self, x, y):
        """Mean squared error, or the Gaussian negative log-likelihood 0.5 (log s^2 + (y - mu)^2 / s^2) (constant dropped)."""
        mu, log_var = self(x)
        return (0.5 * (log_var + (y - mu) ** 2 * torch.exp(-log_var))).mean() if self.gaussian else ((mu - y) ** 2).mean()


def fit_regressor(x, y, vx, vy, args):
    torch.manual_seed(args.seed)
    device = torch.device(getattr(args, 'device', 'cpu'))
    arch = getattr(args, 'wm_arch', 'mlp')
    model = Regressor(x.shape[1], y.shape[1], getattr(args, 'wm_hidden', None) or args.hidden,
                      args.wm_loss == 'nll' and arch != 'copy', arch).to(device)
    if arch == 'copy':
        return model.cpu().eval()
    x, y, vx, vy = (torch.from_numpy(a).to(device) for a in (x, y, vx, vy))
    fit(model, lambda: model.loss(x, y), lambda: model.loss(vx, vy), args, args.epochs, args.patience)
    return model.cpu().eval()


def routed(episodes, ok, arrays, fit_norms, residuals, mil, methods, test, target, args):
    """Layer routing over --route-layers (VLM layer l with the action-expert layer l): per layer, the
    cross-fitted forward residual and `forward_l<l>_mil` on [z^VLM_l, r^AE_l]; `best_layer_mil` = the one with the
    lowest validation MIL loss; `static_mix_mil` = one learned softmax weighting of the layers; `routed_mil` = an online
    router choosing the layer weights per window from that window's features (model.LayerRouter). Test and target rows
    of the mixes keep their per-window layer weights (`gates`)."""
    per = {}
    for l in args.route_layers:
        layers = dict(vlm=l, action_expert=l)
        norms = fit_norms(ok, layers)
        x = {i: {k: v.astype(np.float32) for k, v in window_arrays(episodes[i], layers, norms).items()} for i in arrays}
        r = residuals(lambda i: io('forward', x[i]))
        per[l] = {i: np.concatenate([x[i]['v1'], r[i]], 1) for i in arrays}
        mil(f'forward_l{l}_mil', lambda i: per[l][i])
        print(f'routing layer {l}: done', flush=True)
    best = min(args.route_layers, key=lambda l: methods[f'forward_l{l}_mil']['val_loss'])
    methods['best_layer_mil'] = dict(methods[f'forward_l{best}_mil'], method='best_layer_mil', layer=best)
    stacked = lambda i: np.stack([per[l][i] for l in args.route_layers], 1)
    for name, static in (('static_mix_mil', True), ('routed_mil', False)):
        net, make = mil(name, stacked, lambda width, args: LayerRouter(len(args.route_layers), width, head(width, args), static))
        for split, idx in (('test', test), ('target', target)):
            if len(idx):
                x, mask = make(idx)
                with torch.no_grad():
                    g = net.gates(x)
                for j, row in enumerate(methods[name]['scores'][split]):
                    row['gates'] = g[j, :int(mask[j].sum())].tolist()
        methods[name]['layers'] = list(args.route_layers)


def horizon_xy(e, layers, norms, horizon):
    """H-step forward pairs of one episode: x = [z^AE_j, a_j .. a_{j+H-1}] (normalized), y = z^AE_{j+H}."""
    w = data.windows(e, horizon)
    width = norms['action_expert'].mean.shape[0]
    if w is None:
        return np.zeros((0, width + horizon * norms['actions'].mean.shape[0]), np.float32), np.zeros((0, width), np.float32)
    z = e['z']['action_expert']
    a = norms['action_expert'](z[:, data.layer_index(layers['action_expert'], z.shape[1])] if z.ndim == 3 else z)
    x = np.concatenate([a[w['start']], data.normalized_actions(w['actions'], norms, horizon)], 1)
    return x.astype(np.float32), a[w['end']].astype(np.float32)


def novelty(residual, ok, task_of, k, args):
    """Per window: mean distance of its residual to the k nearest residual windows of its task's training successes
    (all training successes for a task without any; an episode's own windows excluded), standardized by the same
    quantity over those successes' windows -> {episode: (windows, 1)}. Residuals of the training successes are
    cross-fitted (out of fold), so they are as unseen as everyone else's."""
    device = torch.device(getattr(args, 'device', 'cpu'))
    tasks = {task_of(i) for i in residual}
    out = {}
    for t in tasks:
        own = [i for i in ok if task_of(i) == t] or list(ok)
        bank = torch.from_numpy(np.concatenate([residual[i] for i in own])).to(device)
        owner = torch.from_numpy(np.concatenate([np.full(len(residual[i]), i) for i in own])).to(device)

        def score(i):
            q = torch.from_numpy(residual[i]).to(device)
            d = torch.cdist(q, bank)
            d[:, owner == i] = float('inf')
            return d.topk(min(k, d.shape[1]), largest=False).values.mean(1).cpu().numpy()
        members = [i for i in residual if task_of(i) == t]
        raw = {i: score(i) for i in members}
        ref = np.concatenate([raw[i] for i in own if i in raw]) if any(i in raw for i in own) else \
            np.concatenate([score(i) for i in own])
        mu, sd = ref.mean(), ref.std() + 1e-6
        out.update({i: ((v - mu) / sd)[:, None].astype(np.float32) for i, v in raw.items()})
    return out


def success_scores(episodes, mil_result, novelties, splits, task_of):
    """Scores that use no failure label beside a trained MIL head's (see --success-scores): for each {name: novelty}
    (novelty() of some window features), `name`, the window novelty as its causal trailing mean over 5 windows, and
    `mil+name`, the larger of the head's live score (monitor.timing.online) and that novelty, each standardized per
    task on the validation successes (pooled over tasks for a task without any)."""
    from monitor.timing import online

    def trailing(v):
        c, t = np.r_[0.0, np.cumsum(v)], np.arange(1, len(v) + 1)
        return (c[t] - c[np.maximum(t - 5, 0)]) / np.minimum(t, 5)
    out = {}
    for source, nov in novelties.items():
        split_rows = {}  # split -> [(episode, MIL row, MIL live score, novelty)]
        for split, idx in splits:
            rows = mil_result['scores'].get(split, [])
            split_rows[split] = [(i, r, online(r), trailing(nov[i][:, 0])) for i, r in zip(idx, rows)]
        ok = [(task_of(i), m, n) for i, r, m, n in split_rows.get('val', []) if not episodes[i]['failed']]
        stats = lambda values: (np.mean(values), np.std(values) + 1e-6)
        pooled = [stats(np.concatenate([x[j] for x in ok])) for j in (1, 2)]
        per_task = {t: [stats(np.concatenate([x[j] for x in ok if x[0] == t])) for j in (1, 2)] for t, _, _ in ok}
        names = (source, f'mil+{source}')
        out.update({name: dict(scores={}, pooling='window', method=name, val_loss=float('nan'), history=[],
                               inference_ms=float('nan')) for name in names})
        for split, items in split_rows.items():
            for name in names:
                out[name]['scores'][split] = []
            for i, r, m, n in items:
                (mu_m, sd_m), (mu_n, sd_n) = per_task.get(task_of(i), pooled)
                for name, sc in zip(names, (n, np.maximum((m - mu_m) / sd_m, (n - mu_n) / sd_n))):
                    row = {k: v for k, v in r.items() if k != 'logits'}
                    out[name]['scores'][split].append(dict(row, window=sc.tolist(), bag=float(sc.max())))
    return out


def ensemble_scores(results, splits, episodes, task_of):
    """The average of several scores (see --knn with --success-scores: MIL head, kNN and residual novelty): each one's
    live window scores (monitor.timing.online) standardized per task on the validation successes (pooled over tasks
    for a task without any), averaged window by window; the episode score is the highest average (still live)."""
    from monitor.timing import online
    live = [{split: [online(r) for r in res['scores'].get(split, [])] for split, _ in splits} for res in results]
    stats = []
    for res, values in zip(results, live):
        ok = [(task_of(i), v) for (i, r), v in zip(zip(dict(splits)['val'], res['scores'].get('val', [])), values['val'])
              if not episodes[i]['failed']]
        st = lambda vs: (np.concatenate(vs).mean(), np.concatenate(vs).std() + 1e-6)
        pooled = st([v for _, v in ok])
        stats.append({t: st([v for tt, v in ok if tt == t]) for t in {t for t, _ in ok}} | {None: pooled})
    out = dict(scores={}, pooling='window', method='ensemble', val_loss=float('nan'), history=[], inference_ms=float('nan'))
    for split, idx in splits:
        rows = results[0]['scores'].get(split, [])
        out['scores'][split] = []
        for j, (i, r) in enumerate(zip(idx, rows)):
            z = [(v[split][j] - st.get(task_of(i), st[None])[0]) / st.get(task_of(i), st[None])[1] for v, st in zip(live, stats)]
            n = min(len(x) for x in z)
            mean = np.mean([x[:n] for x in z], 0)
            row = {k: v for k, v in r.items() if k not in ('logits', 'weights')}
            out['scores'][split].append(dict(row, window=mean.tolist(), time=r['time'][:n], bag=float(mean.max())))
    return out


def knn_scores(episodes, inputs, train, splits, k, device):
    """Non-parametric scores on the method's window inputs (see --knn): per window, the mean distance to its k nearest
    training-success windows minus that to the k nearest training-failure windows (one bank per class over all
    tasks; an episode's own windows excluded); the live score is the window score."""
    bank = lambda idx: (torch.from_numpy(np.concatenate([inputs(i) for i in idx])).float().to(device),
                        torch.from_numpy(np.concatenate([np.full(len(inputs(i)), i) for i in idx])).to(device))
    banks = [bank([i for i in train if episodes[i]['failed'] == failed]) for failed in (False, True)]

    def distance(i, b):
        x, owner = b
        d = torch.cdist(torch.from_numpy(inputs(i)).float().to(device), x)
        d[:, owner == i] = float('inf')
        return d.topk(min(k, d.shape[1]), largest=False).values.mean(1)
    out = {}
    for split, idx in splits:
        if len(idx):
            values = [(distance(i, banks[0]) - distance(i, banks[1])).cpu().numpy().astype(np.float32) for i in idx]
            s, mask = padded(values)
            out[split] = scored(episodes, idx, s, mask, 'topk:0.001')
    return dict(scores=out, pooling='topk:0.001', method='knn', val_loss=float('nan'), history=[],
                inference_ms=float('nan'))


def consistency(episodes, train, val, test, folds, args, target=()):
    ok = [i for i in train if not episodes[i]['failed']]
    layers = dict(vlm=args.layer, action_expert=args.layer if args.ae_layer is None else args.ae_layer)
    pick = lambda i, key, layers: window_layer(episodes[i], key, layers)
    fit_norms = lambda idx, layers=layers: dict(
        **{key: data.Normalizer.fit([pick(i, key, layers) for i in idx]) for key in ('vlm', 'action_expert')},
        actions=data.Normalizer.fit([data.windows(episodes[i], 1)['actions'] for i in idx]))
    norms = fit_norms(ok)
    norm_of = {i: norms for i in (*train, *val, *test, *target)}
    task_of = lambda i: episodes[i].get('task')
    if getattr(args, 'task_norm', False):  # each task standardized by its own training successes (pooled without any)
        per_task = {t: fit_norms(idx) for t in {task_of(i) for i in ok}
                    if len(idx := [i for i in ok if task_of(i) == t]) >= 10}
        norm_of = {i: per_task.get(task_of(i), norms) for i in norm_of}
    if args.target_norm and len(target):
        # Per-task normalization: the target task's own statistics from k of its successes (left out of its scores).
        rng = np.random.default_rng(args.seed)
        calib = list(getattr(args, 'target_calib', None) or rng.choice(
            [i for i in target if not episodes[i]['failed']], args.target_norm, replace=False).tolist())
        target = [i for i in target if i not in calib]
        norm_of.update({i: fit_norms(calib) for i in target})
    arrays = {i: {k: v.astype(np.float32) for k, v in window_arrays(episodes[i], layers, norm_of[i]).items()}
              for i in (*train, *val, *test, *target)}
    val_ok = [i for i in val if not episodes[i]['failed']]
    methods, nets, fitted, shapes, skill = {}, {}, {}, {}, {}

    only = set(getattr(args, 'only_heads', None) or ())
    pooling_of = dict(s.split('=', 1) for s in (getattr(args, 'head_pooling', None) or ()))

    def mil(name, inputs, model=head):
        """MIL head `model(width, args)` on window inputs(i) of every episode. --only-heads skips the others;
        --head-pooling name=pooling trains this head with its own pooling (each head is seeded on its own, so the
        result equals a separate run with that pooling)."""
        if only and name not in only:
            return None, None
        a = argparse.Namespace(**{**vars(args), 'pooling': pooling_of[name]}) if name in pooling_of else args
        make = lambda idx: padded([inputs(i).astype(np.float32) for i in idx])
        torch.manual_seed(a.seed)
        net = nets[name] = model(make([train[0]])[0].shape[-1], a)
        methods[name] = trained(episodes, train, val, test, net, make, a, name, target)
        return net, make

    def shaped(name, raw, delta):
        """Residuals raw[i] of every episode as the heads see them (see Shape), fitted on the training successes."""
        shape = shapes[name] = Shape(getattr(args, 'residual', 'raw') == 'relative', getattr(args, 'residual_dims', 0))
        shape.fit(np.concatenate([shape.scaled(raw[i], delta(i)) for i in ok]))
        return {i: shape(r, delta(i)) for i, r in raw.items()}

    def residuals(xy, name=None):
        """Cross-fitted residual y - f(x) of every episode, for pairs xy(i) -> (x, y); `name` keeps the models."""
        cat = lambda idx, part: np.concatenate([xy(i)[part] for i in idx])
        members, err = {}, {}
        if args.no_cross_fit:  # ablation: one model on all training successes, which also scores them (in-sample)
            members = {-1: fit_regressor(cat(ok, 0), cat(ok, 1), cat(val_ok, 0), cat(val_ok, 1), args)}
        for j in [] if args.no_cross_fit else sorted(set(folds[train].tolist())):
            fit_on = [i for i in ok if folds[i] != j]
            members[j] = fit_regressor(cat(fit_on, 0), cat(fit_on, 1), cat(val_ok, 0), cat(val_ok, 1), args)
        if name:
            fitted[name] = members
        out = {}
        for i in arrays:
            x, y = map(torch.from_numpy, xy(i))
            with torch.no_grad():
                preds = [members[int(folds[i])](x)] if int(folds[i]) in members else [m(x) for m in members.values()]
                mu = torch.stack([m for m, _ in preds]).mean(0)
                var = torch.stack([v.exp() for _, v in preds]).mean(0)
            # MSE: y - mu. Gaussian NLL: (y - mu) / sigma, the residual in units of its predicted spread.
            out[i] = ((y - mu) / var.sqrt() if args.wm_loss == 'nll' else y - mu).numpy()
            err[i] = (float(((y - mu) ** 2).sum()), float(((y - x[:, :y.shape[1]]) ** 2).sum()), y.numel())
        if name:
            skill[name] = err
        return out

    found, novs = {}, {}
    for kind in args.kinds:
        residual = found[kind] = shaped(kind, residuals(lambda i: io(kind, arrays[i]), kind),
                                        lambda i: change(kind, arrays[i]))
        k = getattr(args, 'novelty', 0)
        if k:  # + how unusual each window's residual is for its own task (distance to that task's successes)
            nov = novs[kind] = novelty(residual, ok, task_of, k, args)
            mil(f'{kind}_novelty_mil', lambda i: nov[i])
            residual = {i: np.concatenate([r, nov[i]], 1) for i, r in residual.items()}
        mil(f'{kind}_mil', lambda i: np.concatenate([arrays[i]['v1'], residual[i]], 1))
        mil(f'{kind}_residual_mil', lambda i: residual[i])
        if getattr(args, 'success_scores', 0):  # beside the heads, scores trained on successes only
            k = args.success_scores
            features = {i: arrays[i]['a1'] for i in arrays}  # the action expert's window features (the kNN baseline's)
            extra = success_scores(episodes, methods[f'{kind}_mil'],
                                   dict(novelty=novelty(found[kind], ok, task_of, k, args),
                                        ae_novelty=novelty(features, ok, task_of, k, args)),
                                   (('val', val), ('test', test), ('target', target)), task_of)
            methods.update({f'{kind}_{name}': result for name, result in extra.items()})
        if getattr(args, 'knn', 0):  # beside the heads, kNN on the same window inputs (both classes' banks)
            splits = (('val', val), ('test', test), ('target', target))
            device = getattr(args, 'device', 'cpu')
            methods[f'{kind}_residual_knn'] = knn_scores(episodes, lambda i: found[kind][i], train, splits, args.knn, device)
            methods[f'{kind}_knn'] = knn_scores(episodes, lambda i: np.concatenate([arrays[i]['v1'], found[kind][i]], 1),
                                                train, splits, args.knn, device)
            if getattr(args, 'success_scores', 0):  # the three scores averaged (a live score, no extra training)
                methods[f'{kind}_mil+knn+novelty'] = ensemble_scores(
                    [methods[f'{kind}_mil'], methods[f'{kind}_knn'], methods[f'{kind}_novelty']], splits, episodes, task_of)
        print(f'consistency {kind}: done', flush=True)
    if {'forward', 'forward_vlm'} <= set(found):
        mil('dual_mil', lambda i: np.concatenate([arrays[i]['v1'], found['forward'][i], found['forward_vlm'][i]], 1))
        if novs:  # + each world model's residual novelty, standardized per task on its successes (task-independent)
            both = lambda i: np.concatenate([arrays[i]['v1'], found['forward'][i], found['forward_vlm'][i],
                                             novs['forward'][i], novs['forward_vlm'][i]], 1)
            mil('dual_novelty_mil', both)
            # + the observation embedding's own novelty for its task (what is seen, beside how it evolves)
            seen = novelty({i: arrays[i]['v1'] for i in arrays}, ok, task_of, args.novelty, args)
            mil('dual_obs_novelty_mil', lambda i: np.concatenate([both(i), seen[i]], 1))
    steps = {1: found['forward']} if 'forward' in found else {}
    for h in (h for h in args.horizons if h > 1):
        pairs = {i: horizon_xy(episodes[i], layers, norm_of[i], h) for i in arrays}
        width = pairs[train[0]][1].shape[1]
        raw = shaped(f'forward{h}', residuals(lambda i: pairs[i], f'forward{h}'), lambda i: pairs[i][1] - pairs[i][0][:, :width])
        # The H-step residual of window j ends at decision j + H, the end of 1-step window j + H - 1.
        steps[h] = {i: np.concatenate([np.zeros((len(arrays[i]['v1']) - len(r), r.shape[1]), np.float32), r])
                    for i, r in raw.items()}
        mil(f'forward{h}_mil', lambda i: np.concatenate([arrays[i]['v1'], steps[h][i]], 1))
        print(f'consistency forward H = {h}: done', flush=True)
    if len(steps) > 1:
        mil('multi_mil', lambda i: np.concatenate([arrays[i]['v1'], *(steps[h][i] for h in sorted(steps))], 1))
    mil('vlm_mil', lambda i: arrays[i]['v1'])
    if args.route_layers:
        routed(episodes, ok, arrays, fit_norms, residuals, mil, methods, test, target, args)
    if args.feature_heads:  # feature ablation: the action expert alone and beside the VLM, no world model
        mil('ae_mil', lambda i: arrays[i]['a1'])
        mil('vlm_ae_mil', lambda i: np.concatenate([arrays[i]['v1'], arrays[i]['a1']], 1))
    if skill and getattr(args, 'out', None) is not None:  # world-model skill: squared error vs the copy baseline
        groups = dict(train_success=[i for i in ok], val_success=val_ok,
                      test_success=[i for i in test if not episodes[i]['failed']],
                      test_failure=[i for i in test if episodes[i]['failed']])
        report = {}
        for name, err in skill.items():
            report[name] = {}
            for g, idx in groups.items():
                e = np.array([err[i] for i in idx if i in err]).reshape(-1, 3)
                if len(e):
                    report[name][g] = dict(mse=e[:, 0].sum() / e[:, 2].sum(), copy_mse=e[:, 1].sum() / e[:, 2].sum(),
                                           skill=1 - e[:, 0].sum() / e[:, 1].sum())
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / 'world_model.json').write_text(json.dumps(report, indent=1))
    if getattr(args, 'fold', None) is not None:  # everything monitor.ConsistencyMonitor needs to score online
        out = args.out / f'fold_{args.fold}'
        out.mkdir(parents=True, exist_ok=True)
        torch.save(dict(
            layers=layers, norms={key: norm.state() for key, norm in norms.items()}, hidden=args.hidden,
            pooling=args.pooling, wm_loss=args.wm_loss, wm_arch=getattr(args, 'wm_arch', 'mlp'),
            kinds={kind: dict(members=[m.state_dict() for m in members.values()], shape=shapes[kind].state())
                   for kind, members in fitted.items()},
            heads={name: net.state_dict() for name, net in nets.items() if not isinstance(net, LayerRouter)}),
            out / 'models.pt')
    return methods
