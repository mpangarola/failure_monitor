"""P² (Bhardwaj et al. 2026, "Progress Probes P²: Lightweight Runtime Monitoring for Vision-Language-Action Models",
arXiv 2610.31613), and the clock-only control. No failure data.

As in the paper: a linear probe zeta_hat = w^T z + b, fitted by (unregularized) linear regression, on mean-pooled
VLM-backbone activations z of successful trajectories, to the remaining progress zeta_t = 1 - t/T (T = trajectory
length in decisions). The score is s_t = zeta_hat_t - (1 - t/mu_T), mu_T the mean successful trajectory length, so a
positive score means behind its nominal progression; the episode score is its maximum. The paper does not name the
layer: we take the layer with the best R² on a held-out 20 % of the training successes (its 80/20 split), then refit on
all of them. Deviation: the paper fits on demonstrations; we have none of the policy on these tasks, so the probe is fit
on the policy's own training-fold successes. P² uses time (t/mu_T); the `clock` control (zeta_hat = 1, score t/mu_T)
shows how much of it is elapsed time alone.
"""

import numpy as np

from monitor import data
from monitor.method import padded, rows


def add_arguments(parser):
    pass


def linear_fit(x, y):
    """Least-squares w, b of y ≈ x w + b (no regularization)."""
    coef = np.linalg.lstsq(np.c_[x, np.ones(len(x))], y, rcond=None)[0]
    return coef[:-1], coef[-1]


def run(episodes, train, val, test, folds, target, args):
    ok = [i for i in train if not episodes[i]['failed']]
    z = lambda i: episodes[i]['z']['vlm']
    progress = lambda i: 1 - np.arange(len(z(i))) / (len(z(i)) - 1)
    rng = np.random.default_rng(args.seed)
    held = set(rng.choice(ok, max(1, len(ok) // 5), replace=False).tolist())
    fit_on, check = [i for i in ok if i not in held], sorted(held)
    best = None
    for layer in range(z(ok[0]).shape[1]):
        stack = lambda idx: np.concatenate([z(i)[:, layer] for i in idx]).astype(np.float64)
        w, b = linear_fit(stack(fit_on), np.concatenate([progress(i) for i in fit_on]))
        y = np.concatenate([progress(i) for i in check])
        r2 = 1 - np.mean((stack(check) @ w + b - y) ** 2) / np.var(y)
        if best is None or r2 > best[0]:
            best = (r2, layer)
    r2, layer = best
    w, b = linear_fit(np.concatenate([z(i)[:, layer] for i in ok]).astype(np.float64),
                      np.concatenate([progress(i) for i in ok]))
    mu_T = float(np.mean([len(z(i)) - 1 for i in ok]))
    print(f'p2: layer {layer}, held-out R2 {r2:.3f}, mu_T {mu_T:.1f}', flush=True)
    out = {}
    for name in ('p2', 'clock'):
        out[name] = {}
        for split, idx in (('val', val), ('test', test), ('target', target)):
            if not len(idx):
                continue
            values = []
            for i in idx:
                k = data.windows(episodes[i], 1)['end']
                zeta = z(i)[k, layer] @ w + b if name == 'p2' else 1.0
                values.append(np.asarray(zeta - (1 - k / mu_T), np.float32))
            s, mask = padded(values)
            out[name][split] = [dict(r, bag=max(r['window'])) for r in rows(episodes, idx, s, mask)]
    info = dict(layer=layer, r2_heldout=float(r2), mu_T=mu_T)
    return {name: dict(scores=scores, pooling='topk:0.001', method=name, val_loss=float('nan'), history={},
                       inference_ms=float('nan'), **(info if name == 'p2' else dict(mu_T=mu_T)))
            for name, scores in out.items()}
