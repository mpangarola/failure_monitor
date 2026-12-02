"""FIPER (Römer et al. 2025, "Failure Prediction at Runtime for Generative Robot Policies", NeurIPS 2025,
arXiv 2510.09459), following the authors' code (utiasDSL/fiper). No failure data.

- `rnd_oe`: random network distillation on the policy's observation embedding (raw; `--fiper-family` /
  `--fiper-layer`, default the VLM's last layer, what the action module conditions on): frozen target
  in -> 1024 -> 2048 -> 4096 -> 512 (LeakyReLU), predictor in -> 1024 -> 2048 -> 4096 (LeakyReLU) -> 2048 -> 1024
  (ReLU) -> 512, orthogonal init (gain sqrt 2), score = L2 distance; AdamW lr 1e-4, weight decay 1e-5, cosine to 1e-6,
  batch 256, at most 250 epochs, early stopping (patience 7) on a 10 % split, trained on the training successes.
- `ace`: action-chunk entropy of K sampled chunks per decision: for each step of the chunk, the base-2 entropy of the
  sampled end-effector positions on a 3-D grid whose cell is 3 % of the training successes' position range per axis,
  averaged over the chunk's steps.
- `fiper`: both alarms together (their `and` combination): per step min(rnd_oe_w / tau_rnd, ace_w / tau_ace), tau the
  q quantile of the calibration successes' maximum windowed score (their ct_quantile).
Scores are summed over a sliding window of w decisions; w (and q for `fiper`) come from their grids, chosen per fold
by validation AUROC; the validation successes are the calibration set. The episode score is the maximum.
`ace` and `fiper` need sampled chunks (`decisions/samples`, e.g. `make serve-groot ARGS="--hidden --samples 10"`).
"""

import numpy as np
import torch
from torch import nn

from monitor import data
from monitor.model import auroc
from monitor.method import padded, scored
from policies.cartesian import absolute_targets

WINDOWS = (1, 2, 3, 5, 7, 10, 15, 20)  # decisions (1 s each); FIPER's grid runs 1..50 policy steps
QUANTILES = (0.9, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99)


def add_arguments(parser):
    parser.add_argument('--fiper-family', default='vlm', choices=['vlm', 'action_expert'])
    parser.add_argument('--fiper-layer', type=data.layer_arg, default=-1)
    parser.add_argument('--fiper-epochs', type=int, default=250)


def networks(width, out=512):
    leaky, relu = nn.LeakyReLU, nn.ReLU
    target = nn.Sequential(nn.Linear(width, 1024), leaky(), nn.Linear(1024, 2048), leaky(), nn.Linear(2048, 4096), leaky(),
                           nn.Linear(4096, out))
    predictor = nn.Sequential(nn.Linear(width, 1024), leaky(), nn.Linear(1024, 2048), leaky(), nn.Linear(2048, 4096),
                              leaky(), nn.Linear(4096, 2048), relu(), nn.Linear(2048, 1024), relu(), nn.Linear(1024, out))
    for module in [*target.modules(), *predictor.modules()]:
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, np.sqrt(2))
            nn.init.zeros_(module.bias)
    for p in target.parameters():
        p.requires_grad_(False)
    return target, predictor


def train_rnd(x, args, device):
    """FIPER's RND training (rnd_trainer.py) on rows x (n, width); returns the score function."""
    torch.manual_seed(args.seed)
    target, predictor = (net.to(device) for net in networks(x.shape[1]))
    error = lambda v: (predictor(v) - target(v)).norm(dim=1)
    x = torch.from_numpy(x).float().to(device)
    held = torch.from_numpy(np.random.default_rng(args.seed).permutation(len(x))[:max(1, len(x) // 10)]).to(device)
    keep = torch.ones(len(x), dtype=torch.bool, device=device)
    keep[held] = False
    train, val = x[keep], x[held]
    optimizer = torch.optim.AdamW(predictor.parameters(), lr=1e-4, weight_decay=1e-5, eps=1e-8)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.fiper_epochs, eta_min=1e-6)
    best, best_state, wait = np.inf, None, 0
    for epoch in range(args.fiper_epochs):
        predictor.train()
        losses = []
        for idx in torch.randperm(len(train), device=device).split(256):
            optimizer.zero_grad()
            loss = error(train[idx]).mean()
            loss.backward()
            optimizer.step()
            losses.append(float(loss))
        scheduler.step()
        predictor.eval()
        with torch.no_grad():
            val_loss = float(error(val).mean())
        if val_loss < best:
            best, best_state, wait = val_loss, {k: v.clone() for k, v in predictor.state_dict().items()}, 0
        else:
            wait += 1
        if wait >= 7 or (epoch > 20 and val_loss / np.mean(losses) > 5):
            break
    predictor.load_state_dict(best_state)
    predictor.eval()
    return lambda v: error(torch.from_numpy(v).float().to(device)).detach().cpu().numpy()


def positions(e):
    """Absolute end-effector positions of the sampled chunks (decisions, K, H, 3)."""
    return np.stack([absolute_targets(state, chunk)[..., :3] for state, chunk in zip(e['state'], e['samples'])])


def chunk_entropy(points, cell):
    """FIPER's _entropy_endpoints averaged over the chunk: points (K, H, 3) -> mean over H of the base-2 entropy of the
    K positions on a grid of `cell` spanning their range (plus 1 % on each side)."""
    values = []
    for p in points.transpose(1, 0, 2):
        low, high = p.min(0), p.max(0)
        pad = 0.01 * (high - low)
        low, high = low - pad, high + pad
        edges = [np.arange(low[d], high[d] + cell[d], cell[d]) for d in range(3)]
        idx = np.stack([np.digitize(p[:, d], edges[d]) - 1 for d in range(3)], 1)
        _, counts = np.unique(idx, axis=0, return_counts=True)
        q = counts / counts.sum()
        values.append(float(-(q * np.log2(q)).sum()))
    return float(np.mean(values))


def windowed(score, w):
    """Sum over the last w decisions (FIPER's _apply_window_size)."""
    c = np.cumsum(np.concatenate([[0.0], score]))
    return c[1:] - c[np.maximum(np.arange(1, len(c)) - w, 0)]


def run(episodes, train, val, test, folds, target, args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ok = [i for i in train if not episodes[i]['failed']]
    family, layer = args.fiper_family, args.fiper_layer
    ends = lambda i: data.windows(episodes[i], 1)['end']
    embedding = lambda i: episodes[i]['z'][family][:, data.layer_index(layer, episodes[i]['z'][family].shape[1])][ends(i)]
    rnd = train_rnd(np.concatenate([embedding(i) for i in ok]).astype(np.float32), args, device)
    everyone = (*val, *test, *target)
    raw = {'rnd_oe': {i: rnd(embedding(i).astype(np.float32)) for i in everyone}}
    if all('samples' in episodes[i] for i in (*ok, *everyone)):
        reach = np.concatenate([positions(episodes[i]).reshape(-1, 3) for i in ok])
        span = reach.max(0) - reach.min(0)
        cell = np.where(span == 0, span.max(), span) * 0.03
        raw['ace'] = {i: np.array([chunk_entropy(p, cell) for p in positions(episodes[i])[ends(i)]]) for i in everyone}
    else:
        print('fiper: no sampled chunks (decisions/samples), only rnd_oe', flush=True)
    val_ok = [i for i in val if not episodes[i]['failed']]
    labels = np.array([episodes[i]['failed'] for i in val])
    best = {}
    for name in raw:  # window per method by validation AUROC of the episode maximum
        best[name] = max(WINDOWS, key=lambda w: auroc(np.array([windowed(raw[name][i], w).max() for i in val]), labels))
    curves = {name: {i: windowed(raw[name][i], best[name]) for i in everyone} for name in raw}
    settings = {name: dict(window=best[name]) for name in raw}
    if 'ace' in raw:
        tau = lambda name, q: max(np.quantile([curves[name][i].max() for i in val_ok], q), 1e-12)
        combine = lambda q: {i: np.minimum(curves['rnd_oe'][i] / tau('rnd_oe', q), curves['ace'][i] / tau('ace', q))
                             for i in everyone}
        q = max(QUANTILES, key=lambda q: auroc(np.array([combine(q)[i].max() for i in val]), labels))
        curves['fiper'], settings['fiper'] = combine(q), dict(windows=best, quantile=q)
    methods = {}
    for name, curve in curves.items():
        out = {}
        for split, idx in (('val', val), ('test', test), ('target', target)):
            if len(idx):
                s, mask = padded([curve[i].astype(np.float32) for i in idx])
                out[split] = scored(episodes, idx, s, mask, 'topk:0.001')  # episode score = maximum
        methods[name] = dict(scores=out, pooling='topk:0.001', method=name, val_loss=float('nan'), history={},
                             inference_ms=float('nan'), feature=f'{family} layer {layer}', setting=settings[name])
        print(f'{name}: {settings[name]}', flush=True)
    return methods
