"""SAFE (Gu et al. 2025, "SAFE: Multitask Failure Detection for Vision-Language-Action Models", arXiv 2506.09937).

Trained on success and failure rollouts (episode labels). Features e_t at each window end (decision k+1), raw as in
the authors' code (vla-safe/SAFE, normalize_hidden_states off): for pi0, SAFE takes the action expert's last layer before the velocity projection
(`--safe-layer 18` of `action_expert`). Deviation: our recording holds the mean over the action tokens at the last
flow step, so SAFE's First / Last / First&Last choices over the horizon and the diffusion steps cannot be reproduced.
- `safe_mlp`: s_t = sum_{tau <= t} sigmoid(g(e_tau)), g a 2-layer ReLU MLP (hidden 256); per-step loss s_t for
  successes and -s_t for failures (the paper's y (t - s_t) + (1 - y) s_t up to a constant).
- `safe_lstm`: s_t = sigmoid(w^T LSTM(e_{1:t})), 1 LSTM layer (256) and a linear head; per-step BCE(s_t, y).
As in the authors' code: the per-rollout loss is the mean over its valid steps; classes weighted 1 / frequency
(frequency (count + 1) / N), summed and divided by the number of rollouts; Adam (beta 0.9 / 0.999, eps 1e-8) plus
lambda_reg * sum of squared weights (biases excluded); 1000 epochs with batches of 512 rollouts (one batch of all
training rollouts here); lr in {1e-5, 3e-5, 1e-4, 3e-4, 1e-3} and lambda_reg in {1e-3, 1e-2, 1e-1}
(their pi0 grid), chosen per fold by validation AUROC of the max-so-far score s_bar_T = max_{tau <= T} s_tau, which is
also the episode score. Runs on the GPU when there is one.
"""

import numpy as np
import torch
from torch import nn

from monitor import data
from monitor.model import auroc
from monitor.method import padded, scored

GRID = [(lr, reg) for lr in (1e-5, 3e-5, 1e-4, 3e-4, 1e-3) for reg in (1e-3, 1e-2, 1e-1)]


class SafeMLP(nn.Module):
    def __init__(self, inputs, hidden=256):
        super().__init__()
        self.g = nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x, mask):
        return torch.cumsum(torch.sigmoid(self.g(x).squeeze(-1)) * mask, 1)


class SafeLSTM(nn.Module):
    def __init__(self, inputs, hidden=256):
        super().__init__()
        self.lstm = nn.LSTM(inputs, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, mask):
        return torch.sigmoid(self.out(self.lstm(x)[0]).squeeze(-1))


def safe_loss(kind, s, mask, y):
    """SAFE's monitor loss (aggregate_monitor_loss): per-rollout mean of the per-step losses, classes weighted by
    1 / frequency with frequency (count + 1) / N, summed over rollouts and divided by their number. y = 1 for failure."""
    m, yy = mask.float(), y[:, None]
    if kind == 'mlp':
        per = yy * -s + (1 - yy) * s
    else:
        p = s.clamp(1e-6, 1 - 1e-6)
        per = -(yy * p.log() + (1 - yy) * (1 - p).log())
    per_rollout = (per * m).sum(1) / m.sum(1)
    n = len(y)
    weight = torch.where(y > 0.5, n / (y.sum() + 1), n / ((1 - y).sum() + 1))
    return (weight * per_rollout).sum() / n


def fit_safe(kind, x, mask, y, lr, reg, args):
    """The paper's schedule: a fixed number of epochs (one full batch of all training rollouts each), no early stopping."""
    torch.manual_seed(args.seed)
    model = (SafeMLP if kind == 'mlp' else SafeLSTM)(x.shape[2], args.hidden).to(x.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    penalty = lambda: sum((p ** 2).sum() for name, p in model.named_parameters() if 'bias' not in name)
    for _ in range(args.safe_epochs):
        model.train()
        optimizer.zero_grad()
        (safe_loss(kind, model(x, mask), mask, y) + reg * penalty()).backward()
        optimizer.step()
    return model.eval()


def add_arguments(parser):
    parser.add_argument('--safe-family', default='action_expert', choices=['action_expert', 'vlm'])
    parser.add_argument('--safe-layer', type=data.layer_arg, default=-1, help="feature layer (default the last: pi0.5 "
                        "action expert's 18; an index or a relative depth like 75%%)")
    parser.add_argument('--safe-epochs', type=int, default=1000)


def run(episodes, train, val, test, folds, target, args):
    family, layer = args.safe_family, args.safe_layer
    pick = lambda i: episodes[i]['z'][family][:, data.layer_index(layer, episodes[i]['z'][family].shape[1])]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    make = lambda idx: [t.to(device) for t in padded([pick(i)[data.windows(episodes[i], 1)['end']].astype(np.float32)
                                                      for i in idx])]
    labels = lambda idx: torch.tensor([float(episodes[i]['failed']) for i in idx], device=device)
    (x, mask), (vx, vmask) = make(train), make(val)
    y, vy = labels(train), labels(val)
    peak = lambda s, m: torch.where(m, s, torch.full_like(s, -torch.inf)).max(1).values
    methods = {}
    for kind in ('mlp', 'lstm'):
        best = None
        for lr, reg in GRID:
            model = fit_safe(kind, x, mask, y, lr, reg, args)
            with torch.no_grad():
                score = auroc(peak(model(vx, vmask), vmask).cpu().numpy(), vy.cpu().numpy().astype(bool))
            if best is None or score > best[0]:
                best = (score, lr, reg, model)
        _, lr, reg, model = best
        out = {}
        for split, idx in (('val', val), ('test', test), ('target', target)):
            if len(idx):
                sx, smask = make(idx)
                with torch.no_grad():
                    s = (model(sx, smask) * smask).cpu()
                out[split] = scored(episodes, idx, s, smask.cpu(), 'topk:0.001')  # bag = max so far
        methods[f'safe_{kind}'] = dict(scores=out, pooling='topk:0.001', method=f'safe_{kind}', val_loss=float('nan'),
                                       history={}, inference_ms=float('nan'), lr=lr, reg=reg, val_auroc=best[0],
                                       feature=f'{family} layer {layer}')
        print(f'safe_{kind}: lr {lr:g}, lambda {reg:g}, val AUROC {best[0]:.3f}', flush=True)
    return methods
