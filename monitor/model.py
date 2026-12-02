"""Residual latent world model, MIL failure head, Top-K mean pooling, and episode metrics."""

import numpy as np
import torch
from torch import nn

METHODS = ('activation', 'world_model')


def mlp(inputs, outputs, hidden=256):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, outputs))


class WorldModel(nn.Module):
    """z_hat_{t+H} = z_t + f([z_t, a_{t:t+H-1}])."""

    def __init__(self, z_dim, action_dim, hidden=256):
        super().__init__()
        self.f = mlp(z_dim + action_dim, z_dim, hidden)

    def forward(self, z, actions):
        return z + self.f(torch.cat([z, actions], dim=-1))


def head_inputs(method, z, z_future, z_hat=None):
    """Activation: z_{t+H}; world model: [z_t, z_hat_{t+H}, z_{t+H} - z_hat_{t+H}]; wm_residual: the world-model
    residual z_{t+H} - z_hat_{t+H} alone."""
    if method == 'activation':
        return z_future
    if method == 'world_model':
        return torch.cat([z, z_hat, z_future - z_hat], dim=-1)
    if method == 'wm_residual':
        return z_future - z_hat
    raise ValueError(method)


def input_dim(method, z_dim):
    return {'activation': 1, 'world_model': 3, 'wm_residual': 1}[method] * z_dim


class FailureHead(nn.Module):
    """Window failure probability s_t = sigmoid(h([...]))."""

    def __init__(self, inputs, hidden=256):
        super().__init__()
        self.h = mlp(inputs, 1, hidden)

    def forward(self, x):
        return torch.sigmoid(self.h(x).squeeze(-1))


class AttentionHead(nn.Module):
    """Gated attention MIL (Ilse et al. 2018) over the window scores: s_t = sigmoid(h(x_t)) as in FailureHead, and the
    bag score sum_t a_t s_t with a = softmax over valid windows of w^T (tanh(V x_t) * sigmoid(U x_t))."""

    def __init__(self, inputs, hidden=256, attention=128):
        super().__init__()
        self.h = mlp(inputs, 1, hidden)
        self.v, self.u, self.w = nn.Linear(inputs, attention), nn.Linear(inputs, attention), nn.Linear(attention, 1)

    def forward(self, x):
        return torch.sigmoid(self.h(x).squeeze(-1))

    def logits(self, x):
        return self.w(torch.tanh(self.v(x)) * torch.sigmoid(self.u(x))).squeeze(-1)

    def bag(self, x, mask):
        return attention_pool(self(x), mask, self.logits(x))


class SADHead(nn.Module):
    """Deep SAD (Ruff et al. 2020) as an attention-MIL head: a window's score is the squared distance of its embedding
    from a fixed centre c, d_t = ||phi(x_t) - c||^2 (phi without biases and c fixed at the mean of the initial training
    success embeddings, as Deep SVDD, so phi cannot collapse onto c); the bag pools d with gated attention as
    AttentionHead. Trained by sad_loss: success windows pulled to c, failure bags pushed away."""

    def __init__(self, inputs, hidden=256, dim=32, attention=128, spectral=False):
        super().__init__()
        if spectral:  # distance-preserving phi (SNGP / DUE): spectral-normalized projection + residual blocks
            sn = nn.utils.parametrizations.spectral_norm
            self.f = None
            self.p = sn(nn.Linear(inputs, hidden, bias=False))
            self.r = nn.ModuleList(sn(nn.Linear(hidden, hidden, bias=False)) for _ in range(2))
            self.o = sn(nn.Linear(hidden, dim, bias=False))
        else:
            self.f = nn.Sequential(nn.Linear(inputs, hidden, bias=False), nn.ReLU(), nn.Linear(hidden, hidden, bias=False),
                                   nn.ReLU(), nn.Linear(hidden, dim, bias=False))
        self.v, self.u, self.w = nn.Linear(inputs, attention), nn.Linear(inputs, attention), nn.Linear(attention, 1)
        self.register_buffer('c', torch.zeros(dim))

    def embed(self, x):
        if self.f is not None:
            return self.f(x)
        h = self.p(x)
        for layer in self.r:
            h = h + torch.relu(layer(h))  # each block is a near-isometry: inputs far apart stay far apart
        return self.o(h)

    def set_center(self, x, mask, eps=0.1):
        with torch.no_grad():
            c = self.embed(x)[mask].mean(0)
            c[(c.abs() < eps) & (c < 0)], c[(c.abs() < eps) & (c >= 0)] = -eps, eps  # Deep SVDD: no centre near 0
            self.c.copy_(c)

    def forward(self, x):
        return ((self.embed(x) - self.c) ** 2).sum(-1)

    def logits(self, x):
        return self.w(torch.tanh(self.v(x)) * torch.sigmoid(self.u(x))).squeeze(-1)

    def bag(self, x, mask):
        return attention_pool(self(x), mask, self.logits(x))


def sad_loss(model, x, mask, y, eps=1e-6, topk=0.2, eta=1.0):
    """Deep SAD with episode labels only: every window of a success is pulled to the centre (mean distance); a failure
    is pushed by the inverse of its attention bag and of its Top-20 % windows (only the windows that show the failure
    move, MIL; topk=0: the attention bag alone), weighted by eta against the pull (1: equally)."""
    d = model(x)
    ok, bad = y == 0, y == 1
    pull = (d * mask)[ok].sum() / mask[ok].sum().clamp_min(1)
    bag = attention_pool(d, mask, model.logits(x))
    push = (1 / (bag[bad] + eps)).mean() if bad.any() else d.sum() * 0
    if topk and bad.any():
        push = push + (1 / (top_k_mean(d, mask, topk)[bad] + eps)).mean()
    return pull + eta * push


class LayerRouter(nn.Module):
    """Mixes per-layer window features x (..., layers, dim) into one (..., dim) = sum_l g_l x_l before a MIL head.
    Online router: g = softmax_l(r(x_l) + b_l), recomputed for each window from that window's features only (causal).
    Static: g = softmax(b), one learned layer weighting for every window (ELMo-style scalar mix)."""

    def __init__(self, layers, inputs, base, static=False, hidden=64):
        super().__init__()
        self.base, self.static = base, static
        self.b = nn.Parameter(torch.zeros(layers))
        self.r = None if static else nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def gates(self, x):
        logits = self.b if self.static else self.r(x).squeeze(-1) + self.b
        return torch.softmax(logits.expand(x.shape[:-1]), dim=-1)

    def mix(self, x):
        return (self.gates(x)[..., None] * x).sum(-2)

    def forward(self, x):
        return self.base(self.mix(x))

    def logits(self, x):
        return self.base.logits(self.mix(x))

    def bag(self, x, mask):
        return self.base.bag(self.mix(x), mask)


def attention_pool(scores, mask, logits):
    a = torch.softmax(torch.where(mask, logits, torch.full_like(logits, -torch.inf)), dim=1)
    return (a * torch.where(mask, scores, torch.zeros_like(scores))).sum(1)


def causal_attention_pool(scores, mask, logits):
    """The live alarm's episode score: the highest attention bag over the windows seen so far,
    max_t sum_{tau <= t} a_tau s_tau / sum_{tau <= t} a_tau with a = exp(logits) (masked windows ignored)."""
    l = torch.where(mask, logits, torch.full_like(logits, -torch.inf))
    a = torch.exp(l - l.max(1, keepdim=True).values)  # stable; the ratio is unchanged by the shift
    num, den = torch.cumsum(a * torch.where(mask, scores, torch.zeros_like(scores)), 1), torch.cumsum(a, 1)
    prefix = torch.where(mask & (den > 0), num / den.clamp_min(1e-12), torch.full_like(num, -torch.inf))
    return prefix.max(1).values


def top_k_mean(scores, mask, fraction=0.2):
    """Mean of the ceil(fraction * n) largest valid scores per episode; scores, mask: (episodes, max windows)."""
    count = mask.sum(1)
    k = torch.clamp(torch.ceil(fraction * count), min=1)
    ranked = torch.where(mask, scores, torch.full_like(scores, -torch.inf)).sort(dim=1, descending=True).values
    keep = torch.arange(scores.shape[1], device=scores.device)[None] < k[:, None]
    return torch.where(keep, ranked, torch.zeros_like(ranked)).sum(1) / k


def sws_weights(scores, mask, alpha):
    """Softmax-Weighted-Sum weights w_t = softmax(p_t / alpha) over valid windows (LCA, Jia et al. 2026)."""
    return torch.softmax(torch.where(mask, scores / alpha, torch.full_like(scores, -torch.inf)), dim=1)


def sws_pool(scores, mask, alpha=1.0, stop_gradient=False):
    """S = sum_t w_t p_t. alpha -> 0 gives max pooling, alpha -> inf the mean. With stop_gradient the weights are
    constants in the backward pass (LCA's training trick); the forward value is unchanged."""
    w = sws_weights(scores, mask, alpha)
    if stop_gradient:
        w = w.detach()
    return (w * torch.where(mask, scores, torch.zeros_like(scores))).sum(1)


def parse_pooling(spec):
    """'topk:0.2' | 'sws:0.5' | 'sws_sg:0.5' -> callable (scores, mask) -> bag score. 'attention' pools with the
    head's own attention (AttentionHead.bag), so it has no callable here."""
    kind, value = spec.split(':')
    value = float(value)
    if kind == 'topk':
        return lambda s, m: top_k_mean(s, m, value)
    if kind in ('sws', 'sws_sg'):
        return lambda s, m: sws_pool(s, m, value, stop_gradient=kind == 'sws_sg')
    raise ValueError(spec)


def mil_loss(bag_scores, labels, weights):
    """Class-balanced BCE between the Top-K bag score and the episode outcome (1 = failure)."""
    p = bag_scores.clamp(1e-6, 1 - 1e-6)
    return -(weights * (labels * p.log() + (1 - labels) * (1 - p).log())).sum() / weights.sum()


def auroc(scores, labels):
    """Probability a failure scores above a success, ties counted half (Mann-Whitney)."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    pos, neg = scores[labels], scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    greater = (pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()
    return float(greater / (len(pos) * len(neg)))


def auprc(scores, labels):
    """Average precision: mean precision at each failure's rank (descending scores, ties broken pessimistically)."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    if not labels.any():
        return float('nan')
    order = np.lexsort((labels, -scores))
    hits = labels[order]
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float(precision[hits].mean())


def causal_smooth(scores, alpha=1.0):
    """Exponential moving average using only past windows; alpha = 1 returns the raw scores."""
    out, value = np.empty(len(scores)), None
    for i, s in enumerate(scores):
        value = s if value is None else alpha * s + (1 - alpha) * value
        out[i] = value
    return out
