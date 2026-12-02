"""STAC, the temporal action-consistency detector of Sentinel (Agia et al. 2024, "Unpacking Failure Modes of Generative
Policies: Runtime Monitoring of Consistency and Progress", CoRL 2024, arXiv 2410.04640). No failure data.

As in the paper (STAC MMD): at each decision the policy samples B action chunks of horizon h, of which k steps are
executed before the next decision. Consecutive distributions are compared on their h - k overlapping steps: the chunk
sampled at t, steps k..h-1, against the chunk sampled at t + k, steps 0..h-k-1, by the squared MMD with an RBF kernel, as the authors' `mmd_rbf_all_median`
(agiachris/sentinel): k(x, y) = exp(-gamma ||x - y||^2), gamma = 1 / (2 median of the positive squared distances),
positions and rotations without the gripper. Chunks are anchored to the state of their own decision, so both are
first made absolute ([xyz, 6D rotation] targets). The score is cumulative, eta_t = sum of the divergences so far,
and the episode score its final (= maximum) value; the paper's warning threshold is the (1 - delta) quantile, delta =
0.05, of the successes' final scores, i.e. evaluate.py's conformal peak threshold.

Samples come from replay.h5 (monitor.replay; for Diffusion Policy policies.diffusion.samples, `samples`: decisions x B x h x 7 anchored [dxyz, rotation vector,
width]). The paper uses B = 32 to 256 and h > k. Our pi0.5, OpenVLA-OFT and MolmoAct recordings have h = k = 10, so
consecutive chunks never overlap and STAC is undefined: `run` refuses. GR00T (h = 16, k = 10) overlaps; STAC also
needs a replay with B >= 32.
"""

import numpy as np

from monitor import data
from monitor.method import padded, scored
from policies.cartesian import absolute_targets, rotation_6d


def add_arguments(parser):
    parser.add_argument('--stac-min-samples', type=int, default=32, help='smallest B accepted (the paper: 32 to 256)')


def mmd(a, b):
    """Squared MMD (V-statistic) between sample sets a, b (n x d), RBF kernel with Sentinel's median gamma."""
    x = np.concatenate([a, b])
    d2 = ((x[:, None] - x[None]) ** 2).sum(-1)
    gamma = 1 / (2 * np.median(d2[d2 > 0])) if (d2 > 0).any() else 1.0
    k = np.exp(-gamma * d2)
    n = len(a)
    return float(k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean())


def absolute(samples, states):
    """Anchored chunks (decisions, B, h, 7) -> absolute [xyz, 6D rotation] targets, gripper dropped."""
    targets = np.stack([absolute_targets(state, chunk) for state, chunk in zip(states, samples)])
    return np.concatenate([targets[..., :3], rotation_6d(targets[..., 3:7])], -1)


def stac_scores(samples, executed):
    """eta at decisions 1..n-1 from samples (decisions, B, h, dims) in one frame, with `executed` steps per decision."""
    h = samples.shape[2]
    if h <= executed:
        raise ValueError(f'STAC needs overlapping chunks: horizon {h} <= executed steps {executed}')
    flat = lambda x: x.reshape(len(x), -1)
    d = [mmd(flat(samples[t, :, executed:]), flat(samples[t + 1, :, :h - executed])) for t in range(len(samples) - 1)]
    return np.cumsum(d)


def run(episodes, train, val, test, folds, target, args):
    out = {}
    for split, idx in (('val', val), ('test', test), ('target', target)):
        if not len(idx):
            continue
        values = []
        for i in idx:
            e = episodes[i]
            samples = data.sampled_chunks(e)  # the sampled chunks have the policy's horizon h; k actions run per decision
            if samples is None:
                raise ValueError(f'{e["id"]}: no sampled chunks (replay.h5 or decisions/samples)')
            if samples.shape[1] < args.stac_min_samples:
                raise ValueError(f'{e["id"]}: {samples.shape[1]} samples per decision; STAC uses B >= {args.stac_min_samples}')
            if samples.shape[2] <= e['actions'].shape[1]:
                raise ValueError(f'STAC is undefined here: {e["id"]} executes k = {e["actions"].shape[1]} of h = '
                                 f'{samples.shape[2]} planned actions per decision, so consecutive chunks do not overlap')
            values.append(stac_scores(absolute(samples, e['state']), e['actions'].shape[1]).astype(np.float32))  # window k ends at decision k+1
        s, mask = padded(values)
        out[split] = scored(episodes, idx, s, mask, 'topk:0.001')
    return dict(stac=dict(scores=out, pooling='topk:0.001', method='stac', val_loss=float('nan'), history={},
                          inference_ms=float('nan')))
