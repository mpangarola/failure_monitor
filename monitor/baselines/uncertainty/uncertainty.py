"""SAFE's uncertainty-quantification baselines (Gu et al. 2025, arXiv 2506.09937, Sec. 5.2 and App. B.3; token
metrics as failure_prob/data/openvla.py). No training; per decision, on what the policy server returned:

- sample consistency, from K sampled chunks A_t^k (`decisions/samples`, anchored [dxyz, rotation vector, width] of the
  same observation; diffusion / flow policies, e.g. `make serve-groot ARGS="--hidden --samples 10"`):
  `total_var` = trace(cov(A_t)) over the flattened chunks, and the same for the translation (`trans_var`), rotation
  (`rot_var`) and gripper (`gripper_var`) components; `cluster_entropy` = entropy of the labels of agglomerative
  clustering with ward linkage at distance threshold delta (grid);
- token uncertainty, from the generated action tokens (`decisions/token_uncertainty`: probability of each token and
  its distribution's entropy; autoregressive policies, MolmoAct): `max_token_prob` = max_i -log p_i,
  `avg_token_prob` = mean_i -log p_i, `max_token_entropy`, `avg_token_entropy`.
As SAFE: each score optionally summed over time (cumsum on / off) and delta, chosen per fold by validation AUROC; the
episode score is the maximum so far. Policies without samples or tokens (OpenVLA-OFT regresses its actions) have none.
"""

import numpy as np

from monitor import data
from monitor.model import auroc
from monitor.method import padded, scored

DELTAS = (0.01, 0.05, 0.1, 0.5, 1.0, 5.0)


def add_arguments(parser):
    pass


def trace_cov(x):
    """trace(cov) of K samples x (K, d)."""
    return float(np.var(x, axis=0, ddof=1).sum()) if len(x) > 1 else 0.0


def cluster_entropy(x, delta):
    from sklearn.cluster import AgglomerativeClustering

    labels = AgglomerativeClustering(n_clusters=None, distance_threshold=delta, linkage='ward').fit_predict(x)
    q = np.bincount(labels) / len(labels)
    return float(-(q * np.log(q)).sum())


def sample_scores(samples):
    """samples (K, H, 7) -> SAFE's sample-consistency scores of one decision (cluster entropy per delta)."""
    flat = lambda part: samples[..., part].reshape(len(samples), -1)
    out = dict(total_var=trace_cov(flat(slice(None))), trans_var=trace_cov(flat(slice(0, 3))),
               rot_var=trace_cov(flat(slice(3, 6))), gripper_var=trace_cov(flat(slice(6, 7))))
    out.update({f'cluster_entropy:{d:g}': cluster_entropy(flat(slice(None)), d) for d in DELTAS})
    return out


def token_scores(tokens):
    """tokens (n, 2) [probability, entropy] -> SAFE's token-uncertainty scores of one decision (NaN rows: tokens a
    short chunk did not generate, ignored)."""
    tokens = tokens[~np.isnan(tokens).any(1)]
    nll = -np.log(np.clip(tokens[:, 0], 1e-12, 1))
    return dict(max_token_prob=float(nll.max()), avg_token_prob=float(nll.mean()),
                max_token_entropy=float(tokens[:, 1].max()), avg_token_entropy=float(tokens[:, 1].mean()))


def run(episodes, train, val, test, folds, target, args):
    everyone = (*val, *test, *target)
    per_decision = {}  # episode -> list of score dicts at the window ends
    for i in everyone:
        e, ends = episodes[i], data.windows(episodes[i], 1)['end']
        rows = [{} for _ in ends]
        samples = data.sampled_chunks(e)
        if samples is not None:
            for row, k in zip(rows, ends):
                row.update(sample_scores(samples[k]))
        if 'token_uncertainty' in e:
            for row, k in zip(rows, ends):
                row.update(token_scores(e['token_uncertainty'][k]))
        per_decision[i] = rows
    names = sorted(set.intersection(*(set(per_decision[i][0]) for i in everyone)))
    if not names:
        raise ValueError('no sampled chunks or token probabilities recorded (decisions/samples, decisions/token_uncertainty)')
    labels = np.array([episodes[i]['failed'] for i in val])
    curve = lambda i, name, cumsum: (np.cumsum if cumsum else np.asarray)([r[name] for r in per_decision[i]])
    methods = {}
    for method in sorted({name.split(':')[0] for name in names}):
        options = [(name, cumsum) for name in names if name.split(':')[0] == method for cumsum in (False, True)]
        name, cumsum = max(options, key=lambda o: auroc(np.array([curve(i, *o).max() for i in val]), labels))
        out = {}
        for split, idx in (('val', val), ('test', test), ('target', target)):
            if len(idx):
                s, mask = padded([curve(i, name, cumsum).astype(np.float32) for i in idx])
                out[split] = scored(episodes, idx, s, mask, 'topk:0.001')  # bag = max so far
        methods[method] = dict(scores=out, pooling='topk:0.001', method=method, val_loss=float('nan'), history={},
                               inference_ms=float('nan'), setting=dict(score=name, cumsum=cumsum))
        print(f'{method}: {name}, cumsum {cumsum}', flush=True)
    return methods
