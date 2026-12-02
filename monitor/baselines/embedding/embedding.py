"""Embedding-distance baselines as SAFE (Gu et al. 2025, arXiv 2506.09937) compares them, following its code
(vla-safe/SAFE, failure_prob/model/embed.py and the pi0 sweep scripts): the same raw features as SAFE (`--ood-family`
/ `--ood-layer`, default the action expert's last layer) at each window end; the score of a step is its distance to
the training successes minus its distance to the training failures (use_success_only False, as in their sweeps),
optionally summed over time (cumsum); the episode score is the maximum so far.
- `mahalanobis`: sqrt((e - mu)^T (Sigma + 1e-4 I)^+ (e - mu)) to each class (Lee et al. 2018);
- `knn_cosine`, `knn_euclid`: mean distance to the k nearest windows of each class, k in {1, 5, 10} (Sun et al. 2022);
- `pca_kmeans`: Euclidean distance to the nearest of each class's KMeans centroids in its own PCA space, dim in
  {32, 64, 128}, clusters in {16, 32, 64} (Liu et al. 2024).
Each family picks its setting (and cumsum on / off) by validation AUROC of the episode score, as SAFE selects on its
evaluation split. RND and logpZO are FAIL-Detect's (monitor/baselines/fail_detect).
"""

import numpy as np
import torch

from monitor import data
from monitor.model import auroc
from monitor.method import padded, scored


def add_arguments(parser):
    parser.add_argument('--ood-family', default='action_expert', choices=['action_expert', 'vlm'])
    parser.add_argument('--ood-layer', type=data.layer_arg, default=-1, help="default the last layer (SAFE's feature)")


def knn(x, bank, k, metric):
    """Mean distance of each row of x to its k nearest rows of bank."""
    x, bank = torch.from_numpy(x).float(), torch.from_numpy(bank).float()
    if metric == 'cosine':
        d = 1 - torch.nn.functional.normalize(x, dim=1) @ torch.nn.functional.normalize(bank, dim=1).T
    else:
        d = torch.cdist(x, bank)
    return d.topk(min(k, len(bank)), dim=1, largest=False).values.mean(1).numpy()


def mahalanobis(bank):
    mu = bank.mean(0)
    precision = np.linalg.pinv(np.cov(bank, rowvar=False) + 1e-4 * np.eye(bank.shape[1]))
    return lambda x: np.sqrt(np.maximum(np.einsum('ij,jk,ik->i', x - mu, precision, x - mu), 0))


def pca_kmeans(bank, dim, clusters, seed):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    pca = PCA(n_components=min(dim, *bank.shape)).fit(bank)
    centers = KMeans(n_clusters=min(clusters, len(bank)), random_state=seed).fit(pca.transform(bank)).cluster_centers_
    return lambda x: knn(pca.transform(x), centers, 1, 'euclid')


def run(episodes, train, val, test, folds, target, args):
    family, layer = args.ood_family, args.ood_layer
    feats = lambda i: episodes[i]['z'][family][:, data.layer_index(layer, episodes[i]['z'][family].shape[1])][
        data.windows(episodes[i], 1)['end']].astype(np.float64)
    succ = np.concatenate([feats(i) for i in train if not episodes[i]['failed']])
    fail = np.concatenate([feats(i) for i in train if episodes[i]['failed']])
    settings = dict(mahalanobis=[dict()], knn_cosine=[dict(k=k) for k in (1, 5, 10)],
                    knn_euclid=[dict(k=k) for k in (1, 5, 10)],
                    pca_kmeans=[dict(dim=d, clusters=c) for d in (32, 64, 128) for c in (16, 32, 64)])

    def distance(name, setting):
        if name == 'mahalanobis':
            to_succ, to_fail = mahalanobis(succ), mahalanobis(fail)
        elif name == 'pca_kmeans':
            to_succ, to_fail = (pca_kmeans(bank, setting['dim'], setting['clusters'], args.seed) for bank in (succ, fail))
        else:
            metric = name.split('_')[1]
            to_succ, to_fail = (lambda x, b=bank: knn(x, b, setting['k'], metric) for bank in (succ, fail))
        return lambda x: to_succ(x) - to_fail(x)

    def curves(score, idx, cumsum):
        values = [score(feats(i)) for i in idx]
        return [np.cumsum(v) if cumsum else v for v in values]

    methods = {}
    for name, options in settings.items():
        best = None
        for setting in options:
            score = distance(name, setting)
            for cumsum in (False, True):
                val_curves = curves(score, val, cumsum)
                value = auroc(np.array([np.max(c) for c in val_curves]), np.array([episodes[i]['failed'] for i in val]))
                if best is None or value > best[0]:
                    best = (value, setting, cumsum, score)
        value, setting, cumsum, score = best
        out = {}
        for split, idx in (('val', val), ('test', test), ('target', target)):
            if len(idx):
                s, mask = padded([c.astype(np.float32) for c in curves(score, idx, cumsum)])
                out[split] = scored(episodes, idx, s, mask, 'topk:0.001')  # bag = max so far
        methods[name] = dict(scores=out, pooling='topk:0.001', method=name, val_loss=float('nan'), history={},
                             inference_ms=float('nan'), feature=f'{family} layer {layer}', val_auroc=float(value),
                             setting=dict(setting, cumsum=cumsum))
        print(f'{name}: {setting}, cumsum {cumsum}, val AUROC {value:.3f}', flush=True)
    return methods
