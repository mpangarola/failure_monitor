"""Metrics and plots for a finished `monitor.train` run (out-of-fold test episodes).

    uv run --locked python -m monitor.evaluate outputs/failure_wm/run
"""

import argparse
import json
from pathlib import Path

import numpy as np

from monitor.model import auprc, auroc, causal_smooth

CONTROL_HZ = 20
COLORS = {'success': '#2a78d6', 'fall': '#eb6834', 'timeout': '#1baf7a'}
STYLES = {'success': '-', 'fall': '-', 'timeout': '--'}


def kind(row):
    return 'success' if not row['failed'] else ('fall' if row.get('fall', row['onset'] is not None) else 'timeout')


def pooling_weights(values, pooling, logits=None):
    """Weights the MIL pooling puts on each window: uniform over the Top-K, the SWS softmax, or the softmax of the
    attention logits."""
    values = np.asarray(values, float)
    if pooling in ('attention', 'causal_attention', 'hybrid', 'causal_hybrid'):
        e = np.exp(np.asarray(logits, float) - np.max(logits))
        return e / e.sum()
    kind, value = pooling.split(':')
    if kind == 'topk':
        w = np.zeros(len(values))
        w[np.argsort(values)[::-1][:max(1, int(np.ceil(float(value) * len(values))))]] = 1
        return w / w.sum()
    e = np.exp((values - values.max()) / float(value))
    return e / e.sum()


def pool(values, pooling, logits=None):
    if not len(values):
        return float('nan')
    if pooling == 'causal_attention':  # the values are already attention-pooled prefixes; the last one pools them all
        return float(values[-1])
    return float(pooling_weights(values, pooling, logits) @ np.asarray(values))


def causal_attention(folds):
    """Attention-MIL methods: a window's own score counts only through its attention weight, so the online score at
    window t is the attention-pooled score of windows 1..t (the last one is the bag). Rewrites those rows' windows
    and marks the methods `causal_attention`; the attention logits stay for the localization metric."""
    for fold in folds:
        for m in fold['methods'].values():
            if m.get('pooling') != 'attention':
                continue
            m['pooling'] = 'causal_attention'
            for rows in m['scores'].values():
                for r in rows:
                    w, l = np.asarray(r['window']), np.asarray(r['logits'])
                    prefix = []
                    for t in range(len(w)):
                        a = np.exp(l[:t + 1] - l[:t + 1].max())
                        prefix.append(float(a @ w[:t + 1] / a.sum()))
                    r['window'] = prefix


def edge_pad(curve, length):
    """A score curve extended to `length` with its last value (SAFE's `extend` alignment)."""
    curve = np.asarray(curve, float)
    return np.concatenate([curve, np.full(max(0, length - len(curve)), curve[-1])])[:length]


def conformal_band(successes, alpha, seed=0):
    """Time-varying one-sided conformal band upper_k = mu_k + h s_k of FAIL-Detect (Xu et al. 2025, Eq. 2 modulation)
    as SAFE implements it (failure_prob/utils/metrics.py eval_functional_conformal, FunctionalPredictor Tfunc): the
    calibration successes, edge-padded to a common length, are shuffled and split 30 % (mean mu_k and modulation s_k)
    / 70 % (band width). s_k = max |D_j(k) - mu_k| over the first part, restricted to the rollouts whose largest
    residual is at most its (1 - alpha) conformal quantile when that quantile exists; h = the (1 - alpha) conformal
    quantile of max_k (D_j(k) - mu_k) / s_k over the second part. Returns band(m), padded the same way."""
    n = max(len(x) for x in successes)
    curves = np.array([edge_pad(x, n) for x in successes])
    np.random.default_rng(seed).shuffle(curves)
    first, second = (curves, curves) if len(curves) == 1 else np.split(curves, [int(len(curves) * 0.3)])
    mu = first.mean(0)
    residual = np.abs(first - mu)
    rank = int(np.ceil((len(first) + 1) * (1 - alpha))) - 1
    if rank >= len(first):
        s = residual.max(0) + 1e-8
    else:
        gamma = np.sort(residual.max(1))[rank]
        s = residual[residual.max(1) <= gamma].max(0) + 1e-8
    r = np.sort(((second - mu) / s).max(1))
    rank = int(np.ceil((len(r) + 1) * (1 - alpha))) - 1
    h = r[rank] if rank < len(r) else np.inf
    return lambda m: edge_pad(mu + h * s, m)


def conformal_metrics(folds, method, alpha=0.15):
    """SAFE's detection metrics with its functional conformal band, calibrated per fold on the validation successes,
    reported "by final end": calibration and test curves are edge-padded to the fold's longest one (length L), a
    rollout is flagged at its first step with s_k >= delta_k, and T-det = that step / L (1 when never flagged),
    averaged over failures. FPR, TPR and balanced accuracy (TPR + TNR) / 2."""
    flagged, tdet, labels = [], [], []
    for fold in folds:
        scores = fold['methods'][method]['scores']
        successes = [np.asarray(r['window'], float) for r in scores['val'] if not r['failed']]
        length = max(len(x) for x in successes + [r['window'] for r in scores['test']])
        band = conformal_band(successes, alpha)(length)
        for r in scores['test']:
            cross = np.flatnonzero(edge_pad(r['window'], length) >= band)
            flagged.append(len(cross) > 0)
            labels.append(r['failed'])
            if r['failed']:
                tdet.append(cross[0] / length if len(cross) else 1.0)
    flagged, labels = np.array(flagged), np.array(labels)
    fpr, tpr = flagged[~labels].mean(), flagged[labels].mean()
    return dict(alpha=alpha, fpr=float(fpr), tpr=float(tpr), balanced_accuracy=float((tpr + 1 - fpr) / 2),
                t_det=float(np.mean(tdet)))


def alarm_series(window, rule):
    """Causal statistic an alarm rule thresholds: ('m', m) the minimum of the last m window scores (so it crosses only
    after m consecutive windows above the threshold); ('cusum', kappa) the CUSUM g_t = max(0, g_{t-1} + s_t - kappa)."""
    w = np.asarray(window, float)
    kind, value = rule
    if kind == 'm':
        m = int(value)
        return np.array([w[max(0, t - m + 1):t + 1].min() if t >= m - 1 else -np.inf for t in range(len(w))])
    g, out = 0.0, []
    for v in w:
        g = max(0.0, g + v - value)
        out.append(g)
    return np.array(out)


def conformal_threshold(peaks, alpha):
    """Split-conformal threshold on calibration-success peaks: a new success's peak exceeds it with probability <= alpha."""
    r = np.sort(peaks)
    rank = int(np.ceil((len(r) + 1) * (1 - alpha))) - 1
    return r[rank] if rank < len(r) else np.inf


def alarm_metrics(folds, method, alpha=0.05, within_s=2):
    """Online alarms with a time-free conformal threshold at false-alarm level alpha, calibrated per fold on the
    validation successes. `peak`: the window scores themselves; `rule`: the persistence (m consecutive windows) or
    CUSUM rule with the highest validation TPR at its own conformal threshold (validation failures choose it, test
    episodes never). Test FPR, TPR, share of falls caught within `within_s` of the onset (early alarms count), median
    fall latency; and the same on the target task if it was scored."""
    rules = [('m', 1), ('m', 2), ('m', 3)]
    out = {}
    for name in ('peak', 'rule'):
        flagged, labels, delays, chosen, target = [], [], [], [], []
        for fold in folds:
            scores = fold['methods'][method]['scores']
            ok = [r for r in scores['val'] if not r['failed']]
            bad = [r for r in scores['val'] if r['failed']]
            candidates = rules[:1]
            if name == 'rule':
                windows = np.concatenate([r['window'] for r in ok])
                candidates = rules + [('cusum', float(np.quantile(windows, q))) for q in (.5, .75, .9)]
            best = None
            for rule in candidates:
                tau = conformal_threshold([alarm_series(r['window'], rule).max() for r in ok], alpha)
                tpr = np.mean([alarm_series(r['window'], rule).max() > tau for r in bad])
                if best is None or tpr > best[0]:
                    best = (tpr, rule, tau)
            _, rule, tau = best
            chosen.append(f'{rule[0]}:{rule[1]:.3g}')
            first = lambda r: next((t for t, v in zip(r['time'], alarm_series(r['window'], rule)) if v > tau), None)
            for r in scores['test']:
                alarm = first(r)
                flagged.append(alarm is not None)
                labels.append(r['failed'])
                if r['failed'] and r['onset'] is not None:
                    delays.append(np.inf if alarm is None else (alarm - r['onset']) / CONTROL_HZ)
            for r in scores.get('target', []):
                target.append((first(r) is not None, r['failed']))
        flagged, labels, delays = np.array(flagged), np.array(labels), np.array(delays)
        d = dict(fpr=float(flagged[~labels].mean()), tpr=float(flagged[labels].mean()),
                 caught_within=float((delays <= within_s).mean()) if len(delays) else None,
                 latency_s=float(np.median(delays[np.isfinite(delays)])) if np.isfinite(delays).any() else None,
                 rules=sorted(set(chosen)))
        if target:
            t = np.array(target)
            d.update(target_fpr=float(t[~t[:, 1], 0].mean()), target_tpr=float(t[t[:, 1], 0].mean()))
        out[name] = d
    return dict(out, alpha=alpha, within_s=within_s)


def target_metrics(folds, method, alpha, k=5, draws=200, ks=(5, 10, 20)):
    """Another task's episodes (split `target`), scored by every fold's models; means over folds. With the carry
    alarm threshold of the fold (as in method_metrics): online FPR on target successes and TPR on target failures.
    Recalibrated: the threshold is the highest online score of k random target successes; FPR on the other target
    successes (≈ 1/(k+1) by exchangeability) and TPR on the target failures; `recal_fpr`/`recal_tpr` at k, and
    `recal` at every k of `ks` smaller than the number of target successes. Also the target bag AUROC and the length
    AUROC on the same episodes, the confound to compare it with."""
    rng = np.random.default_rng(0)
    out = dict(carry_fpr=[], carry_tpr=[], recal_fpr=[], recal_tpr=[], auroc=[])
    recal = {}
    for fold in folds:
        scores = fold['methods'][method]['scores']
        rows = scores['target']
        val_ok = [r for r in scores['val'] if not r['failed']]
        threshold = max(causal_smooth(r['window'], alpha).max() for r in val_ok)
        alarms = np.array([a is not None for a in online(rows, threshold, alpha)])
        y = np.array([r['failed'] for r in rows])
        peak = np.array([causal_smooth(r['window'], alpha).max() for r in rows])
        out['carry_fpr'].append(alarms[~y].mean())
        out['carry_tpr'].append(alarms[y].mean() if y.any() else np.nan)
        out['auroc'].append(auroc([r['bag'] for r in rows], y))
        ok = np.flatnonzero(~y)
        for size in sorted({k, *ks}):
            if size >= len(ok):
                continue
            fpr, tpr = [], []
            for _ in range(draws):
                calib = rng.choice(ok, size, replace=False)
                t, rest = peak[calib].max(), np.setdiff1d(ok, calib)
                fpr.append((peak[rest] > t).mean())
                tpr.append((peak[y] > t).mean() if y.any() else np.nan)
            recal.setdefault(size, []).append((np.mean(fpr), np.mean(tpr)))
        out['recal_fpr'].append(recal[k][-1][0] if k in recal else np.nan)
        out['recal_tpr'].append(recal[k][-1][1] if k in recal else np.nan)
    rows = folds[0]['methods'][method]['scores']['target']
    return dict({key: float(np.mean(v)) for key, v in out.items()}, k=k,
                recal={str(size): dict(fpr=float(np.mean([a for a, _ in v])), tpr=float(np.mean([b for _, b in v])))
                       for size, v in recal.items()},
                successes=int(sum(not r['failed'] for r in rows)),
                failures=int(sum(r['failed'] for r in rows)),
                length_auroc=auroc([r['steps'] for r in rows], [r['failed'] for r in rows]))


def select_on_validation(folds):
    """Per fold, the SWS temperature (per method and SWS family) with the lowest validation MIL loss."""
    for fold in folds:
        groups = {}
        for name, d in fold['methods'].items():
            kind = d.get('pooling', 'topk').split(':')[0]
            if kind.startswith('sws'):
                groups.setdefault(f'{d["method"]}+{kind}(val)', []).append(d)
        for name, ds in groups.items():
            fold['methods'][name] = dict(min(ds, key=lambda d: d['val_loss']), selected=True)


def spearman(x, y):
    rank = lambda v: np.argsort(np.argsort(v)).astype(float)
    return float(np.corrcoef(rank(np.asarray(x)), rank(np.asarray(y)))[0, 1]) if len(x) > 2 else float('nan')


def online(rows, threshold, alpha):
    """First causal alarm per episode: smoothed window score above the validation-success maximum."""
    alarms = []
    for r in rows:
        s = causal_smooth(r['window'], alpha)
        hit = np.flatnonzero(s > threshold)
        alarms.append(r['time'][hit[0]] if len(hit) else None)
    return alarms


def paired_accuracy(test):
    """Fraction of same-seed (failure, success) test pairs in which the failure scores higher, both pooled over the
    windows they share (ties count half); None without pairs."""
    by_seed, wins = {}, []
    for r in test:
        by_seed.setdefault(r['seed'] if 'seed' in r else r['id'], []).append(r)
    for rows in by_seed.values():
        for f in (r for r in rows if r['failed']):
            for k in (r for r in rows if not r['failed']):
                n = min(len(f['window']), len(k['window']))
                a = pool(f['window'][:n], f['pooling'], f.get('logits', [])[:n])
                b = pool(k['window'][:n], k['pooling'], k.get('logits', [])[:n])
                wins.append(1.0 if a > b else .5 if a == b else 0.0)
    return (float(np.mean(wins)) if wins else None), len(wins)


def method_metrics(folds, method, default_pooling, prefix_steps, alpha, window_quantile=None):
    test, fold_auroc, per_fold = [], [], []
    for fold in folds:
        scores = fold['methods'][method]['scores']
        pooling = fold['methods'][method].get('pooling', default_pooling)
        val_ok = [r for r in scores['val'] if not r['failed']]
        bag_threshold = max(r['bag'] for r in val_ok)
        if window_quantile is None:
            window_threshold = max(causal_smooth(r['window'], alpha).max() for r in val_ok)
        else:
            window_threshold = np.quantile(np.concatenate([causal_smooth(r['window'], alpha) for r in val_ok]), window_quantile)
        alarms = online(scores['test'], window_threshold, alpha)
        for r, alarm in zip(scores['test'], alarms):
            prefix = [s for s, t in zip(r['window'], r['time']) if t <= prefix_steps]
            prefix_bag = pool(prefix, pooling, r.get('logits', [])[:len(prefix)])
            test.append(dict(r, bag_alarm=r['bag'] > bag_threshold, online_alarm=alarm, prefix_bag=prefix_bag,
                             pooling=pooling))
        labels = [r['failed'] for r in scores['test']]
        fold_auroc.append(auroc([r['bag'] for r in scores['test']], labels))
        per_fold.append(fold['methods'][method]['inference_ms'])
    y = np.array([r['failed'] for r in test])
    bag = np.array([r['bag'] for r in test])
    ok, fail = ~y, y
    falls = [r for r in test if r['failed'] and r['onset'] is not None]
    latency = [(r['online_alarm'] - r['onset']) / CONTROL_HZ for r in falls if r['online_alarm'] is not None]
    localization = []
    for r in falls:
        t = np.asarray(r['time'])
        w = pooling_weights(r['window'], r['pooling'], r.get('logits'))
        localization.append((w[t > r['onset']].sum(), (t > r['onset']).mean()))
    steps = np.array([r['steps'] for r in test])
    paired, n_pairs = paired_accuracy(test)
    return dict(paired_accuracy=paired, pairs=n_pairs,
        episodes=len(test), failures=int(y.sum()),
        auroc=auroc(bag, y), auprc=auprc(bag, y), failure_rate=float(y.mean()),
        auroc_fold_mean=float(np.nanmean(fold_auroc)), auroc_fold_std=float(np.nanstd(fold_auroc)),
        prefix_auroc=auroc([r['prefix_bag'] for r in test], y), prefix_steps=prefix_steps,
        episode_fpr=float(np.mean([r['bag_alarm'] for r in np.array(test)[ok]])),
        episode_tpr=float(np.mean([r['bag_alarm'] for r in np.array(test)[fail]])),
        online_fpr=float(np.mean([r['online_alarm'] is not None for r in np.array(test)[ok]])),
        online_tpr=float(np.mean([r['online_alarm'] is not None for r in np.array(test)[fail]])),
        fall_latency_s=dict(median=float(np.median(latency)) if latency else None, detected=len(latency), falls=len(falls),
                            early=int(sum(v < 0 for v in latency))),
        top_windows_after_onset=float(np.mean([a for a, _ in localization])) if localization else None,
        chance_after_onset=float(np.mean([c for _, c in localization])) if localization else None,
        spearman_score_length_success=spearman(bag[ok], steps[ok]),
        spearman_score_length_failure=spearman(bag[fail], steps[fail]),
        inference_ms=float(np.mean(per_fold)), test=test,
        best_epoch=float(np.mean([f['methods'][method].get('history', {}).get('best_epoch', np.nan) for f in folds])),
        val_loss=float(np.mean([f['methods'][method].get('val_loss', np.nan) for f in folds])),
        chosen=[f['methods'][method].get('pooling', default_pooling) for f in folds])


def rank_auroc(scores, labels):
    """AUROC from average ranks (Mann-Whitney, ties half); for large window-level sets."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if not n_pos or not n_neg:
        return float('nan')
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def bootstrap_auroc(bag, y, resamples, reference=None):
    """95 % interval of the AUROC over episode resamples; with `reference` (another method's bag scores on the same
    episodes), also the interval of the difference and the two-sided bootstrap p-value of no difference."""
    values, deltas = [], []
    for idx in resamples:
        a = auroc(bag[idx], y[idx])
        values.append(a)
        if reference is not None:
            deltas.append(a - auroc(reference[idx], y[idx]))
    out = dict(auroc_ci95=[float(np.nanpercentile(values, 2.5)), float(np.nanpercentile(values, 97.5))])
    if reference is not None:
        d = np.asarray(deltas)
        out.update(delta_vs_reference=float(auroc(bag, y) - auroc(reference, y)),
                   delta_ci95=[float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))],
                   delta_p=float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
    return out


def deployment_metrics(test, alpha, fpr_levels=(0.01, 0.05), within_s=(0.5, 1, 2, 5), lead_s=(0, 1, 2, 5)):
    """Threshold-free and fixed-FPR online metrics from the pooled test episodes. The online score of an episode up
    to time t is the running maximum of its causally smoothed window scores (an alarm fires at its first crossing)."""
    y = np.array([r['failed'] for r in test])
    smooth = [causal_smooth(r['window'], alpha) for r in test]
    peak = np.array([s.max() for s in smooth])
    ok_peak = peak[~y]
    out = {}
    # Online TPR at a fixed false-alarm rate: the lowest threshold at which at most `level` of test successes alarm.
    at_fpr = lambda level: np.sort(ok_peak)[len(ok_peak) - int(np.floor(level * len(ok_peak))) - 1]
    for level in fpr_levels:
        out[f'online_tpr_at_fpr{level:g}'] = float((peak[y] > at_fpr(level)).mean())
    threshold = at_fpr(fpr_levels[-1])
    delays, saved, crossings = [], [], []
    for r, s in zip(test, smooth):
        t = np.asarray(r['time'])
        above = s > threshold
        crossings.append(int(above[0]) + int((above[1:] & ~above[:-1]).sum()))
        alarm = t[np.argmax(above)] if above.any() else None
        if r['failed']:
            saved.append(0.0 if alarm is None else max(0.0, 1 - alarm / r['steps']))
            if r['onset'] is not None:
                delays.append(np.inf if alarm is None else (alarm - r['onset']) / CONTROL_HZ)
    delays = np.asarray(delays)
    hours = sum(r['steps'] for r in test if not r['failed']) / CONTROL_HZ / 3600
    out.update(at_fpr=fpr_levels[-1],
               detected_within_s={f'{d:g}': float((delays <= d).mean()) for d in within_s} if len(delays) else None,
               early_alarm_rate=float((delays < 0).mean()) if len(delays) else None,
               time_saved=float(np.mean(saved)),
               false_alarms_per_hour=float(sum(c for c, r in zip(crossings, test) if not r['failed']) / hours),
               crossings_per_alarmed_episode=float(np.mean([c for c in crossings if c])) if any(crossings) else 0.0)
    # Lead-time AUROC: a failure's running-max score delta s before its onset against the running max, at the same
    # time step, of every success still running then (so episode length cannot leak in).
    lead = {}
    for d in lead_s:
        wins = []
        for r, s in zip(test, smooth):
            if not r['failed'] or r['onset'] is None:
                continue
            cut = r['onset'] - d * CONTROL_HZ
            k = np.searchsorted(r['time'], cut, side='right')
            if k == 0:
                continue
            f = s[:k].max()
            for q, sq in zip(test, smooth):
                if not q['failed'] and q['time'][-1] >= cut:
                    j = np.searchsorted(q['time'], cut, side='right')
                    if j:
                        g = sq[:j].max()
                        wins.append(1.0 if f > g else .5 if f == g else 0.0)
        lead[f'{d:g}'] = float(np.mean(wins)) if wins else None
    out['lead_auroc'] = lead
    # Window-level AUROC: failure windows after the onset against success windows and pre-onset failure windows.
    scores, labels = [], []
    for r, s in zip(test, smooth):
        if r['failed'] and r['onset'] is None:
            continue
        scores.append(s)
        labels.append(np.asarray(r['time']) > r['onset'] if r['failed'] else np.zeros(len(s), bool))
    out['window_auroc'] = rank_auroc(np.concatenate(scores), np.concatenate(labels))
    # Per failure type, and within length strata (quintiles of episode length) against the length confound.
    bag = np.array([r['bag'] for r in test])
    kinds = np.array([kind(r) for r in test])
    for k in ('fall', 'timeout'):
        keep = (kinds == k) | ~y
        out[f'auroc_{k}'] = auroc(bag[keep], y[keep]) if (kinds == k).any() else None
    steps = np.array([r['steps'] for r in test])
    strata = np.searchsorted(np.quantile(steps, [.2, .4, .6, .8]), steps, side='right')
    wins = [(bag[i] > bag[j]) + .5 * (bag[i] == bag[j]) for b in range(5)
            for i in np.flatnonzero(y & (strata == b)) for j in np.flatnonzero(~y & (strata == b))]
    out['length_stratified_auroc'] = float(np.mean(wins)) if wins else None
    # Calibration of the bag score as a failure probability (heads use class-balanced losses, so a prior of 0.5).
    edges = np.linspace(0, 1, 11)
    bins = np.clip(np.digitize(bag, edges) - 1, 0, 9)
    out.update(brier=float(np.mean((bag - y) ** 2)),
               ece=float(sum(abs(bag[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean()
                             for b in range(10) if (bins == b).any())))
    return out


def world_model_summary(folds):
    out = {}
    for key in ('val_success', 'test_success', 'test_failure'):
        rows = [f['world_model'][key] for f in folds if f['world_model'][key]]
        out[key] = {m: float(np.mean([r[m] for r in rows])) for m in ('mse', 'copy_mse', 'cosine', 'delta_cosine')}
    return out


def plot(config, metrics, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    methods = list(metrics)
    fig, axes = plt.subplots(len(methods), 1, figsize=(10, 2.6 * len(methods)), sharex=True, squeeze=False)
    for ax, method in zip(axes[:, 0], methods):
        m = metrics[method]
        for r in m['test']:
            k = kind(r)
            ax.plot(np.asarray(r['time']) / CONTROL_HZ, r['window'], STYLES[k], color=COLORS[k], lw=1.5, alpha=.8)
            if r['onset'] is not None:
                ax.plot(r['onset'] / CONTROL_HZ, 1.02, 'v', color=COLORS['fall'], ms=8, clip_on=False)
        ax.set_title(f'{method}: AUROC {m["auroc"]:.2f}, AUPRC {m["auprc"]:.2f}, prefix AUROC {m["prefix_auroc"]:.2f}',
                     loc='left', fontsize=10)
        ax.set_ylim(0, 1)
        ax.set_ylabel('window failure score')
        ax.grid(alpha=.25, lw=.5)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    handles = [plt.Line2D([], [], color=COLORS[k], ls=STYLES[k], lw=2, label=label) for k, label in
               (('success', 'success'), ('fall', 'failure: cube fell (▼ onset)'), ('timeout', 'failure: no fall, not finished'))]
    axes[0, 0].legend(handles=handles, loc='upper left', bbox_to_anchor=(0, 1.45), ncol=3, frameon=False, fontsize=9)
    axes[-1, 0].set_xlabel('time (s); a score is available at the end of its window')
    fig.suptitle(f'carry_stack_to_shelf, {config}: out-of-fold test rollouts', x=.01, ha='left', y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path)
    parser.add_argument('--alpha', type=float, default=1.0, help='causal EMA weight for online scores (1 = none)')
    parser.add_argument('--prefix-steps', type=int, help='windows ending by this control step (default: shortest episode)')
    parser.add_argument('--window-quantile', type=float, help='online alarm threshold: this quantile of all validation-'
                        'success windows (default: their maximum)')
    parser.add_argument('--bootstrap', type=int, default=1000, help='episode resamples for AUROC intervals')
    parser.add_argument('--reference', default='activation', help='method the AUROC differences are measured against')
    parser.add_argument('--suffix', default='', help='suffix of the written metrics/summary files')
    args = parser.parse_args()
    results = json.loads((args.run / 'results.json').read_text())
    protocol = json.loads((args.run / 'protocol.json').read_text())
    summary, lines = {}, []
    for config, folds in results.items():
        for fold in folds:  # annotation-excluded episodes (kept for --label-only training) are not evaluated
            for m in fold['methods'].values():
                m['scores']['test'] = [r for r in m['scores']['test'] if not r.get('excluded')]
        rows = [r for f in folds for r in f['methods'][next(iter(f['methods']))]['scores']['test']]
        prefix = args.prefix_steps or min(r['steps'] for r in rows)
        select_on_validation(folds)
        causal_attention(folds)
        default = f'topk:{protocol["top_k"]:g}'
        metrics = {m: method_metrics(folds, m, default, prefix, args.alpha, args.window_quantile)
                   for m in folds[0]['methods']}
        y_test = np.array([r['failed'] for r in metrics[next(iter(metrics))]['test']])
        rng = np.random.default_rng(0)
        resamples = [rng.integers(0, len(y_test), len(y_test)) for _ in range(args.bootstrap)]
        reference = metrics.get(args.reference)
        for m, d in metrics.items():
            if [r['id'] for r in d['test']] != [r['id'] for r in metrics[next(iter(metrics))]['test']]:
                raise ValueError(f'{m}: test episodes differ between methods')
            bag = np.array([r['bag'] for r in d['test']])
            ref = None if reference is None or m == args.reference else np.array([r['bag'] for r in reference['test']])
            d.update(**bootstrap_auroc(bag, y_test, resamples, ref), **deployment_metrics(d["test"], args.alpha),
                     conformal={f'{a:g}': conformal_metrics(folds, m, a) for a in (0.05, 0.15)},
                     alarms=alarm_metrics(folds, m))
        plot(config, {m: d for m, d in metrics.items() if '+' not in m or m.endswith('(val)')}, args.run / f'scores_{config}.png')
        y = [r['failed'] for r in rows]
        summary[config] = dict(world_model=world_model_summary(folds),
                               confounds=dict(length_auroc=auroc([r['steps'] for r in rows], y),
                                              low_friction_auroc=auroc([-r['friction'] for r in rows], y)
                                              if all(r['friction'] is not None for r in rows) else float('nan')),
                               methods={m: {k: v for k, v in d.items() if k != 'test'} for m, d in metrics.items()})
        wm = summary[config]['world_model']
        lines += [f'## {config}', '',
                  f'World model (normalized units, mean over folds): test-success MSE {wm["test_success"]["mse"]:.3f} '
                  f'vs copy {wm["test_success"]["copy_mse"]:.3f}, cosine {wm["test_success"]["cosine"]:.3f}, change cosine '
                  f'{wm["test_success"]["delta_cosine"]:.3f}; test-failure MSE {wm["test_failure"]["mse"]:.3f}.', '',
                  f'Confounds on the same episodes: length AUROC {summary[config]["confounds"]["length_auroc"]:.2f}, '
                  f'low-friction AUROC {summary[config]["confounds"]["low_friction_auroc"]:.2f}. Prefix = windows ending by step {prefix}.', '',
                  '| method | AUROC | fold AUROC | AUPRC | prefix AUROC | episode FPR / TPR | online FPR / TPR | onset latency s | pooling weight after onset (chance) | paired acc. (pairs) | ms |',
                  '|---|---|---|---|---|---|---|---|---|---|---|']
        for m, d in summary[config]['methods'].items():
            lat = d['fall_latency_s']
            after = ('—' if d['top_windows_after_onset'] is None else
                     f'{d["top_windows_after_onset"]:.2f} ({d["chance_after_onset"]:.2f})')
            lines.append(f'| {m} | {d["auroc"]:.2f} | {d["auroc_fold_mean"]:.2f} ± {d["auroc_fold_std"]:.2f} | {d["auprc"]:.2f} '
                         f'| {d["prefix_auroc"]:.2f} | {d["episode_fpr"]:.2f} / {d["episode_tpr"]:.2f} '
                         f'| {d["online_fpr"]:.2f} / {d["online_tpr"]:.2f} '
                         f'| {lat["median"] if lat["median"] is None else round(lat["median"], 1)} ({lat["detected"]}/{lat["falls"]}) '
                         f'| {after} | {"—" if d["paired_accuracy"] is None else format(d["paired_accuracy"], ".2f")} ({d["pairs"]}) '
                         f'| {d["inference_ms"]:.2f} |')
        lines += ['', f'Deployment metrics (online score = running max; fixed-FPR thresholds on test successes; '
                  f'differences vs `{args.reference}`, paired bootstrap):', '',
                  '| method | AUROC [95 % CI] | Δ vs ref [CI] p | TPR@1 % / 5 % FPR | caught ≤0.5/1/2/5 s (5 % FPR) | early | '
                  'time saved | FA/h | lead AUROC 0/1/2/5 s | window AUROC | fall / timeout AUROC | length-strat. | Brier / ECE |',
                  '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        f2 = lambda v: '—' if v is None else f'{v:.2f}'
        for m, d in summary[config]['methods'].items():
            delta = (f'{d["delta_vs_reference"]:+.3f} [{d["delta_ci95"][0]:+.3f}, {d["delta_ci95"][1]:+.3f}] {d["delta_p"]:.2f}'
                     if 'delta_vs_reference' in d else '—')
            within = '—' if d['detected_within_s'] is None else '/'.join(f2(v) for v in d['detected_within_s'].values())
            lines.append(f'| {m} | {d["auroc"]:.3f} [{d["auroc_ci95"][0]:.3f}, {d["auroc_ci95"][1]:.3f}] | {delta} '
                         f'| {f2(d["online_tpr_at_fpr0.01"])} / {f2(d["online_tpr_at_fpr0.05"])} | {within} '
                         f'| {f2(d["early_alarm_rate"])} | {f2(d["time_saved"])} | {d["false_alarms_per_hour"]:.1f} '
                         f'| {"/".join(f2(v) for v in d["lead_auroc"].values())} | {f2(d["window_auroc"])} '
                         f'| {f2(d["auroc_fall"])} / {f2(d["auroc_timeout"])} | {f2(d["length_stratified_auroc"])} '
                         f'| {d["brier"]:.3f} / {d["ece"]:.3f} |')
        lines += ['', 'Time-varying conformal band of FAIL-Detect / SAFE on validation successes (α = 0.05 as in FAIL-Detect, '
                  '0.15 as in SAFE; T-det = first alarm as a fraction of the rollout, 1 if none):', '',
                  '| method | α = 0.05: FPR / TPR / bal. acc. / T-det | α = 0.15: FPR / TPR / bal. acc. / T-det |', '|---|---|---|']
        band = lambda c: f'{c["fpr"]:.2f} / {c["tpr"]:.2f} / {c["balanced_accuracy"]:.3f} / {c["t_det"]:.2f}'
        for m, d in summary[config]['methods'].items():
            lines.append(f'| {m} | {band(d["conformal"]["0.05"])} | {band(d["conformal"]["0.15"])} |')
        lines += ['', 'Alarm rules (time-free conformal threshold at 5 % false alarms on validation-success peaks; `rule` = the '
                  'persistence / CUSUM rule chosen on validation failures; FPR / TPR / caught ≤2 s / median latency s; '
                  'target task FPR / TPR when scored):', '',
                  '| method | max validation success (old) | conformal 5 %, window score | conformal 5 %, best rule | rules chosen |',
                  '|---|---|---|---|---|']
        cell = lambda a: (f'{a["fpr"]:.2f} / {a["tpr"]:.2f} / {f2(a["caught_within"])} / {f2(a["latency_s"])}'
                          + (f' (target {a["target_fpr"]:.2f} / {a["target_tpr"]:.2f})' if 'target_fpr' in a else ''))
        for m, d in summary[config]['methods'].items():
            a = d['alarms']
            lines.append(f'| {m} | {d["online_fpr"]:.2f} / {d["online_tpr"]:.2f} | {cell(a["peak"])} | {cell(a["rule"])} '
                         f'| {", ".join(a["rule"]["rules"])} |')
        transfer = {m: target_metrics(folds, m, args.alpha) for m in folds[0]['methods']
                    if 'target' in folds[0]['methods'][m]['scores']}
        if transfer:
            summary[config]['target'] = transfer
            t = next(iter(transfer.values()))
            lines += ['', f'Target task ({t["successes"]} successes, {t["failures"]} failures; means over the fold models; '
                      f'length AUROC {t["length_auroc"]:.2f}):', '',
                      '| method | carry threshold: FPR / TPR | recalibrated on k successes: FPR / TPR (k) | target AUROC |',
                      '|---|---|---|---|']
            for m, d in transfer.items():
                lines.append(f'| {m} | {d["carry_fpr"]:.2f} / {f2(d["carry_tpr"])} | {d["recal_fpr"]:.2f} / '
                             f'{f2(d["recal_tpr"])} ({d["k"]}) | {f2(d["auroc"])} |')
        lines.append('')
    (args.run / f'metrics{args.suffix}.json').write_text(json.dumps(summary, indent=2))
    (args.run / f'summary{args.suffix}.md').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
