"""Seed ensemble: runs that differ only in --seed (same episodes and folds) -> one run for evaluate.py whose window and
bag scores are the mean over the seeds. Attention-MIL methods are first turned into their causal online scores
(evaluate.causal_attention), so the averaged windows stay the online score and the averaged bag their last value.

    uv run --locked python -m monitor.ensemble outputs/failure_wm/ablations_label_only/final_attention_seed* \
        --out outputs/failure_wm/ablations_label_only/final_attention_ensemble
"""

import argparse
import json
from pathlib import Path

import numpy as np

from monitor.evaluate import causal_attention


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    results = [json.loads((run / 'results.json').read_text()) for run in args.runs]
    for r in results:
        for folds in r.values():
            causal_attention(folds)
    out = {}
    for config, folds in results[0].items():
        out[config] = []
        for f, fold in enumerate(folds):
            methods = {}
            for name, m in fold['methods'].items():
                members = [r[config][f]['methods'][name] for r in results]
                scores = {}
                for split, rows in m['scores'].items():
                    scores[split] = []
                    for j, row in enumerate(rows):
                        group = [mm['scores'][split][j] for mm in members]
                        if any(g['id'] != row['id'] or g['time'] != row['time'] for g in group):
                            raise ValueError(f'{name}: the seed runs score different episodes or windows')
                        mean = dict(row, window=np.mean([g['window'] for g in group], 0).tolist(),
                                    bag=float(np.mean([g['bag'] for g in group])), weights=None)
                        if 'logits' in row:
                            mean['logits'] = np.mean([g['logits'] for g in group], 0).tolist()
                        scores[split].append(mean)
                methods[name] = dict(m, scores=scores, seeds=len(members))
            out[config].append(dict(fold, methods=methods))
    args.out.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((args.runs[0] / 'protocol.json').read_text())
    (args.out / 'protocol.json').write_text(json.dumps(dict(protocol, ensemble=[str(r) for r in args.runs])))
    (args.out / 'results.json').write_text(json.dumps(out))
    print(f'saved {args.out}: mean of {len(args.runs)} runs')


if __name__ == '__main__':
    main()
