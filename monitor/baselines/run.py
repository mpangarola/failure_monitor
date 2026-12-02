"""Paper baselines on the same episodes, folds and outcome labels as a train.py run; writes results.json (config = the
method) for monitor.evaluate, so every baseline is scored with the same metrics and alarm protocols as
our method. One folder per paper; see monitor/baselines/README.md.

    uv run --locked python -m monitor.baselines.run outputs/failure_wm/ablations_label_only/main_seed0 safe \
        --target-rollouts outputs/failure_wm/put29999 --out outputs/failure_wm/ablations_label_only/safe_ae_seed0
"""

import argparse
import importlib

from monitor.method import common_arguments, run_folds

METHODS = {'safe': 'safe.safe', 'p2': 'p2.p2', 'fail_detect': 'fail_detect.fail_detect', 'stac': 'stac.stac',
           'embedding': 'embedding.embedding', 'fiper': 'fiper.fiper', 'uncertainty': 'uncertainty.uncertainty'}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common_arguments(parser)
    parser.add_argument('method', choices=list(METHODS))
    modules = {name: importlib.import_module(f'monitor.baselines.{path}') for name, path in METHODS.items()}
    for module in modules.values():
        module.add_arguments(parser)
    args = parser.parse_args()
    module = modules[args.method]
    run_folds(args, args.method, lambda episodes, train, val, test, folds, target:
              module.run(episodes, train, val, test, folds, target, args))


if __name__ == '__main__':
    main()
