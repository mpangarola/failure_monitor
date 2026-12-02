"""Record closed-loop rollouts of any served policy (policies/: pi0.5, GR00T, OpenVLA-OFT, MolmoAct) with its VLM and
action-side activations, for the failure monitor (carry_stack_to_shelf by default; optional online scores).

Serve the checkpoint with activations first (`make serve-pi05 ... ARGS="--hidden --action-hidden"`, or
`make serve-groot|serve-oft|serve-molmoact CKPT=... ARGS=--hidden`), then:

    uv run --locked python -m monitor.collect --out outputs/failure_wm/rollouts/batch_0 \
        --checkpoint <served checkpoint> --seed 90002000 --episodes 100 [--external-camera]
"""

import argparse
import sys
from pathlib import Path

from monitor.data import TASK

# Prompts of the two-task pi0.5 checkpoint (temporal_two_tasks) the first carry/put rollouts were recorded with.
LEGACY_PROMPTS = {'put_blocks_in_bin': 'put all the blocks in the bin',
                  'carry_stack_to_shelf': 'move the box onto the shelf while keeping the small cube on top'}


def record(task, out, config, require_hidden=False):
    """Run policies.evaluate on one environment per seed, without domain randomization: carry with the given
    top-cube friction (the run continues until the box rests on the shelf), put with the given cube count, other tasks
    with their own random resets."""
    from env.fr3_table_env import set_domain_randomization
    from tasks import ENV_CLASSES
    import torch
    import policies.rollout as rollout
    from policies import evaluate

    set_domain_randomization(False)
    ENV_CLASSES[task].config['randomization']['robot_init_qpos_noise'] = config['robot_init_qpos_noise']
    ENV_CLASSES[task].config['randomization']['real_start_qpos'] = False
    if config.get('prompt'):
        ENV_CLASSES[task].config['prompt']['templates'] = [config['prompt']]
    original_make = rollout.make_env

    def make(*args, **kwargs):
        env = original_make(*args, **kwargs)
        reset, step = env.reset, env.step
        index = 0
        placed_hold = None
        if task == 'carry_stack_to_shelf':
            def continue_transport(*args, **kwargs):
                nonlocal placed_hold
                obs, reward, terminated, truncated, info = step(*args, **kwargs)
                placed = info['box_on_shelf'] & info['is_released'] & info['is_static']
                placed_hold = torch.where(placed, placed_hold + 1, 0)
                finished = placed_hold >= env.unwrapped.config['success']['hold_steps']
                info['transport_finished'] = finished
                return obs, reward, info['success'] | finished, truncated, info
            env.step = continue_transport

        def controlled_reset(*args, **kwargs):
            nonlocal index, placed_hold
            placed_hold = torch.zeros(env.unwrapped.num_envs, dtype=torch.int32, device=env.unwrapped.device)
            options = dict(kwargs.get('options') or {})
            if task == 'put_blocks_in_bin':
                options['num_blocks'] = config['block_counts'][index]
            elif task == TASK:
                options['top_cube_friction'] = config['top_cube_frictions'][index]
            index += 1
            kwargs['options'] = options
            return reset(*args, **kwargs)
        env.reset = controlled_reset
        return env

    rollout.make_env = make
    count = str(len(config['seeds']))
    sys.argv = ['evaluate', '--task', task, '--host', config['host'], '--port', str(config['port']),
                '--episodes', count, '--videos', count, '--num-envs', '1', '--hz', '10',
                '--action-steps', str(config['action_steps']), '--seeds', *map(str, config['seeds']),
                '--record-dir', str(out)]
    sys.argv += ['--expected-checkpoint', str(config['checkpoint'])]
    if require_hidden:
        sys.argv.append('--require-hidden')
    if config.get('external_camera'):
        sys.argv.append('--external-camera')
    evaluate.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--task', default=TASK, help='any registered task (tasks.TASKS)')
    parser.add_argument('--checkpoint', type=Path, required=True, help='must match the served checkpoint')
    parser.add_argument('--external-camera', action='store_true', help='send the third camera (policies trained on the '
                        '3-camera data: bench8 pi0.5, GR00T, OpenVLA-OFT, MolmoAct)')
    parser.add_argument('--prompt', help="instruction sent to the policy (default: the task's own prompt)")
    parser.add_argument('--legacy-prompts', action='store_true', help='the prompts of the two-task pi0.5 checkpoint '
                        '(temporal_two_tasks) for carry and put')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--seed', type=int, default=90002000, help='first reset seed; keep batches disjoint')
    parser.add_argument('--episodes', type=int, default=100, help='reset seeds (episodes, or pairs with --paired)')
    parser.add_argument('--frictions', type=float, nargs='+', default=[.075, .15, .4, .8, .95], help='cycled per episode')
    parser.add_argument('--blocks', type=int, nargs='+', default=[1, 2, 3, 4], help='put_blocks_in_bin cube counts, cycled')
    parser.add_argument('--paired', action='store_true', help='counterfactual pairs: run every seed once per friction, '
                        'with sampling noise fixed per (seed, decision), so reruns only differ by the cube friction')
    parser.add_argument('--robot-noise', type=float, default=.08)
    parser.add_argument('--action-steps', type=int, default=10)
    parser.add_argument('--monitor', type=Path, help='trained fold directory: also log online failure scores')
    parser.add_argument('--method', default='world_model', help="head of the fold: world_model / activation "
                        "(train.py folds) or e.g. forward_mil / vlm_mil (method.py folds, which hold models.pt)")
    parser.add_argument('--alpha', type=float, default=1.0, help='causal EMA of online scores (1 = none)')
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f'{args.out} exists')
    from tasks import TASKS
    if args.task not in TASKS:
        parser.error(f'unknown task {args.task}')
    seeds = list(range(args.seed, args.seed + args.episodes))
    frictions = [args.frictions[i % len(args.frictions)] for i in range(args.episodes)]
    blocks = [args.blocks[i % len(args.blocks)] for i in range(args.episodes)]
    if args.paired and args.task != TASK:
        parser.error('--paired varies the cube friction, which only carry_stack_to_shelf has')
    if args.paired:
        seeds, frictions = [s for s in seeds for _ in args.frictions], args.frictions * args.episodes
    config = dict(host=args.host, port=args.port, seeds=seeds, action_steps=args.action_steps,
                  top_cube_frictions=frictions, block_counts=blocks if args.task != TASK else [1] * len(seeds), robot_init_qpos_noise=args.robot_noise,
                  checkpoint=args.checkpoint.resolve(), external_camera=args.external_camera,
                  prompt=LEGACY_PROMPTS.get(args.task) if args.legacy_prompts else args.prompt)
    if args.monitor:
        from monitor.monitor import ConsistencyMonitor, FailureMonitor, attach
        args.out.mkdir(parents=True)
        monitor = (ConsistencyMonitor(args.monitor, args.method, args.action_steps) if (args.monitor / 'models.pt').exists()
                   else FailureMonitor(args.monitor, args.method, args.alpha, args.action_steps))
        attach(monitor, args.out / 'online_scores.jsonl')
    from policies import evaluate
    original_init = evaluate.RemotePolicy.__init__

    def init(policy, *a, **kw):
        original_init(policy, *a, **kw)
        if not policy.metadata.get('action_hidden'):
            raise ValueError('serve the policy with activations (pi0.5: --hidden --action-hidden; others: --hidden)')
        if args.paired and not policy.metadata.get('noise_key'):
            raise ValueError('the server does not support per-episode noise (metadata noise_key)')
        policy.episode_noise = args.paired
    evaluate.RemotePolicy.__init__ = init
    record(args.task, args.out.resolve(), config, require_hidden=True)


if __name__ == '__main__':
    main()
