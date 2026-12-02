"""Offline re-extraction by open-loop replay: reset each recorded rollout with its seed and cube friction, step its
executed actions, and at every recorded decision send the same observation to the policy server for extras the
closed-loop run did not record. Writes `replay.h5` beside each recording:

- `samples` (decisions, K, horizon, action dim): K action chunks with noise keyed by (seed, decision, j), for the
  sampling-disagreement (self-consistency) score;
- `tokens` (decisions, cells, d) float16: layer-`layer` prefix tokens, each camera's 16 x 16 grid pooled to 4 x 4,
  plus the text mean, for an attentive probe;
- `state_error`, `hidden_error`: per-decision max |state - recorded state| and relative error of the recomputed pooled
  activation at `layer`, which check that the replay reproduces the recorded rollout.

Serve the checkpoint with `--hidden` (as for collection), then, in the simulator env:

    uv run --locked python -m monitor.replay outputs/failure_wm/pairs29999 --port 8031
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from monitor.data import TASK, find_recordings


def tcp_state(env, obs):
    """The 8-value state RemotePolicy sends: TCP pose in the robot frame (xyz, xyzw quaternion with w >= 0), gripper."""
    pose = (env.unwrapped.agent.robot.pose.inv() * env.unwrapped.agent.tcp.pose).raw_pose
    quaternion = pose[:, [4, 5, 6, 3]]
    quaternion = torch.where(quaternion[:, :1] < 0, -quaternion, quaternion)
    return torch.cat((pose[:, :3], quaternion, 2 * obs["agent"]["qpos"][:, 7:8]), dim=1)[0].float().cpu().numpy()


def make_env(task, robot_noise):
    """The environment of monitor.collect.record (num_envs 1, GPU backend as recorded)."""
    from env.fr3_table_env import set_domain_randomization
    from tasks import ENV_CLASSES
    from policies.rollout import make_env as rollout_env
    set_domain_randomization(False)
    config = ENV_CLASSES[task].config
    config['randomization']['robot_init_qpos_noise'] = robot_noise
    config['randomization']['real_start_qpos'] = False
    config['prompt']['templates'] = ['put all the blocks in the bin' if task == 'put_blocks_in_bin'
                                     else 'move the box onto the shelf while keeping the small cube on top']
    return rollout_env(task, 1, 'gpu', None, 'pd_ee_target_pose')


def query(connection, obs, timeout=120):
    from policies.evaluate import packb, unpackb
    connection.send(packb(obs))
    response = connection.recv(timeout=timeout)
    if isinstance(response, str):
        raise RuntimeError(f'policy server error:\n{response}')
    return unpackb(response)


def replay_episode(env, connection, group, detail, prompt_key, args):
    d = group['decisions']
    issue, recorded_state = d['issue_step'][:], d['state'][:, -1]
    recorded = d['condition'][:, args.layer]
    executed = group['actions/executed'][:]
    obs, _ = env.reset(seed=[int(detail['seed'])], options={prompt_key: [detail[f'final_{prompt_key}']]})
    out = dict(samples=[], tokens=[], state_error=[], hidden_error=[])
    k = 0
    for t in range(len(executed) + 1):
        while k < len(issue) and issue[k] == t:
            state = tcp_state(env, obs)
            request = {'observation/image': obs['sensor_data']['base_camera']['rgb'][0].cpu().numpy(),
                       'observation/front_image': obs['sensor_data']['base_camera']['rgb'][0].cpu().numpy(),
                       'observation/wrist_image': obs['sensor_data']['wrist_camera']['rgb'][0].cpu().numpy(),
                       'observation/state': state, 'prompt': env.unwrapped.prompts[0],
                       'extras': dict(samples=args.samples, batch=args.batch, seed=int(detail['seed']), decision=k,
                                     layer=args.layer, only=True)}
            response = query(connection, request, timeout=1200 if args.first else 120)
            args.first = False
            hidden = np.asarray(response['hidden'])[args.layer]
            out['state_error'].append(float(np.abs(state - recorded_state[k]).max()))
            out['hidden_error'].append(float(np.linalg.norm(hidden - recorded[k]) / np.linalg.norm(recorded[k])))
            out['samples'].append(np.asarray(response['samples'], np.float32))
            out['tokens'].append(np.asarray(response['tokens'], np.float16))
            k += 1
        if t < len(executed):
            obs, *_ = env.step(torch.from_numpy(executed[t][None]))
    if k != len(issue):
        raise ValueError(f'replayed {k} of {len(issue)} decisions')
    return {key: np.asarray(v) for key, v in out.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('roots', type=Path, nargs='+')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8031)
    parser.add_argument('--samples', type=int, default=4)
    parser.add_argument('--batch', type=int, default=4, help='samples per server forward pass')
    parser.add_argument('--layer', type=int, default=10)
    parser.add_argument('--robot-noise', type=float, default=.08)
    parser.add_argument('--limit', type=int, help='episodes per recording (smoke test)')
    parser.add_argument('--max-state-error', type=float, default=1e-3, help='abort if the replay drifts this far (m)')
    args = parser.parse_args()
    args.first = True  # the first request compiles the sampled, batched-sample, token and activation passes
    from policies.evaluate import connect, unpackb
    connection = connect(args.host, args.port)
    metadata = unpackb(connection.recv())
    if not metadata.get('extras'):
        raise ValueError('the server does not support extras; update policies/pi05/hidden.py')
    env = make_env(TASK, args.robot_noise)
    for directory in find_recordings(args.roots):
        manifest = json.loads((directory / 'manifest.json').read_text())
        if manifest.get('sim_backend') != 'gpu':
            raise ValueError(f'{directory}: recorded with {manifest.get("sim_backend")}, replay uses gpu')
        details = json.loads((directory / 'episodes.json').read_text())
        path = directory / 'replay.h5'
        with h5py.File(directory / 'trajectories.h5') as source, h5py.File(path, 'a') as out:
            names = sorted(source, key=lambda n: int(n.split('_')[1]))[:args.limit]
            out.attrs.update(samples=args.samples, layer=args.layer, checkpoint=metadata.get('checkpoint', ''))
            for index, name in enumerate(names):
                if name in out:
                    continue
                result = replay_episode(env, connection, source[name], details[index], 'top_cube_friction', args)
                g = out.create_group(name)
                for key, value in result.items():
                    g.create_dataset(key, data=value, compression='gzip' if key == 'tokens' else None)
                print(f'{directory.name}/{name}: state error max {result["state_error"].max():.1e}, hidden error max '
                      f'{result["hidden_error"].max():.1e}, sample spread {result["samples"].std(1).mean():.4f}', flush=True)
                if result['state_error'].max() > args.max_state_error:
                    raise RuntimeError(f'{directory}/{name}: replay drifted {result["state_error"].max():.2e}')


if __name__ == '__main__':
    main()
