"""carry_stack_to_shelf pi0.5 rollouts -> aligned (z_t, a_{t:t+H-1}, z_{t+H}) windows, episode splits, normalization."""

import json
from pathlib import Path

import h5py
import numpy as np

TASK = 'carry_stack_to_shelf'
FEATURES = {'vlm': 'condition', 'action_expert': 'action_expert'}
CONFIGS = {'vlm': ('vlm',), 'action_expert': ('action_expert',), 'vlm_action_expert': ('vlm', 'action_expert')}


def quat_to_rot6d(q):
    """wxyz quaternions -> first two rows of the rotation matrix, like mani_skill's matrix_to_rotation_6d."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    rows = [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)]
    return np.stack(rows, axis=-1)


def action_features(executed, state, stride):
    """Executed control rows of one decision interval -> (policy steps, 10): xyz relative to the TCP at the decision,
    rotation 6D, gripper. Every `stride` control rows repeat one policy action."""
    rows = executed[::stride]
    return np.concatenate([rows[:, :3] - state[:3], quat_to_rot6d(rows[:, 3:7]), rows[:, 7:8]], axis=1).astype(np.float32)


def layer_arg(text):
    """Command-line layer: an index (negative counts from the last layer) or a relative depth such as '50%'."""
    return text if str(text).endswith('%') else int(text)


def layer_index(layer, count):
    """Index of `layer` (layer_arg value, or a slice) in a model with `count` recorded layers. Relative depths make
    the same setting mean the same place in every policy (pi0.5 records 19 layers, OpenVLA-OFT 32, ...)."""
    if isinstance(layer, slice):
        return layer
    if isinstance(layer, str):
        return round(float(layer.rstrip('%')) / 100 * (count - 1))
    if not -count <= layer < count:
        raise IndexError(f'layer {layer} out of range for {count} recorded layers')
    return layer % count


def load_episode(traj, layers, stride, action_steps, closed_loop=True):
    """One recorded trajectory -> per-decision features, actions of each fully executed interval, decision times, and
    per decision the robot state and the planned chunk (xyz relative to the TCP at the decision, rotation 6D, gripper).
    `closed_loop` checks that the executed actions are the policy's chunk; expert demos (policies/diffusion/
    demo_activations.py) execute the expert's actions instead."""
    d = traj['decisions']
    issue = d['issue_step'][:]
    executed, decision_id = traj['actions/executed'][:], traj['meta/decision_id'][:]
    chunk = traj['meta/action_chunk_index'][:]
    interval = action_steps * stride
    # issue[0] > 0: a scripted start before the policy's first decision (OpenVLA-OFT sort's simulator assistance)
    if np.any(np.diff(issue) != interval):
        raise ValueError('decisions are not issued every action_steps * stride control steps')
    actions = []
    for k in range(len(issue) - 1):
        span = slice(issue[k], issue[k + 1])
        if np.any(decision_id[span] != k) or np.any(chunk[span] != np.repeat(np.arange(action_steps), stride)):
            raise ValueError(f'executed rows of decision {k} do not map to its chunk')
        a = action_features(executed[span], d['state'][k, -1], stride)
        planned = d['predicted_action'][k, :action_steps]
        if closed_loop and (not np.allclose(a[:, 3:], planned[:, 3:], atol=1e-4) or not np.allclose(a[:, :3] + d['state'][k, -1, :3], planned[:, :3], atol=1e-5)):
            raise ValueError(f'executed actions of decision {k} differ from its predicted chunk')
        actions.append(a)
    z = {name: d[key][:, layer_index(layers[name], d[key].shape[1])].astype(np.float32)
         for name, key in FEATURES.items() if key in d}
    state = d['state'][:, -1].astype(np.float32)
    planned = d['predicted_action'][:].astype(np.float32)
    planned[..., :3] -= state[:, None, :3]
    extras = {key: d[key][:].astype(np.float32) for key in ('samples', 'token_uncertainty') if key in d}
    return dict(z=z, actions=np.asarray(actions, np.float32).reshape(len(actions), action_steps, 10),
                issue_step=issue, steps=len(executed), state=state, planned=planned, **extras)


def find_recordings(roots, task=TASK):
    """Every closed-loop policy recording or expert-demo recording of the task under the given directories."""
    paths = []
    for root in roots:
        for manifest in sorted(Path(root).rglob('manifest.json')):
            m = json.loads(manifest.read_text())
            if (m.get('recording_type') in ('policy_closed_loop', 'expert_demo') and m['metadata'].get('task') == task
                    and (manifest.parent / 'trajectories.h5').exists()):
                paths.append(manifest.parent)
    return paths


def annotations_for(directory):
    """Sidecar from monitor.annotate in a parent folder, keyed like its episode ids, or {}. Keys are relative to the
    sidecar's folder (monitor.annotate) or, in older sidecars, start with that folder's name."""
    for parent in directory.parents:
        path = parent / 'annotations.json'
        if path.exists():
            relative = str(directory.relative_to(parent))
            prefixes = (f'{relative}/', f'{parent.name}/{relative}/')
            return {k[len(p):]: v for k, v in json.loads(path.read_text()).items() for p in prefixes if k.startswith(p)}
    return {}


SIM_FAULT_SPEED = 10.0  # rad/s: any arm joint faster than this is a simulator explosion, not policy behaviour


def load_rollouts(roots, vlm_layer=10, action_layer=10, task=TASK, keep_excluded=False):
    """Labelled episodes; outcome, seed, and simulator failure onset come from the recorder's manifest. Annotated
    episodes use the annotator's verdict and onset instead and keep only the decisions issued in its kept range
    [start_step, end_step); a `suboptimal` verdict is not a failure (flagged `suboptimal`), and episodes marked
    `exclude` are skipped (or kept and flagged with `keep_excluded`)."""
    episodes = []
    layers = {'vlm': vlm_layer, 'action_expert': action_layer}
    for directory in find_recordings(roots, task):
        annotations = annotations_for(directory.resolve())
        manifest = json.loads((directory / 'manifest.json').read_text())
        rows = {row['episode_id']: row for row in manifest['episodes']}
        details = json.loads((directory / 'episodes.json').read_text())
        stride, action_steps = manifest['action_stride_control_steps'], manifest['metadata']['action_steps']
        with h5py.File(directory / 'trajectories.h5') as h:
            for index, name in enumerate(sorted(h, key=lambda n: int(n.split('_')[1]))):
                row, detail = rows[name], details[index]
                note = annotations.get(name, {})
                if note.get('exclude') and not keep_excluded:
                    continue
                if row['seed'] != detail['seed'] or row['success'] != detail['success']:
                    raise ValueError(f'{directory}: manifest and episodes.json disagree on {name}')
                if 'issue_step' not in h[name]['decisions']:
                    continue  # the policy never acted (the scripted assistance ran the whole episode)
                kept = slice(note.get('start_step') or 0, note.get('end_step') or None)  # the annotator's kept range
                if 'obs/qvel' in h[name] and np.abs(h[name]['obs/qvel'][kept, :9]).max() > SIM_FAULT_SPEED:
                    continue  # a physics blow-up (nest's cups) inside the kept range, not a policy failure
                episode = load_episode(h[name], layers, stride, action_steps, manifest['recording_type'] != 'expert_demo')
                steps = row.get('steps', note.get('original_steps'))
                if note.get('start_step') or (steps and (note.get('end_step') or steps) < steps):
                    episode = cut(episode, note.get('start_step') or 0, note.get('end_step') or steps)
                if len(episode['actions']) < 2:
                    continue  # under 2 policy decisions kept (OFT sort: the scripted assistance ran almost the whole episode)
                failed = note['verdict'] == 'failure' if note.get('verdict') else not row['success']
                onset = note['onset_step'] if note.get('onset_step') is not None else detail.get('final_failure_onset_step', -1)
                if failed and onset is not None and 0 <= onset < episode['issue_step'][0]:
                    continue  # failed during the scripted start, before the policy acted: not a policy failure
                episode.update(id=f'{directory}/{name}', source=str(directory), seed=int(row['seed']),
                               demo=manifest['recording_type'] == 'expert_demo', reviewed=bool(note.get('reviewed')),
                               failed=failed, onset=None if not failed or onset is None or onset < 0 else int(onset),
                               suboptimal=note.get('verdict') == 'suboptimal', failure_type=note.get('failure_type'),
                               friction=detail.get('final_top_cube_friction'), annotated='onset_step' in note,
                               excluded=bool(note.get('exclude')),
                               fall=detail.get('final_failure_onset_step', -1) >= 0)
                episodes.append(episode)
    return episodes


def windows(episode, horizon):
    """Window k: z_k, the executed actions of decisions k..k+H-1, z_{k+H}; its score is available at decision k+H."""
    count = len(episode['actions']) - horizon + 1
    if count < 1:
        return None
    k = np.arange(count)
    actions = np.stack([episode['actions'][k + h] for h in range(horizon)], axis=1).reshape(count, -1)
    return dict(start=k, end=k + horizon, actions=actions, time=episode['issue_step'][k + horizon])


def cut(episode, start, end):
    """Keep only the decisions issued at control steps start <= step < end (the annotator's kept range)."""
    keep = np.flatnonzero((episode['issue_step'] >= start) & (episode['issue_step'] < end))
    first, last = (int(keep[0]), int(keep[-1]) + 1) if len(keep) else (0, 0)
    extras = {k: episode[k][first:last] for k in ('samples', 'token_uncertainty') if k in episode}
    return dict(episode, z={k: v[first:last] for k, v in episode['z'].items()},
                actions=episode['actions'][first:max(first, last - 1)], issue_step=episode['issue_step'][first:last],
                state=episode['state'][first:last], planned=episode['planned'][first:last],
                first_decision=episode.get('first_decision', 0) + first, **extras)


def sampled_chunks(episode):
    """The episode's sampled chunks (decisions, B, h, 7): decisions/samples if recorded, else the replay.h5 beside its
    recording (monitor.replay, policies.diffusion.samples), aligned with the episode's kept decisions; None if neither."""
    if 'samples' in episode:
        return episode['samples']
    directory, name = episode['id'].rsplit('/', 1)
    first = episode.get('first_decision', 0)
    if not (Path(directory) / 'replay.h5').exists():
        return None
    with h5py.File(Path(directory) / 'replay.h5') as f:
        return f[name]['samples'][first:first + len(episode['state'])].astype(np.float32)


def truncate(episode, max_steps):
    """Keep only decisions issued by control step `max_steps`, so every episode can last at most that long."""
    return cut(episode, -1, max_steps + 1)


def folds(episodes, n_folds=5, seed=0):
    """Stratified episode folds; rollouts that share a reset seed always share a fold."""
    groups = {}
    for i, e in enumerate(episodes):
        groups.setdefault(e['seed'], []).append(i)
    rng = np.random.default_rng(seed)
    assignment = {}
    for failed in (False, True):
        keys = [s for s, idx in groups.items() if any(episodes[i]['failed'] for i in idx) == failed]
        keys = [keys[i] for i in rng.permutation(len(keys))]
        offset = rng.integers(n_folds)
        assignment.update({key: (offset + j) % n_folds for j, key in enumerate(keys)})
    return np.array([assignment[e['seed']] for e in episodes])


def split(fold_of, test_fold, n_folds):
    """Fold i tests, fold i+1 validates, the rest train."""
    val_fold = (test_fold + 1) % n_folds
    return (np.flatnonzero((fold_of != test_fold) & (fold_of != val_fold)), np.flatnonzero(fold_of == val_fold),
            np.flatnonzero(fold_of == test_fold))


class Normalizer:
    """Per-dimension z-scores fitted on training data only; each feature family is normalized independently."""

    def __init__(self, mean, std):
        self.mean, self.std = np.asarray(mean, np.float32), np.asarray(std, np.float32)

    @classmethod
    def fit(cls, x):
        x = np.concatenate(x) if isinstance(x, list) else x
        std = x.std(0)
        return cls(x.mean(0), np.maximum(std, 1e-3 * std.mean() + 1e-8))

    def __call__(self, x):
        return (x - self.mean) / self.std

    def state(self):
        return dict(mean=self.mean, std=self.std)


def fit_normalizers(episodes, config):
    """z stats per family and action stats, from the given (training, successful) episodes."""
    norms = {name: Normalizer.fit([e['z'][name] for e in episodes]) for name in CONFIGS[config]}
    norms['actions'] = Normalizer.fit([e['actions'].reshape(len(e['actions']), -1) for e in episodes])
    return norms


def features(episode, config, norms):
    """Normalized z for every decision of an episode, families concatenated in a fixed order."""
    return np.concatenate([norms[name](episode['z'][name]) for name in CONFIGS[config]], axis=1)


def normalized_actions(actions, norms, horizon):
    """Flattened (count, H * steps * 10) window actions, normalized per decision interval."""
    per = norms['actions']
    shaped = actions.reshape(len(actions), horizon, -1)
    return per(shaped).reshape(len(actions), -1).astype(np.float32)
