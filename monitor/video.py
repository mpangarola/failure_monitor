"""Showcase videos: each recorded rollout above a causal chart of a method's online failure score, its alarm threshold
(the time-free conformal threshold at --level false alarms, calibrated on the fold's validation successes, as in
evaluate.py) and the first alarm. Attention-MIL scores are shown as their causal online score (evaluate.causal_attention).
Up to --per-kind out-of-fold test episodes of each kind: caught falls (the earliest alarms after the onset), missed
falls, caught and missed timeouts, quiet successes and false alarms.

    uv run --locked python -m monitor.video outputs/failure_wm/ablations_label_only/attnprefix_ensemble \\
        --config consistency --methods forward_mil
"""

import argparse
import json
from pathlib import Path

import imageio.v2 as iio
import numpy as np

from monitor.evaluate import CONTROL_HZ, causal_attention, conformal_threshold, kind

PALETTE = ['#c8553d', '#2f6f9f', '#1baf7a', '#7a5195']
LABELS = {'forward_mil': 'ours: attention MIL, VLM + WM residual', 'vlm_mil': 'attention MIL, VLM only',
          'activation': 'Activation MIL', 'world_model': 'World Model + MIL', 'wm_residual': 'WM residual MIL',
          'safe_mlp': 'SAFE-MLP', 'safe_lstm': 'SAFE-LSTM'}
OUTCOME = {'success': 'success', 'fall': 'failure: cube fell', 'timeout': 'failure: no fall, not finished'}


def source_video(episode_id):
    """The recorder's video of a trajectory: showcase.mp4 beside a `rollout/` sidecar, else videos/episode_<n>.mp4."""
    directory, name = episode_id.rsplit('/', 1)
    directory = Path(directory)
    if directory.name == 'rollout' and (directory.parent / 'showcase.mp4').exists():
        return directory.parent / 'showcase.mp4'
    return directory / 'videos' / f'episode_{int(name.split("_")[1])}.mp4'


def test_rows(results, config, methods, level):
    """Per test episode: each method's online scores, time, and its fold's conformal threshold."""
    folds = results[config]
    causal_attention(folds)
    episodes = {}
    for fold, row in enumerate(folds):
        for method in methods:
            d = row['methods'][method]
            threshold = conformal_threshold([max(r['window']) for r in d['scores']['val'] if not r['failed']], level)
            for r in d['scores']['test']:
                if r.get('excluded'):
                    continue
                e = episodes.setdefault(r['id'], dict(r, fold=fold, methods={}))
                e['methods'][method] = dict(window=np.asarray(r['window']), threshold=threshold, bag=r['bag'])
    return list(episodes.values())


def delay(e, method):
    """Seconds from the onset to the first alarm (negative = early); inf without an onset or an alarm."""
    m = e['methods'][method]
    hit = np.flatnonzero(m['window'] > m['threshold'])
    return (e['time'][hit[0]] - e['onset']) / CONTROL_HZ if len(hit) and e['onset'] is not None else np.inf


def category(e, method):
    alarm = bool((e['methods'][method]['window'] > e['methods'][method]['threshold']).any())
    k = kind(e)
    if k == 'success':
        return 'false_alarm' if alarm else 'success_quiet'
    return f'{k}_{"caught" if alarm else "missed"}'


class Chart:
    def __init__(self, episode, width, height, title):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        self.plt, self.e = plt, episode
        self.fig, self.ax = plt.subplots(figsize=(width / 100, height / 100), dpi=100)
        duration = episode['steps'] / CONTROL_HZ
        ax = self.ax
        ax.set(xlim=(0, duration * 1.02), ylim=(0, 1.05), xlabel='time (s)', ylabel='online failure score')
        self.fig.suptitle(title, x=.01, ha='left', fontsize=10)
        ax.grid(alpha=.25, lw=.5)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        self.lines, self.colors = {}, {}
        for j, (method, m) in enumerate(episode['methods'].items()):
            self.colors[method] = PALETTE[j % len(PALETTE)]
            self.lines[method], = ax.plot([], [], '-o', color=self.colors[method], lw=2, ms=4, label=LABELS.get(method, method))
            ax.axhline(min(m['threshold'], 1.04), color=self.colors[method], lw=1, ls=':', alpha=.9)
        ax.plot([], [], ':', color='#52514e', lw=1, label='alarm threshold (5 % false alarms on validation successes)')
        ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0), fontsize=8, ncol=3, frameon=False)
        self.fig.tight_layout()
        self.x0 = ax.transData.transform((0, 0))[0]
        self.x_scale = ax.transData.transform((1, 0))[0] - self.x0
        self.marked, self.onset_drawn, self.image, self.visible = set(), False, None, -1

    def update(self, step):
        """Reveal windows whose score exists at this control step; redraw only when something new appears."""
        times = np.asarray(self.e['time'])
        visible = int((times <= step).sum())
        onset = self.e['onset'] is not None and step >= self.e['onset']
        if self.image is not None and visible == self.visible and onset == self.onset_drawn:
            return self.image
        self.visible = visible
        for method, m in self.e['methods'].items():
            self.lines[method].set_data(times[:visible] / CONTROL_HZ, m['window'][:visible])
            hit = np.flatnonzero(m['window'][:visible] > m['threshold'])
            if len(hit) and method not in self.marked:
                self.marked.add(method)
                t = times[hit[0]] / CONTROL_HZ
                self.ax.axvline(t, color=self.colors[method], lw=1.5, ls='--', alpha=.8)
                self.ax.text(t, .04, ' alarm', color=self.colors[method], fontsize=9, fontweight='bold')
        if onset and not self.onset_drawn:
            self.onset_drawn = True
            self.ax.axvline(self.e['onset'] / CONTROL_HZ, color='#0b0b0b', lw=2)
            self.ax.text(self.e['onset'] / CONTROL_HZ, 1.02, ' failure onset (annotation, not used in training)',
                         fontsize=8, va='top')
        self.fig.canvas.draw()
        self.image = np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()
        return self.image

    def frame(self, step):
        image = self.update(step).copy()
        x = int(round(self.x0 + self.x_scale * step / CONTROL_HZ))
        if 0 <= x < image.shape[1]:
            image[:, max(0, x - 1):x + 1] = (150, 150, 150)
        return image

    def close(self):
        self.plt.close(self.fig)


def render(episode, out, chart_height=320, width=1104):
    video = source_video(episode['id'])
    reader = iio.get_reader(video)
    first = reader.get_data(0)
    scale = max(1, round(width / first.shape[1]))
    k = kind(episode)
    friction = f', top-cube friction {episode["friction"]:.3f}' if episode['friction'] is not None else ''
    title = f'{OUTCOME[k]} — seed {episode["seed"]}{friction} (out-of-fold test episode)'
    chart = Chart(episode, first.shape[1] * scale, chart_height, title)
    frames = 0
    try:
        with iio.get_writer(out, fps=CONTROL_HZ, codec='libx264', quality=8, macro_block_size=8) as writer:
            for index, frame in enumerate(reader):
                frame = np.repeat(np.repeat(frame, scale, 0), scale, 1)
                # Frame i shows the result of executed action i, i.e. the observation at control step i + 1.
                writer.append_data(np.concatenate([frame, chart.frame(index + 1)], axis=0))
                frames += 1
    finally:
        reader.close()
        chart.close()
    if frames != episode['steps']:
        raise ValueError(f'{video}: {frames} frames for {episode["steps"]} steps')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path)
    parser.add_argument('--config', default='consistency')
    parser.add_argument('--methods', nargs='+', default=['forward_mil'], help='the first one picks the showcase episodes')
    parser.add_argument('--level', type=float, default=0.05, help='false-alarm level of the conformal threshold')
    parser.add_argument('--per-kind', type=int, default=2, help='episodes per kind (caught fall, missed fall, ...)')
    parser.add_argument('--out', type=Path, help='default: <run>/videos_<first method>')
    args = parser.parse_args()
    results = json.loads((args.run / 'results.json').read_text())
    out = args.out or args.run / f'videos_{args.methods[0]}'
    out.mkdir(parents=True, exist_ok=True)
    chosen = {}
    rows = test_rows(results, args.config, args.methods, args.level)
    # Caught falls: the earliest alarms after the onset (an alarm before it may be luck); the rest by seed.
    order = lambda e: ((delay(e, args.methods[0]) < 0, abs(delay(e, args.methods[0])))
                       if category(e, args.methods[0]) == 'fall_caught' else (False, 0), e['seed'], e['id'])
    for e in sorted(rows, key=order):
        group = chosen.setdefault(category(e, args.methods[0]), [])
        if len(group) < args.per_kind:
            group.append(e)
    for name, group in sorted(chosen.items()):
        for e in group:
            path = out / f'{name}_seed{e["seed"]}_{Path(e["id"]).parent.name}_{Path(e["id"]).name}.mp4'
            render(e, path)
            print(path, flush=True)


if __name__ == '__main__':
    main()
