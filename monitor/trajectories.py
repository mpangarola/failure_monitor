"""Policy activations of successful and failed episodes as trajectories in 2-D, one panel per task.

Per task: each decision's activation (default: DP's U-Net bottleneck, the world model's target) is standardized and
projected on the first two principal components of the policy's successful episodes (PCA is linear, so the projection
of the mean trajectory is the mean of the projected trajectories). Every episode is resampled to normalized time 0..1;
faint lines are individual episodes, bold lines the mean success and failure trajectories (circle = start), and the
cross marks the mean annotated failure onset on the mean failure trajectory.

    python -m monitor.trajectories --dataset outputs/dp_dataset --out outputs/figures/dp_activation_trajectories
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from monitor import data  # noqa: E402

TASKS = ["pour_marbles", "nest_cups", "sort_then_stack", "load_drawer_and_close", "put_blocks_in_bin", "carry_stack_to_shelf"]
TITLES = {"pour_marbles": "Pour marbles", "nest_cups": "Nest cups", "sort_then_stack": "Sort then stack",
          "load_drawer_and_close": "Load drawer and close", "put_blocks_in_bin": "Put blocks in bin",
          "carry_stack_to_shelf": "Carry stack to shelf"}
SUCCESS, FAILURE = "#2a78d6", "#eb6834"  # categorical slots 1 and 2 (validated: CVD dE 24.7, normal 33.6)
INK, MUTED, GRID = "#1f1f1d", "#6b6a64", "#e6e5e0"
POINTS = 50


def resample(z, points=POINTS):
    """(decisions, 2) -> (points, 2) over normalized time 0..1."""
    t = np.linspace(0, 1, len(z))
    grid = np.linspace(0, 1, points)
    return np.stack([np.interp(grid, t, z[:, j]) for j in range(z.shape[1])], 1)


def panel(ax, task, args, rng):
    episodes = data.load_rollouts([args.dataset / task], args.layer, args.layer, task=task)
    ok = [e for e in episodes if not e["failed"] and not e["demo"] and not e["suboptimal"]]
    bad = [e for e in episodes if e["failed"] and e["reviewed"]]
    z = lambda e: e["z"][args.feature]
    bank = np.concatenate([z(e) for e in ok])
    mean, std = bank.mean(0), bank.std(0) + 1e-6
    _, values, vectors = np.linalg.svd((bank - mean) / std, full_matrices=False)
    basis = vectors[:2].T
    explained = values[:2] ** 2 / (values ** 2).sum()
    project = lambda e: ((z(e) - mean) / std) @ basis
    curves = {name: np.stack([resample(project(e)) for e in group]) for name, group in (("success", ok), ("failure", bad))}
    for name, color in (("success", SUCCESS), ("failure", FAILURE)):
        shown = curves[name][rng.permutation(len(curves[name]))[:args.faint]]
        for c in shown:
            ax.plot(c[:, 0], c[:, 1], color=color, lw=0.6, alpha=0.13, solid_capstyle="round", zorder=1)
    for name, color in (("success", SUCCESS), ("failure", FAILURE)):
        m = curves[name].mean(0)
        ax.plot(m[:, 0], m[:, 1], color="white", lw=4.2, solid_capstyle="round", zorder=3)  # surface ring
        ax.plot(m[:, 0], m[:, 1], color=color, lw=2.2, solid_capstyle="round", zorder=4)
        ax.scatter(*m[0], s=46, color=color, edgecolor="white", linewidth=1.5, zorder=5)
    # onset in the episode's normalized time: its decisions span issue_step[0]..issue_step[-1] (after the annotator's cut)
    norm = lambda e: (e["onset"] - e["issue_step"][0]) / max(e["issue_step"][-1] - e["issue_step"][0], 1)
    onsets = [norm(e) for e in bad if e.get("onset") is not None]
    if onsets:
        m = curves["failure"].mean(0)
        at = np.clip(np.mean(onsets), 0, 1) * (POINTS - 1)
        point = [np.interp(at, np.arange(POINTS), m[:, j]) for j in range(2)]
        ax.scatter(*point, marker="X", s=90, color=INK, edgecolor="white", linewidth=1.2, zorder=6)
    ax.set_title(f"{TITLES[task]}", fontsize=11, color=INK, loc="left", pad=6)
    ax.text(0.99, 0.02, f"{len(ok)} successes · {len(bad)} failures", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, color=MUTED)
    ax.set_xlabel(f"PC1 ({100 * explained[0]:.0f} %)", fontsize=9, color=MUTED)
    ax.set_ylabel(f"PC2 ({100 * explained[1]:.0f} %)", fontsize=9, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.grid(color=GRID, lw=0.6)
    for side in ax.spines.values():
        side.set_visible(False)
    return len(ok), len(bad), np.mean(onsets) if onsets else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=Path("outputs/dp_dataset"))
    parser.add_argument("--feature", default="action_expert", choices=["action_expert", "vlm"],
                        help="action_expert = the action module (DP: U-Net bottleneck); vlm = the observation embedding")
    parser.add_argument("--layer", type=data.layer_arg, default=-1)
    parser.add_argument("--tasks", nargs="+", default=TASKS)
    parser.add_argument("--faint", type=int, default=40, help="individual episodes drawn per class and task")
    parser.add_argument("--title", default="Diffusion Policy activations of successful and failed episodes (PCA of the successes)")
    parser.add_argument("--out", type=Path, default=Path("outputs/figures/dp_activation_trajectories"))
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    cols = 3
    rows = int(np.ceil(len(args.tasks) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.7 * rows), facecolor="white")
    for ax, task in zip(axes.flat, args.tasks):
        n_ok, n_bad, onset = panel(ax, task, args, rng)
        print(f"{task}: {n_ok} successes, {n_bad} failures, mean onset at {onset:.2f} of the episode", flush=True)
    for ax in list(axes.flat)[len(args.tasks):]:
        ax.set_visible(False)
    handles = [plt.Line2D([], [], color=SUCCESS, lw=2.2, label="success (mean)"),
               plt.Line2D([], [], color=FAILURE, lw=2.2, label="failure (mean)"),
               plt.Line2D([], [], color=MUTED, lw=0.8, alpha=0.5, label="single episodes"),
               plt.Line2D([], [], marker="o", color=MUTED, lw=0, markersize=6, label="start"),
               plt.Line2D([], [], marker="X", color=INK, lw=0, markersize=8, label="mean failure onset")]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.985))
    fig.suptitle(args.title, fontsize=13, color=INK, x=0.01, ha="left", y=1.035)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {args.out}.png / .pdf")


if __name__ == "__main__":
    main()
