"""Policy activations as points in 2-D, one panel per task: every decision of the policy's successful episodes (blue),
of failed episodes before their annotated onset (gray: the run still looks normal) and after it (orange).

Per task, the activations (default: DP's U-Net bottleneck, the world model's target) are standardized on the successes
and embedded with PCA (fit on the successes) or t-SNE (on the first 50 principal components, perplexity 30, seed 0).
Points are subsampled to the same number per group so no group dominates by count; the after-onset points are drawn last.

    python -m monitor.activation_points --embed tsne --out outputs/figures/dp_activation_points_tsne
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from monitor import data  # noqa: E402
from monitor.trajectories import TASKS, TITLES  # noqa: E402

GROUPS = [("success", "successful runs", "#2a78d6"), ("before", "failed runs, before onset", "#a8a69e"),
          ("after", "failed runs, after onset", "#eb6834")]
INK, MUTED, GRID = "#1f1f1d", "#6b6a64", "#e6e5e0"


def points(task, args):
    """Activations of one task -> {group: (n, d)}."""
    episodes = data.load_rollouts([args.dataset / task], args.layer, args.layer, task=task)
    out = {g: [] for g, _, _ in GROUPS}
    for e in episodes:
        z = e["z"][args.feature]
        if not e["failed"] and not e["demo"] and not e["suboptimal"]:
            out["success"].append(z)
        elif e["failed"] and e["reviewed"] and e.get("onset") is not None:
            after = e["issue_step"] >= e["onset"]
            out["before"].append(z[~after])
            out["after"].append(z[after])
    return {g: np.concatenate(v) for g, v in out.items()}


def embed(groups, args, rng):
    n = min(args.per_group, *(len(v) for v in groups.values()))
    picked = {g: v[rng.permutation(len(v))[:n]] for g, v in groups.items()}
    mean, std = groups["success"].mean(0), groups["success"].std(0) + 1e-6
    _, values, vectors = np.linalg.svd((groups["success"] - mean) / std, full_matrices=False)
    everything = np.concatenate(list(picked.values()))
    if args.embed == "pca":
        xy = ((everything - mean) / std) @ vectors[:2].T
        axes = [f"PC{j + 1} ({100 * values[j] ** 2 / (values ** 2).sum():.0f} %)" for j in range(2)]
    else:
        from sklearn.manifold import TSNE
        reduced = ((everything - mean) / std) @ vectors[:50].T
        xy = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(reduced)
        axes = ["t-SNE 1", "t-SNE 2"]
    split = np.cumsum([len(v) for v in picked.values()])[:-1]
    return dict(zip(picked, np.split(xy, split))), axes, n


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=Path("outputs/dp_dataset"))
    parser.add_argument("--feature", default="action_expert", choices=["action_expert", "vlm"])
    parser.add_argument("--layer", type=data.layer_arg, default=-1)
    parser.add_argument("--embed", default="tsne", choices=["tsne", "pca"])
    parser.add_argument("--per-group", type=int, default=1500, help="points per group and task (same for all groups)")
    parser.add_argument("--tasks", nargs="+", default=TASKS)
    parser.add_argument("--title", default="Diffusion Policy activations, one point per decision")
    parser.add_argument("--out", type=Path, default=Path("outputs/figures/dp_activation_points_tsne"))
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    cols, rows = 3, int(np.ceil(len(args.tasks) / 3))
    fig, grid = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.9 * rows), facecolor="white")
    for ax, task in zip(grid.flat, args.tasks):
        xy, labels, n = embed(points(task, args), args, rng)
        for g, _, color in GROUPS:
            ax.scatter(xy[g][:, 0], xy[g][:, 1], s=5, color=color, alpha=0.55, linewidths=0, rasterized=True)
        ax.set_title(TITLES[task], fontsize=11, color=INK, loc="left", pad=6)
        ax.text(0.99, 0.02, f"{n} points per group", transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
                color=MUTED)
        ax.set_xlabel(labels[0], fontsize=9, color=MUTED)
        ax.set_ylabel(labels[1], fontsize=9, color=MUTED)
        ax.tick_params(colors=MUTED, labelsize=8, length=0)
        if args.embed == "tsne":  # t-SNE coordinates carry no units
            ax.set_xticklabels([]), ax.set_yticklabels([])
        ax.grid(color=GRID, lw=0.6)
        for side in ax.spines.values():
            side.set_visible(False)
        print(f"{task}: {n} points per group", flush=True)
    for ax in list(grid.flat)[len(args.tasks):]:
        ax.set_visible(False)
    handles = [plt.Line2D([], [], marker="o", lw=0, color=c, markersize=7, label=label) for _, label, c in GROUPS]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.985))
    fig.suptitle(args.title, fontsize=13, color=INK, x=0.01, ha="left", y=1.035)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {args.out}.png / .pdf")


if __name__ == "__main__":
    main()
