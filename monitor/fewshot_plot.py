"""Few-shot adaptation to an unseen task: evaluation AUROC on the held-out task (nest) against the number of its
episodes added to training (k failures + k policy successes): per method, the gain in evaluation AUROC over its own
0-shot AUROC (mean over the 3 split seeds). Ours in colour, baselines in gray, labelled at the line ends.

    python -m monitor.fewshot_plot --out outputs/figures/dp_fewshot_nest
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SHOTS = [0, 5, 10, 20]
# (label, baselines-json key or "ours", colour, marker); categorical slots in fixed order (validated)
METHODS = [("Ours", "ours", "#2a78d6", "o"), ("SAFE (LSTM)", "safe/safe_lstm", "#eb6834", "s"),
           ("FIPER (RND-OE)", "fiper/rnd_oe", "#1baf7a", "v"), ("P$^2$", "p2/p2", "#eda100", "D"),
           ("FAIL-Detect (RND)", "fail_detect/rnd", "#e87ba4", "^"),
           ("Embedding (kNN, Euclidean)", "embedding/knn_euclid", "#008300", "X")]
INK, MUTED, GRID = "#1f1f1d", "#6b6a64", "#e6e5e0"
OURS, GRAY = "#2a78d6", "#b9b7af"


def ours(root, head):
    """Per k, the per-seed AUROC of our method (k = 0: the leave-one-out runs, seeds 0-2)."""
    paths = {0: [f"{root}/seeds/holdout_nest_cups/seed_{s}/summary.json" for s in range(3)]}
    paths.update({k: [f"{root}/shots/nest_cups/k{k}/seed_{s}/summary.json" for s in range(3)] for k in SHOTS[1:]})
    return {k: [json.load(open(p))[head]["eval_auroc"] for p in ps] for k, ps in paths.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("outputs/monitor/dp"))
    parser.add_argument("--baselines", type=Path, default=Path("outputs/monitor/dp/baselines_nest_shots.json"))
    parser.add_argument("--out", type=Path, default=Path("outputs/figures/dp_fewshot_nest"))
    args = parser.parse_args()
    base = json.loads(args.baselines.read_text())
    keys = {0: "holdout_nest_cups", 5: "shots_nest_k5", 10: "shots_nest_k10", 20: "shots_nest_k20"}
    data = {"ours": ours(args.root, "forward_mil")}
    for _, key, _, _ in METHODS[1:]:
        data[key] = {k: base[key][keys[k]] for k in SHOTS}

    fig, ax = plt.subplots(figsize=(5.6, 3.8), facecolor="white")
    x = np.log1p(SHOTS)
    gains, ends = {}, []
    for label, key, color, marker in METHODS[::-1]:  # ours drawn last, on top
        mean = np.array([np.mean(data[key][k]) for k in SHOTS])
        gain = mean - mean[0]
        gains[label] = gain[-1]
        if key == "ours":
            ax.plot(x, gain, color=OURS, lw=3, marker="o", ms=7, mec="white", mew=1.5, zorder=5,
                    solid_capstyle="round")
        else:
            ax.plot(x, gain, color=GRAY, lw=1.3, marker="o", ms=3.5, zorder=3, solid_capstyle="round")
        ends.append((gain[-1], label.replace("$^2$", "²"), key == "ours"))
    # end labels, nudged apart so they never overlap
    ends.sort()
    placed = []
    for y, label, mine in ends:
        y = max(y, placed[-1] + 0.022) if placed else y
        placed.append(y)
        ax.text(x[-1] + 0.12, y, label, va="center", fontsize=10 if mine else 8.5,
                color=INK if mine else MUTED, fontweight="bold" if mine else "normal")
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in SHOTS])
    ax.set_xlim(x[0] - 0.15, x[-1] + 0.15)
    ax.set_xlabel("failures + successes of the new task in training", fontsize=10, color=MUTED)
    ax.set_ylabel("AUROC gain", fontsize=10, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, lw=0.6)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=220, bbox_inches="tight")
    for label, g in gains.items():
        print(f"{label:28s} gain at 20 + 20: {g:+.3f}")
    print(f"wrote {args.out}.png / .pdf")


if __name__ == "__main__":
    main()
