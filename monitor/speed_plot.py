"""Failure detection against inference speed: general-model AUROC (live scoring, monitor/metrics.py) vs per-step
monitor speed on one CPU thread (1 / latency, monitor/latency.py), one labelled point per method.

    python -m monitor.speed_plot --out outputs/figures/dp_speed_vs_auroc
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# label, colour (the tables' method markers), label offset in points (dx, dy), alignment
POINTS = {  # name in metrics/latency -> (label, colour of the tables' markers, label offset in points, alignment)
    "Ours": ("Ours", "#C9467A", (11, -9), "left"),
    "SAFE (LSTM)": ("SAFE (LSTM)", "#E0823D", (0, 10), "center"),
    "SAFE (MLP)": ("SAFE (MLP)", "#E0823D", (9, 0), "left"),
    "Embedding (Mahalanobis)": ("Mahalanobis", "#4C7BE0", (-9, 0), "right"),
    "Embedding (kNN, cosine)": ("kNN (cosine)", "#4C7BE0", (-9, 0), "right"),
    "Embedding (kNN, Euclidean)": ("kNN (Euclidean)", "#4C7BE0", (-9, 0), "right"),
    "Embedding (PCA-KMeans)": ("PCA-KMeans", "#4C7BE0", (9, 0), "left"),
    "FAIL-Detect (logpZO)": ("FAIL-Detect (logpZO)", "#3E9A5C", (0, 10), "center"),
    "FAIL-Detect (RND)": ("FAIL-Detect (RND)", "#3E9A5C", (0, -12), "center"),
    "FIPER (RND-OE)": ("FIPER (RND-OE)", "#8E5CC2", (-9, 0), "right"),
    "P²": ("P²", "#8A8F98", (9, 0), "left"),
}
INK, MUTED, GRID = "#1f1f1d", "#6b6a64", "#e6e5e0"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metrics", type=Path, default=Path("outputs/monitor/dp/metrics/metrics.json"))
    parser.add_argument("--latency", type=Path, default=Path("outputs/monitor/dp/latency/latency.json"))
    parser.add_argument("--out", type=Path, default=Path("outputs/figures/dp_speed_vs_auroc"))
    args = parser.parse_args()
    metrics, latency = json.loads(args.metrics.read_text()), json.loads(args.latency.read_text())
    fig, ax = plt.subplots(figsize=(5.6, 4.4), facecolor="white")
    for name, (label, color, offset, align) in POINTS.items():
        if name not in metrics or name not in latency:
            continue
        x, hz = metrics[name]["auroc"][0], 1e3 / max(latency[name]["cpu"], 1e-3)
        mine = name == "Ours"
        ax.scatter(x, hz, s=150 if mine else 80, color=color, edgecolor=INK, linewidth=2 if mine else 1.4, zorder=4)
        ax.annotate(label, (x, hz), xytext=offset, textcoords="offset points", ha=align,
                    va="center" if offset[1] == 0 else ("bottom" if offset[1] > 0 else "top"), fontsize=11 if mine else 9,
                    color=color,
                    fontweight="bold")
    ax.set_yscale("log")
    ax.set_xlabel("Failure detection (AUROC) →", fontsize=11, color=INK, fontweight="bold")
    ax.set_ylabel("Inference speed (Hz) →", fontsize=11, color=INK, fontweight="bold")
    ax.set_xlim(0.68, 0.96)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, lw=0.6, which="major")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=220, bbox_inches="tight")
    print(f"wrote {args.out}.png / .pdf")


if __name__ == "__main__":
    main()
