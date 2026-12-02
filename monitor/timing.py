"""When and which failures each monitor catches, from finished run_split results (no training).

Online alarm, the same for every method: per task, the threshold is the 95th percentile of the evaluation successes'
highest online score (5 % false alarms); a failure is caught at the first window above it. The online score is the
window score, or for an attention-MIL head (ours) its attention bag over the windows seen so far (causal). Per method, pooled over the
split seeds and tasks of the general model:
- caught: share of evaluation failures with an alarm;
- delay: seconds from the annotated onset to the alarm (median over the caught failures; negative = before onset);
- early: share of the caught failures alarmed before their onset;
- by type: caught share per failure group (annotator / recorder failure types).

    python -m monitor.timing --out outputs/monitor/dp/timing
"""

import argparse
import re
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

FPS = 20  # control steps per second
GROUPS = [("Dropped object", ("dropped",)), ("Tipped over", ("tipped",)), ("Never grasped", ("never_grasped", "never_contacted")),
          ("Stopped early", ("ended_early", "stopped_short")), ("Too slow or stuck", ("slow", "stuck", "unstable"))]
METHODS = [("Ours", "ours", "forward_mil"), ("SAFE (LSTM)", "safe", "safe_lstm"), ("SAFE (MLP)", "safe", "safe_mlp"),
           ("Embedding (Mahalanobis)", "embedding", "mahalanobis"), ("Embedding (kNN, cosine)", "embedding", "knn_cosine"),
           ("Embedding (kNN, Euclidean)", "embedding", "knn_euclid"), ("Embedding (PCA-KMeans)", "embedding", "pca_kmeans"),
           ("FAIL-Detect (RND)", "fail_detect", "rnd"),
           ("FAIL-Detect (logpZO)", "fail_detect", "logpzo"), ("FIPER (RND-OE)", "fiper", "rnd_oe"), ("P²", "p2", "p2")]


def group(failure_type):
    for name, keys in GROUPS:  # tipped before stopped early: "stopped_short-tipped" is a tip
        if failure_type and any(k in failure_type for k in keys):
            return name
    return None


def key(episode_id):
    """Machine-independent id: from the dataset folder on (<policy>_dataset/..., _demos/..., _calibration/...)."""
    m = re.search(r"[a-z0-9]+_(dataset|demos|calibration)/.*", episode_id)
    return m.group(0) if m else episode_id


def runs(args, folder, head):
    """(rows, roles) per seed of one method's general model."""
    root = args.ours if folder == "ours" else args.baselines / folder
    out = []
    for results in sorted(glob.glob(f"{root}/general/seed_*/results.json")):
        roles = {key(e["id"]): e["role"] for e in json.load(open(Path(results).parent / "protocol.json"))["episodes"]}
        rows = json.load(open(results))["consistency"][0]["methods"][head]["scores"]["test"]
        out.append([r for r in rows if roles.get(key(r["id"])) == "eval"])
    return out


def online(r):
    """Score sequence available while the episode runs: the window scores, or for an attention head (rows with
    `logits`) its bag over the windows so far, sum_{tau <= t} softmax(logits_{:t})_tau s_tau (causal)."""
    w = np.asarray(r["window"])
    if not r.get("logits"):
        return w
    a = np.exp(np.asarray(r["logits"]) - np.max(r["logits"]))
    return np.cumsum(a * w) / np.cumsum(a)


def alarms(rows):
    """Per evaluation failure: (task, id, onset, alarm step or None), thresholds per task from its successes."""
    task = lambda r: key(r["id"]).split("/")[1]
    out = []
    for t in sorted({task(r) for r in rows}):
        mine = [r for r in rows if task(r) == t]
        tau = np.quantile([online(r).max() for r in mine if not r["failed"]], 0.95)
        for r in mine:
            if r["failed"]:
                hit = next((s for s, w in zip(r["time"], online(r)) if w > tau), None)
                out.append((t, key(r["id"]), r["onset"], hit))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ours", type=Path, default=Path("outputs/monitor/dp"))
    parser.add_argument("--baselines", type=Path, default=Path("outputs/monitor/dp/baselines_general"))
    parser.add_argument("--annotations", type=Path, default=Path("outputs/dp_dataset/annotations.json"))
    parser.add_argument("--out", type=Path, default=Path("outputs/monitor/dp/timing"))
    args = parser.parse_args()
    notes = json.loads(args.annotations.read_text())
    report = {}
    for label, folder, head in METHODS:
        events = [a for seed_rows in runs(args, folder, head) for a in alarms(seed_rows)]
        caught = [e for e in events if e[3] is not None]
        delays = [(e[3] - e[2]) / FPS for e in caught if e[2] is not None]
        types = defaultdict(list)
        for e in events:
            types[group(notes.get(e[1].split("/", 1)[1], {}).get("failure_type"))].append(e[3] is not None)
        report[label] = dict(failures=len(events), caught=len(caught) / len(events),
                             median_delay_s=float(np.median(delays)) if delays else None,
                             early=float(np.mean([d < 0 for d in delays])) if delays else None,
                             by_type={g: (float(np.mean(v)), len(v)) for g, v in types.items() if g})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "timing.json").write_text(json.dumps(report, indent=1))
    names = [g for g, _ in GROUPS]
    lines = ["| Monitor | caught | median delay (s) | alarmed before onset | " + " | ".join(names) + " |",
             "|---|---|---|---|" + "---|" * len(names)]
    for label, r in report.items():
        lines.append(f"| {label} | {100 * r['caught']:.1f} % | {r['median_delay_s']:+.1f} | {100 * r['early']:.0f} % | "
                     + " | ".join(f"{100 * r['by_type'][g][0]:.0f} %" if g in r["by_type"] else "--" for g in names) + " |")
    counts = next(iter(report.values()))["by_type"]
    lines.append("")
    lines.append("Failures per group (all seeds): " + ", ".join(f"{g} {counts[g][1]}" for g in names if g in counts))
    (args.out / "timing.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
