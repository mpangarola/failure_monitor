"""Main-table metrics of the general monitors, as the failure-detection papers report them (SAFE, FAIL-Detect, FIPER,
Sentinel, P^2), from finished run_split results (no training). Every method is scored as a live monitor: its episode
score is the highest online score reached while the episode runs (monitor.timing.online; ours: the attention score
over the windows seen so far).
- AUROC: threshold-free, on the episode scores (SAFE, P^2).
- Threshold per task: the 95th percentile of the episode scores of that task's CALIBRATION successes (run_split
  --calibration, 30 per task; older runs: its validation successes), never the evaluation episodes (~5 % false
  alarms, as Sentinel / FAIL-Detect calibrate on successful rollouts).
- TPR: share of evaluation failures flagged; TNR: share of evaluation successes never flagged; balanced accuracy
  (TPR + TNR) / 2 (FAIL-Detect, FIPER, Sentinel).
- Detection time: when a flagged failure is first flagged, as a fraction of its episode (SAFE, FIPER, P^2).
Mean over tasks, then mean +/- std over the split seeds.

    python -m monitor.metrics --out outputs/monitor/dp/metrics
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from monitor.model import auroc
from monitor.timing import METHODS, key, online

QUANTILE = 0.95


def per_seed(results, head):
    roles = {key(e["id"]): e["role"] for e in json.load(open(Path(results).parent / "protocol.json"))["episodes"]}
    m = json.load(open(results))["consistency"][0]["methods"][head]["scores"]
    task = lambda r: key(r["id"]).split("/")[1]
    test = [r for r in m["test"] if roles.get(key(r["id"])) == "eval"]
    calibration = [r for r in m["test"] if roles.get(key(r["id"])) == "calibration"]
    val = calibration or [r for r in m["val"] if not r["failed"]]  # threshold: calibration successes, else validation
    out = {k: [] for k in ("auroc", "tpr", "tnr", "balanced", "detection")}
    for t in sorted({task(r) for r in test}):
        rows = [r for r in test if task(r) == t]
        scores = [online(r) for r in rows]
        y = [r["failed"] for r in rows]
        tau = np.quantile([online(r).max() for r in val if task(r) == t], QUANTILE)
        flagged = [s.max() > tau for s in scores]
        tpr = np.mean([f for f, failed in zip(flagged, y) if failed])
        tnr = np.mean([not f for f, failed in zip(flagged, y) if not failed])
        times = [r["time"][int(np.argmax(s > tau))] / r["steps"] for r, s, f, failed in zip(rows, scores, flagged, y)
                 if failed and f]
        out["auroc"].append(auroc([s.max() for s in scores], y))
        out["tpr"].append(tpr), out["tnr"].append(tnr), out["balanced"].append((tpr + tnr) / 2)
        out["detection"].append(np.mean(times) if times else np.nan)
    return {k: float(np.nanmean(v)) for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ours", type=Path, default=Path("outputs/monitor/dp"))
    parser.add_argument("--baselines", type=Path, default=Path("outputs/monitor/dp/baselines_general"))
    parser.add_argument("--out", type=Path, default=Path("outputs/monitor/dp/metrics"))
    args = parser.parse_args()
    report = {}
    for label, folder, head in METHODS:
        root = args.ours if folder == "ours" else args.baselines / folder
        seeds = [per_seed(f, head) for f in sorted(glob.glob(f"{root}/general/seed_*/results.json"))]
        report[label] = {k: (float(np.mean([s[k] for s in seeds])), float(np.std([s[k] for s in seeds])))
                         for k in seeds[0]} | {"seeds": len(seeds)}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=1))
    lines = ["| Monitor | AUROC | TPR | TNR | Balanced acc. | Detection time (fraction of episode) |", "|---|---|---|---|---|---|"]
    for label, r in report.items():
        lines.append(f"| {label} | " + " | ".join(f"{100 * r[k][0]:.1f} ± {100 * r[k][1]:.1f}" for k in
                                                   ("auroc", "tpr", "tnr", "balanced")) + f" | {r['detection'][0]:.2f} |")
    (args.out / "metrics.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
