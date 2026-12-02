"""95 % confidence intervals for the main table (monitor/metrics.py) by a paired bootstrap over evaluation episodes.

Each resample draws, independently in every task of every split seed, the task's 20 evaluation failures and 20
evaluation successes with replacement; the same draw is used for every method (paired), the thresholds stay the ones
set on the validation successes, and a metric is averaged over tasks and seeds exactly as in the table. Reported: each
method's interval, and the interval of ours minus each baseline (a lead is significant when its interval excludes 0).
Catch (failures caught at 5 % false alarms) sets its threshold inside each resample, on the drawn evaluation successes.
With --benchmark, every method is read from that monitor.benchmark output (<dir>/<method>/general/seed_*), with the
ablations of ours (ABLATIONS; a folder may point to another benchmark output, e.g. the --success-scores run).

    python -m monitor.bootstrap --out outputs/monitor/dp/metrics
    python -m monitor.bootstrap --benchmark outputs/benchmark/dp_final --out outputs/benchmark/dp_final/bootstrap
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from monitor.timing import METHODS, key, online

QUANTILE, B = 0.95, 1000
SAMPLED = [("STAC", "stac", "stac"), ("Action uncertainty", "uncertainty", "cluster_entropy")]
ABLATIONS = [("Ours w/o world model", "ours", "vlm_mil"), ("Ours, residual only", "ours", "forward_residual_mil"),
             ("Ours, kNN head", "ours", "forward_knn"),
             ("Ours, success-only", "../dp_novelty/ours", "forward_novelty"),
             ("Ours, MIL + novelty", "../dp_novelty/ours", "forward_mil+novelty")]


def load(results, head):
    """{task: (ids, live episode scores, failed, threshold)} of one method and seed."""
    roles = {key(e["id"]): e["role"] for e in json.load(open(Path(results).parent / "protocol.json"))["episodes"]}
    m = json.load(open(results))["consistency"][0]["methods"][head]["scores"]
    task = lambda r: key(r["id"]).split("/")[1]
    test = [r for r in m["test"] if roles.get(key(r["id"])) == "eval"]
    calibration = [r for r in m["test"] if roles.get(key(r["id"])) == "calibration"]
    val = calibration or [r for r in m["val"] if not r["failed"]]  # threshold: calibration successes, else validation
    out = {}
    for t in sorted({task(r) for r in test}):
        rows = sorted((r for r in test if task(r) == t), key=lambda r: key(r["id"]))
        tau = np.quantile([online(r).max() for r in val if task(r) == t], QUANTILE)
        out[t] = ([key(r["id"]) for r in rows], np.array([online(r).max() for r in rows]),
                  np.array([r["failed"] for r in rows]), tau)
    return out


def auroc(scores, failed):
    """Rank AUROC (ties counted half) of each row of scores (resamples x episodes) against fixed labels."""
    pos, neg = scores[:, failed], scores[:, ~failed]
    greater = (pos[:, :, None] > neg[:, None, :]).mean((1, 2))
    ties = (pos[:, :, None] == neg[:, None, :]).mean((1, 2))
    return greater + 0.5 * ties


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ours", type=Path, default=Path("outputs/monitor/dp"))
    parser.add_argument("--baselines", type=Path, default=Path("outputs/monitor/dp/baselines_general"))
    parser.add_argument("--out", type=Path, default=Path("outputs/monitor/dp/metrics"))
    parser.add_argument("--benchmark", type=Path, help="a monitor.benchmark output: every method and the ablations")
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    data = {}
    for label, folder, head in (METHODS + SAMPLED + ABLATIONS if args.benchmark else METHODS):
        root = args.benchmark / folder if args.benchmark else args.ours if folder == "ours" else args.baselines / folder
        runs = sorted(glob.glob(f"{root}/general/seed_*/results.json"))
        if runs:
            data[label] = [load(f, head) for f in runs]
    seeds, tasks = len(data["Ours"]), sorted(data["Ours"][0])
    dist = {label: {m: np.zeros(B) for m in ("auroc", "tpr", "balanced", "catch")} for label in data}
    for s in range(seeds):
        for t in tasks:
            ids, _, failed, _ = data["Ours"][s][t]
            for label in data:  # every method scores the identical evaluation episodes (same split)
                assert data[label][s][t][0] == ids, f"{label}: different evaluation episodes in seed {s}, {t}"
            f_idx, ok_idx = np.flatnonzero(failed), np.flatnonzero(~failed)
            draw = np.concatenate([rng.choice(f_idx, (B, len(f_idx))), rng.choice(ok_idx, (B, len(ok_idx)))], 1)
            labels = failed[draw[0]]  # the same labels in every resample (stratified)
            for label in data:
                _, scores, _, tau = data[label][s][t]
                sc = scores[draw]
                flagged = sc > tau
                tpr, tnr = flagged[:, labels].mean(1), (~flagged[:, ~labels]).mean(1)
                n = seeds * len(tasks)
                dist[label]["auroc"] += auroc(sc, labels) / n
                dist[label]["tpr"] += tpr / n
                dist[label]["balanced"] += (tpr + tnr) / 2 / n
                tau5 = np.quantile(sc[:, ~labels], QUANTILE, axis=1, keepdims=True)  # 5 % false alarms in the draw
                dist[label]["catch"] += (sc[:, labels] > tau5).mean(1) / n
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    report = {label: {m: dict(mean=float(v.mean()), ci=ci(v)) for m, v in d.items()} for label, d in dist.items()}
    diffs = {label: {m: dict(mean=float((dist["Ours"][m] - dist[label][m]).mean()),
                             ci=ci(dist["Ours"][m] - dist[label][m])) for m in dist[label]}
             for label in dist if label != "Ours"}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "bootstrap.json").write_text(json.dumps(dict(intervals=report, ours_minus=diffs), indent=1))
    metrics = ("auroc", "tpr", "balanced", "catch")
    lines = ["| Monitor | AUROC [95 % CI] | TPR [95 % CI] | Bal. acc. [95 % CI] | Catch [95 % CI] |", "|---|---|---|---|---|"]
    fmt = lambda d: f"{100 * d['mean']:.1f} [{100 * d['ci'][0]:.1f}, {100 * d['ci'][1]:.1f}]"
    lines += [f"| {label} | " + " | ".join(fmt(r[m]) for m in metrics) + " |" for label, r in report.items()]
    lines += ["", "| Ours minus | AUROC | TPR | Bal. acc. | Catch |", "|---|---|---|---|---|"]
    sig = lambda d: fmt(d) + (" *" if d["ci"][0] > 0 or d["ci"][1] < 0 else "")
    lines += [f"| {label} | " + " | ".join(sig(r[m]) for m in metrics) + " |" for label, r in diffs.items()]
    lines.append("\n\\* the 95 % interval of the difference excludes 0.")
    (args.out / "bootstrap.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
