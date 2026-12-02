"""Showcase videos of the failure monitor: one per task, the three camera views of an evaluation failure with the
monitor's score over time below them, for the per-task model and the general model (run_split results).

Per task, the best seed of each model (highest evaluation AUROC) is used. The alarm threshold of a model is set so that
5 % of the evaluation successes raise an alarm (on their highest window score); the episode shown is an evaluation
failure both models catch, preferring the alarm closest to (and not long before) the annotated onset. The video plays
the episode's kept range (annotator cut) with a playhead on the score plot, the annotated onset, and a red banner from
the moment each model raises its alarm.

    python -m monitor.showcase --results outputs/monitor/dp --out outputs/showcase/dp_monitor
"""

import argparse
import glob
import json
from pathlib import Path

import imageio.v2 as iio
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TASKS = ["pour_marbles", "nest_cups", "sort_then_stack", "load_drawer_and_close", "put_blocks_in_bin", "carry_stack_to_shelf"]
TITLES = {"pour_marbles": "Pour marbles", "nest_cups": "Nest cups", "sort_then_stack": "Sort then stack",
          "load_drawer_and_close": "Load drawer and close", "put_blocks_in_bin": "Put blocks in bin",
          "carry_stack_to_shelf": "Carry stack to shelf"}
HEAD = "forward_mil"
W, H, FPS = 1920, 1080, 20
COLORS = {"per-task": "#4f8cff", "general": "#f5a524"}


def font(size, bold=False):
    for name in ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",):
        for root in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/TTF"):
            if Path(root, name).exists():
                return ImageFont.truetype(str(Path(root, name)), size)
    return ImageFont.load_default()


def rows_of(path, task):
    """The task's evaluation rows (role `eval` in the run's protocol.json) of a run_split results.json."""
    roles = {e["id"]: e["role"] for e in json.load(open(Path(path).parent / "protocol.json"))["episodes"]}
    methods = json.load(open(path))["consistency"][0]["methods"][HEAD]["scores"]["test"]
    return [r for r in methods if f"/{task}/" in r["id"] and roles.get(r["id"]) == "eval"]


def best(files, key):
    return max(files, key=lambda f: json.load(open(Path(f).parent / "summary.json")).get(key, {}).get("eval_auroc", -1))


def threshold(rows):
    """95th percentile of the evaluation successes' highest window score (5 % false alarms)."""
    return float(np.quantile([max(r["window"]) for r in rows if not r["failed"]], 0.95))


def alarm(row, tau):
    """Control step of the first window above tau, or None."""
    above = [t for t, s in zip(row["time"], row["window"]) if s > tau]
    return above[0] if above else None


def plot_image(curves, steps, onset, taus, width, height):
    """Static score plot; returns the RGB image and the pixel x of control steps 0 and `steps`."""
    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100, facecolor="#0f1115")
    ax = fig.add_axes([0.06, 0.2, 0.92, 0.7], facecolor="#0f1115")
    for name, (t, s) in curves.items():
        ax.plot(np.asarray(t) / FPS, s, color=COLORS[name], lw=3, label=f"{name} monitor")
        ax.axhline(taus[name], color=COLORS[name], lw=1.2, ls="--", alpha=0.7)
    if onset is not None:
        ax.axvline(onset / FPS, color="#ff6b6b", lw=2, ls=":")
        ax.text(onset / FPS, 1.04, " failure onset (annotated)", color="#ff6b6b", fontsize=13, va="bottom")
    ax.set_xlim(0, steps / FPS)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("time (s)", color="#c9ced8", fontsize=14)
    ax.set_ylabel("failure score", color="#c9ced8", fontsize=14)
    ax.tick_params(colors="#8b93a5", labelsize=12)
    for side in ax.spines.values():
        side.set_color("#2a2f3a")
    ax.legend(loc="upper left", frameon=False, labelcolor="#e7e9ee", fontsize=13)
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    x0, x1 = ax.transData.transform([(0, 0), (steps / FPS, 0)])[:, 0]
    plt.close(fig)
    return image, x0, x1


def render(task, row, general_row, taus, annotations, out):
    video = Path(row["id"]).parent / "videos" / f"episode_{row['id'].rsplit('_', 1)[1]}.mp4"
    key = row["id"].split("dp_dataset/", 1)[1]
    note = annotations.get(key, {})
    frames = iio.mimread(video, memtest=False)
    start, end = note.get("start_step") or 0, min(note.get("end_step") or len(frames), len(frames))
    onset = row["onset"]
    curves = {"per-task": (row["time"], row["window"]), "general": (general_row["time"], general_row["window"])}
    alarms = {"per-task": alarm(row, taus["per-task"]), "general": alarm(general_row, taus["general"])}
    cams_h = 470
    plot, x0, x1 = plot_image(curves, end, onset, taus, W - 80, H - cams_h - 170)
    title_font, small, banner_font = font(40, True), font(22), font(30, True)
    writer = iio.get_writer(out, fps=FPS, codec="libx264", quality=8, macro_block_size=1)
    for t in range(start, end):
        canvas = Image.new("RGB", (W, H), "#0f1115")
        cams = Image.fromarray(frames[t])
        cams = cams.resize((int(cams.width * cams_h / cams.height), cams_h), Image.LANCZOS)
        if cams.width > W - 80:
            cams = cams.resize((W - 80, int(cams.height * (W - 80) / cams.width)), Image.LANCZOS)
        canvas.paste(cams, ((W - cams.width) // 2, 110))
        p = plot.copy()
        x = int(x0 + (x1 - x0) * t / end)
        p[:, max(0, x - 1):x + 2] = (231, 233, 238)
        canvas.paste(Image.fromarray(p), (40, H - p.shape[0] - 20))
        d = ImageDraw.Draw(canvas)
        d.text((40, 30), f"{TITLES[task]} — failure monitor on Diffusion Policy", font=title_font, fill="#e7e9ee")
        labels = ["front", "wrist", "external"]
        for j, name in enumerate(labels):
            d.text(((W - cams.width) // 2 + 10 + j * cams.width // 3, 115), name, font=small, fill="#e7e9ee")
        d.text((W - 260, 45), f"t = {t / FPS:5.1f} s", font=small, fill="#8b93a5")
        fired = [n for n, a in alarms.items() if a is not None and t >= a]
        if fired:
            text = "FAILURE DETECTED  ·  " + " + ".join(f"{n} monitor" for n in fired)
            d.rectangle([0, 100, W, 106], fill="#ff4d4f")
            box = d.textbbox((0, 0), text, font=banner_font)
            bx = (W - (box[2] - box[0])) // 2
            d.rounded_rectangle([bx - 24, 110 + cams_h - 70, bx + box[2] - box[0] + 24, 110 + cams_h - 18], 12, fill="#ff4d4f")
            d.text((bx, 110 + cams_h - 64), text, font=banner_font, fill="#ffffff")
        writer.append_data(np.asarray(canvas))
    writer.close()
    return alarms


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("outputs/monitor/dp"))
    parser.add_argument("--annotations", type=Path, default=Path("outputs/dp_dataset/annotations.json"))
    parser.add_argument("--out", type=Path, default=Path("outputs/showcase/dp_monitor"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    annotations = json.loads(args.annotations.read_text())
    general_files = sorted(glob.glob(f"{args.results}/general/seed_*/results.json"))
    report = {}
    for task in TASKS:
        own = best(sorted(glob.glob(f"{args.results}/seeds/{task}/seed_*/results.json")), HEAD)
        gen = best(general_files, f"{HEAD} [{task}]")
        rows, grows = rows_of(own, task), rows_of(gen, task)
        evaluation = lambda rs, ids: [r for r in rs if r["id"] in ids]
        ids = {r["id"] for r in rows} & {r["id"] for r in grows}
        rows, grows = evaluation(rows, ids), {r["id"]: r for r in evaluation(grows, ids)}
        taus = {"per-task": threshold(rows), "general": threshold(list(grows.values()))}
        candidates = []
        for r in rows:
            if not r["failed"] or r["onset"] is None:
                continue
            a, g = alarm(r, taus["per-task"]), alarm(grows[r["id"]], taus["general"])
            if a is None or g is None:
                continue
            lead = r["onset"] - max(a, g)  # positive: both alarms before the onset
            candidates.append((abs(lead) if lead > -2 * FPS and lead < 4 * FPS else 1e6 + abs(lead), r))
        if not candidates:
            print(f"{task}: no evaluation failure caught by both models")
            continue
        _, row = min(candidates, key=lambda c: c[0])
        out = args.out / f"{task}.mp4"
        alarms = render(task, row, grows[row["id"]], taus, annotations, out)
        report[task] = dict(episode=row["id"], onset=row["onset"], alarms=alarms, per_task_results=own, general_results=gen)
        print(f"{task}: {out} (onset {row['onset']}, alarms {alarms})", flush=True)
    (args.out / "showcase.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
