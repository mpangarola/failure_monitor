"""Local video annotator for policy rollouts: immutable source videos, one sidecar annotations.json at the root.

Point it at a dataset (e.g. dp_dataset, one task folder, or a single recording) and open http://127.0.0.1:8767.
Every folder with a manifest.json below the root is a recording; split.json (made by split.py, in the task folder)
and injections.json add the suggested label, failure type and failure step and the injected release step.
Keyboard-first (press ? in the page); each episode saves verdict, failure type, onset, the kept range [start_step,
end_step) (frames outside it are cut: never used for training or evaluation), notes and exclusion.

    python -m monitor.annotate dp_dataset --port 8767
"""
import argparse
import json
from pathlib import Path

from flask import Flask, jsonify, request, send_file

HTML = Path(__file__).with_name("annotate.html")
VERDICTS = ("failure", "success", "suboptimal")


def nearest(directory, name, root):
    """The closest file `name` in `directory` or a parent up to `root`, or None."""
    for parent in (directory, *directory.parents):
        if (parent / name).is_file():
            return parent / name
        if parent == root:
            return None
    return None


def load_episodes(root):
    """Every filmed episode below `root`, keyed by its id (recording folder relative to the root + episode id)."""
    root = root.resolve()
    rows, splits = {}, {}
    for path in sorted(root.rglob("manifest.json")):
        folder = path.parent
        m = json.loads(path.read_text())
        relative = folder.relative_to(root).as_posix()
        details = json.loads((folder / "episodes.json").read_text()) if (folder / "episodes.json").exists() else []
        injected = json.loads((folder / "injections.json").read_text()) if (folder / "injections.json").exists() else {}
        split_path = nearest(folder, "split.json", root)
        task_root = split_path.parent if split_path else root
        if split_path and split_path not in splits:
            splits[split_path] = {(r["dir"], r["episode"]): r for r in json.loads(split_path.read_text())}
        suggestions = splits.get(split_path, {})
        for index, e in enumerate(m["episodes"]):
            if not e.get("video"):
                continue
            video = Path(e["video"])
            if not video.is_absolute():
                video = folder / video
            if not video.exists():
                continue
            identity = e["episode_id"] if relative == "." else f"{relative}/{e['episode_id']}"
            hint = suggestions.get((folder.relative_to(task_root).as_posix(), e["episode_id"]), {})
            if hint.get("label") == "sim_fault":
                continue  # a physics blow-up (split.py): not shown, never annotated or used
            detail = details[index] if index < len(details) else {}
            onset = hint.get("failure_step", detail.get("final_failure_onset_step"))
            parts = relative.split("/") if relative != "." else [""]
            rows[identity] = {
                **{k: e[k] for k in ("episode_id", "success", "steps", "seed", "outcome") if k in e},
                "id": identity, "fps": m["control_hz"], "path": video.resolve(),
                "task": task_root.name,
                "kind": hint.get("kind", parts[-2] if len(parts) > 1 else parts[0]),
                "label": hint.get("label", "success" if e["success"] else "failure"),
                "split_name": hint.get("split"), "failure_type": hint.get("failure_type"),
                "failure_step": None if e["success"] or onset is None or onset < 0 else int(onset),
                "injection_step": injected.get(str(e.get("seed"))),
                "split": parts[0] if parts[0] else "evaluation",
                "merged_id": e["episode_id"] if relative == "." else folder.name + "_" + e["episode_id"],
            }
    return rows


def create_app(root, annotations):
    app = Flask(__name__)
    cache = {}

    def episodes():
        if "rows" not in cache:
            cache["rows"] = load_episodes(root)
        return cache["rows"]

    def saved():
        return json.loads(annotations.read_text()) if annotations.exists() else {}

    @app.get("/")
    def index():
        return HTML.read_text()

    @app.get("/episodes")
    def list_episodes():
        return jsonify([{k: v for k, v in e.items() if k != "path"} for e in episodes().values()])

    @app.get("/video/<path:identity>")
    def video(identity):
        row = episodes().get(identity)
        if row is None:
            return "Unknown episode", 404
        return send_file(row["path"], conditional=True, max_age=3600)

    @app.get("/annotations")
    def get_annotations():
        return jsonify(saved())

    @app.post("/annotations/<path:identity>")
    def update(identity):
        row = episodes().get(identity)
        if row is None:
            return "Unknown episode", 404
        data = request.get_json()
        verdict = data.get("verdict") or ("success" if row["success"] else "failure")
        onset, start, end = data.get("onset_step"), data.get("start_step") or 0, data.get("end_step")
        if end is None:
            end = row["steps"]
        if verdict not in VERDICTS:
            return f"Verdict must be one of {VERDICTS}", 400
        if type(end) != int or not 0 < end <= row["steps"]:
            return "Invalid cutoff", 400
        if onset is not None and (type(onset) != int or not 0 <= onset < end):
            return "Onset must be before cutoff", 400
        if type(start) != int or not 0 <= start < end or (onset is not None and start > onset):
            return "The cut start must come before the onset and the cutoff", 400
        if row["success"] and (onset is not None or verdict == "failure"):
            return "Successful episodes cannot have failure onset", 400
        if row["success"] and end != row["steps"]:
            return "Keep successful episodes through their success outcome", 400
        if verdict != "failure" and onset is not None:
            return "Only failures have an onset", 400
        value = {k: data.get(k) for k in ("notes", "reviewed", "exclude", "failure_type")}
        value.update(verdict=verdict, onset_step=onset, start_step=start, end_step=end, original_steps=row["steps"], success=row["success"],
                     merged_id=row["merged_id"], split=row["split"])
        rows = saved()
        rows[identity] = value
        annotations.parent.mkdir(parents=True, exist_ok=True)
        temp = annotations.with_suffix(".tmp")
        temp.write_text(json.dumps(rows, indent=2))
        temp.replace(annotations)
        return jsonify(value)

    return app


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    p.add_argument("--port", type=int, default=8767)
    a = p.parse_args()
    create_app(a.root, a.root / "annotations.json").run(host="127.0.0.1", port=a.port, threaded=True)


if __name__ == "__main__":
    main()
