"""Which failed rollouts are clearly visible failures (user rule 2026-11-25): a dropped object, an object placed off
its target, an object knocked or tipped over, or one fallen off the table. Stopping short, never reaching, slowness and
time limits never count. Reads a recording's episodes.json (policies.evaluate, with --visible-events for the
knocked / fallen / wrong-object watch) and gives each episode its visible events with their onset steps.

    python -m monitor.visible_failures runs/failgen/pilot          # counts per recording folder
"""

import argparse
import collections
import json
from pathlib import Path

# task -> (failure reason that is visible, or final_<onset key> >= 0); every task also has knocked / fell
TASK_EVENTS = {
    # sort's own `tipped` is any brief tilt of the dragged cube (latched): not used; a real tip-over is `knocked`
    # `unstable`: the top cube placed, then lying off the base (beside the stack)
    "sort_then_stack": {"reasons": ("dropped", "disturbed", "unstable"), "onsets": ()},
    "load_drawer_and_close": {"reasons": (), "onsets": ("block_dropped_onset_step", "lost_contents_onset_step")},
    "put_blocks_in_bin": {"reasons": (), "onsets": ("drop_step",)},
    "nest_cups": {"reasons": (), "onsets": ("cup_tipped_onset_step",)},
    # pour: a marble resting outside both cups, or a cup tipped over; carry: the loose cube off the box for good
    "pour_marbles": {"reasons": (), "onsets": ("failure_onset_step",)},
    "carry_stack_to_shelf": {"reasons": (), "onsets": ("failure_onset_step",)},
}
NAMES = {("pour_marbles", "failure_onset_step"): "spilled", ("carry_stack_to_shelf", "failure_onset_step"): "cube_fell"}
ALL_TASKS = ("knocked_step", "fell_step", "wrong_object_step")


def visible_events(task, episode):
    """{event: onset step or None} of an episode's visible failure events (empty for successes)."""
    if episode["success"]:
        return {}
    spec = TASK_EVENTS.get(task, {"reasons": (), "onsets": ()})
    events = {reason: None for reason in spec["reasons"] if reason in episode.get("failure_reasons", [])}
    for key in (*spec["onsets"], *ALL_TASKS):
        step = episode.get(f"final_{key}", -1)
        if step is not None and step >= 0:
            events[NAMES.get((task, key), key.removesuffix("_onset_step").removesuffix("_step"))] = int(step)
    return events


def summarize(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    task = manifest["metadata"]["task"]
    episodes = json.loads((directory / "episodes.json").read_text())
    kinds = collections.Counter()
    for e in episodes:
        events = visible_events(task, e)
        kinds["success" if e["success"] else "visible" if events else "not visible"] += 1
        for name in events:
            kinds[f"  {name}"] += 1
    return task, len(episodes), kinds


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", type=Path, nargs="+")
    args = parser.parse_args()
    for root in args.roots:
        for manifest in sorted(root.rglob("manifest.json")):
            if (manifest.parent / "episodes.json").exists():
                task, n, kinds = summarize(manifest.parent)
                print(f"{manifest.parent.relative_to(root)} ({task}, {n}): visible {kinds['visible']}, "
                      f"not visible {kinds['not visible']}, success {kinds['success']}; "
                      + ", ".join(f"{k.strip()} {v}" for k, v in sorted(kinds.items()) if k.startswith("  ")))


if __name__ == "__main__":
    main()
