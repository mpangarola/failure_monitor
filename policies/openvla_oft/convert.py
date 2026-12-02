"""FR3 LeRobot dataset -> OpenVLA-OFT training arrays: per frame the episode, frame, prompt, the state as
[xyz, 6D rotation, width] and the anchored 10-step action chunk, plus their statistics (dataset_statistics.json;
training and inference normalize by its min and max, OFT's BOUNDS). Videos stay in the LeRobot dataset; runs in an
environment with pandas (e.g. openpi's).

    python -m policies.openvla_oft.convert demos/lerobot/fr3/bench7nd_train demos/openvla_oft/fr3_bench7nd_train
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from policies.cartesian import model_state
from policies.common import episodes, q99_stats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="FR3 LeRobot dataset root")
    parser.add_argument("out", type=Path, help="its name is the OFT dataset name (un-normalization key)")
    parser.add_argument("--exports", type=Path, nargs="+", help="original Oopsie directories for trimmed episodes")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists")
    dataset, _, split = args.source.name.rpartition("_")
    manifest = args.source.parent / dataset / "split_manifest.json"
    if manifest.is_file() and any(r["split"] == split and r["start"] for r in json.loads(manifest.read_text())):
        if not args.exports:
            parser.error("The source contains trimmed episodes. Supply --exports with their original Oopsie directories.")
        from policies.openvla_oft.restore_prefixes import restore

        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
            intermediate = Path(tmp) / "converted"
            convert(args.source, intermediate)
            restore(intermediate, manifest, split, args.exports, args.out)
    else:
        convert(args.source, args.out)


def convert(source, out):
    rows = list(episodes(source))
    prompts = sorted({prompt for _, prompt, _, _ in rows})
    proprio = np.concatenate([model_state(states) for _, _, states, _ in rows]).astype(np.float32)
    chunks = np.concatenate([chunk for *_, chunk in rows]).astype(np.float32)
    out.mkdir(parents=True)
    np.savez(out / "frames.npz", proprio=proprio, chunks=chunks,
             episode=np.concatenate([np.full(len(s), i) for i, _, s, _ in rows]),
             frame=np.concatenate([np.arange(len(s)) for _, _, s, _ in rows]),
             prompt=np.concatenate([np.full(len(s), prompts.index(p)) for _, p, s, _ in rows]),
             prompts=np.array(prompts), source=str(source.resolve()))
    stats = {out.name: {"action": q99_stats(chunks.reshape(-1, chunks.shape[-1])), "proprio": q99_stats(proprio),
                             "num_transitions": len(proprio), "num_trajectories": len(rows)}}
    (out / "dataset_statistics.json").write_text(json.dumps(stats, indent=2))
    print(f"wrote {out}: {len(rows)} episodes, {len(proprio)} frames, {len(prompts)} prompts")


if __name__ == "__main__":
    main()
