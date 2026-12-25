"""The mazes into the loader's store format (saccade/data.py): one shard per raw batch, one episode per maze, with each frame's
geometry (space.py) in place of a position. Raw batches 0-1 monitor, 2-5 DEV, 6-9 FINAL, 10-129
TRAIN, 130-131 whole turns, 132-141 probes: whole mazes.
The whole corpus or nothing: every one of the BATCHES must be there, whole, in both sizes, before a manifest is written (Codex,
20261222_launch_review: a lost worker's share would have trained in silence).

    PYTHONPATH=<this folder> python -P convert.py            # exits with what is missing, or writes the manifest
    PYTHONPATH=<this folder> python -P convert.py --partial  # smoke tests: what exists
"""
import collections, hashlib, json, os, sys
from pathlib import Path

import numpy as np
import torch

from saccade import space as SP

RAW = Path.home() / ".cache/saccade_runs/20261223_maze_judge/raw"      # the second form: a clean picture, the prompt apart
STORE = Path(__file__).resolve().parents[3] / "artifacts/maze_v2"
BATCHES, MAZES, STEPS = 142, 24, 1000
EXPECTED = {"train": 2880, "monitor": 48, "dev": 96, "final": 96, "turns": 48, "probe": 240}
FOCAL, CENTRE = 32 / np.tan(np.radians(40)), 32.                         # the official 64 x 64 image, 80 degrees; cropped to 63


def main():
    partial = "--partial" in sys.argv
    missing = [g for g in range(BATCHES) if not (RAW / f"raw-{g:05d}.npz").exists()]
    if not partial and (missing or list(RAW.glob("*.tmp.npz"))):
        sys.exit(f"HOLD: the maze corpus is incomplete: {len(missing)} of {BATCHES} batches missing {missing[:20]}, or one is still being written")
    STORE.mkdir(exist_ok=True)
    shards = []
    for raw in sorted(RAW.glob("raw-?????.npz")):
        g = int(raw.stem[4:])
        path, split = STORE / f"shard-{g:06d}.pt", "monitor" if g < 2 else "dev" if g < 6 else "final" if g < 10 else "train" if g < 130 else "turns" if g < 132 else "probe"
        if not path.exists() or path.stat().st_mtime < raw.stat().st_mtime:
            a, episodes = np.load(raw), []
            for j in range(24):
                q = lambda k: a[f"{j}_{k}"]
                T = len(q("action"))
                geometry = SP.camera(q("cam").astype(np.float64), q("rot").reshape(-1, 3, 3), q("depth").reshape(T + 1, 81).astype(np.float64), FOCAL, CENTRE, 7)
                no = torch.zeros(T, dtype=torch.bool)
                episodes.append(dict(observations=torch.from_numpy(q("image")), actions_taken=torch.from_numpy(q("action").astype(np.int64)),
                                     rewards=torch.from_numpy(q("reward")), terminated=no, truncated=no.clone(), geometry=torch.from_numpy(geometry),
                                     asked=torch.from_numpy(q("colours")[q("goal")]), size=int(q("size")), split=split, episode_id=f"maze-v2:{g}:{j}"))
            torch.save({"format": "d4mj_episode_store_v1", "episodes": episodes}, path.with_suffix(".partial"))
            os.replace(path.with_suffix(".partial"), path)
        eps = torch.load(path, weights_only=False, mmap=True)["episodes"]
        whole = [e["split"] == split and len(e["actions_taken"]) == STEPS and e["observations"].shape == (STEPS + 1, 63, 63, 4) and
                 e["geometry"].shape == (STEPS + 1, SP.SIZE) and bool(torch.isfinite(e["geometry"]).all()) and e["size"] == (9 if (g + j) % 2 == 0 else 15)
                 for j, e in enumerate(eps)]
        if len(whole) != MAZES or not all(whole):
            sys.exit(f"HOLD: shard {g} is not {MAZES} whole mazes: {[j for j, ok in enumerate(whole) if not ok]}")
        with open(path, "rb") as f:
            shards.append(dict(file=path.name, sha256=hashlib.file_digest(f, "sha256").hexdigest(), split=split, episodes=24))
    count = collections.Counter()
    for s in shards:
        count[s["split"]] += s["episodes"]
    if not partial and dict(count) != EXPECTED:
        sys.exit(f"HOLD: splits {dict(count)}, expected {EXPECTED}")
    (STORE / "manifest.json").write_text(json.dumps(dict(format="d4mj_episode_store_v1", kind="maze_v2", shards=shards), indent=1) + "\n")
    print(len(shards), "shards", dict(count))


if __name__ == "__main__":
    main()
