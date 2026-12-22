"""The mazes into the loader's store format (saccade/data.py): one shard per raw batch, one episode per maze, with each frame's
geometry (space.py) in place of a position. Raw batches 0-1 monitor, 2-5 DEV, 6-9 FINAL, the rest TRAIN: whole mazes.

    PYTHONPATH=<this folder> python convert.py            # converts what exists, writes the manifest; run again to extend
"""
import hashlib, json, os
from pathlib import Path

import numpy as np
import torch

from saccade import space as SP

RAW = Path.home() / ".cache/saccade_runs/20261222_maze_3d/raw"
STORE = Path(__file__).resolve().parents[3] / "artifacts/maze_v1"
FOCAL, CENTRE = 32 / np.tan(np.radians(40)), 32.                         # the official 64 x 64 image, 80 degrees; cropped to 63


def main():
    STORE.mkdir(exist_ok=True)
    shards = []
    for raw in sorted(RAW.glob("raw-?????.npz")):
        g = int(raw.stem[4:])
        path, split = STORE / f"shard-{g:06d}.pt", "monitor" if g < 2 else "dev" if g < 6 else "final" if g < 10 else "train"
        if not path.exists():
            a, episodes = np.load(raw), []
            for j in range(24):
                q = lambda k: a[f"{j}_{k}"]
                T = len(q("action"))
                geometry = SP.camera(q("cam").astype(np.float64), q("rot").reshape(-1, 3, 3), q("depth").reshape(T + 1, 81).astype(np.float64), FOCAL, CENTRE, 7)
                no = torch.zeros(T, dtype=torch.bool)
                episodes.append(dict(observations=torch.from_numpy(q("image")), actions_taken=torch.from_numpy(q("action").astype(np.int64)),
                                     rewards=torch.from_numpy(q("reward")), terminated=no, truncated=no.clone(), geometry=torch.from_numpy(geometry),
                                     layout=torch.from_numpy(q("layout")), targets=torch.from_numpy(q("targets")), size=int(q("size")),
                                     epsilon=float(q("eps")), split=split, episode_id=f"maze-v1:{g}:{j}"))
            torch.save({"format": "d4mj_episode_store_v1", "episodes": episodes}, path.with_suffix(".partial"))
            os.replace(path.with_suffix(".partial"), path)
        with open(path, "rb") as f:
            shards.append(dict(file=path.name, sha256=hashlib.file_digest(f, "sha256").hexdigest(), split=split, episodes=24))
    (STORE / "manifest.json").write_text(json.dumps(dict(format="d4mj_episode_store_v1", kind="maze_v1", shards=shards), indent=1) + "\n")
    print(len(shards), "shards")


if __name__ == "__main__":
    main()
