"""For every place the judge calls a long return: each earlier frame that showed it whole, and which of the 49 looks would have covered it there.
By the judge's own geometry (panel.py). No model.
    for i in 0 1 2 3; do ~/.cache/sims/memory-maze-venv/bin/python sightings.py $i 4 & done        # -> OUT/sightings-i.npz"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20261223_maze_judge"))
import collect as C
import panel as P

OUT = Path.home() / ".cache/saccade_runs/20261224_looks_pay_later"
part, parts = int(sys.argv[1]), int(sys.argv[2])
p = np.load(P.OUT / "dev.npz")
CENTRE = np.stack(np.meshgrid(np.arange(1, 8), np.arange(1, 8), indexing="ij"), -1).reshape(49, 2)
out = {k: [] for k in ("row", "t", "covered", "far", "now")}
for n in range(part, len(p["mazes"]), parts):
    g, j = p["mazes"][n]
    raw = np.load(C.RAW / f"raw-{g:05d}.npz")
    cam, rot, z = raw[f"{j}_cam"], raw[f"{j}_rot"].reshape(-1, 3, 3), P.scene(g, j)[0]
    on = np.flatnonzero((p["cell_maze"] == n) & (p["cell_label"] == P.RETURN))
    for t in np.unique(p["cell_t"][on]).astype(int):
        r = on[p["cell_t"][on] == t]
        x, geom, _ = P.surface(z, cam[t], rot[t], (p["cell_cell"][r][:, None] * 9 + np.arange(9)).ravel())
        seen, px = P.in_view(z, cam[:t], rot[:t], x, geom)
        nine, middle = seen.reshape(t, len(r), 9), x.reshape(len(r), 9, 3).mean(1)
        s, i = np.nonzero(nine.sum(-1) >= P.ENOUGH)
        cell = (px // 7).reshape(t, len(r), 9, 2)[s, i]
        inside = (np.abs(cell[:, None] - CENTRE[None, :, None]).max(-1) <= 1) & nine[s, i][:, None]
        for k, v in zip(out, (r[i], s, inside.sum(-1) >= P.ENOUGH, np.linalg.norm(middle[i] - cam[s], axis=1), np.linalg.norm(middle[i] - cam[t], axis=1))):
            out[k].append(v)
    z.env.close()
np.savez(OUT / f"sightings-{part}.npz", **{k: np.concatenate(v) for k, v in out.items()})
