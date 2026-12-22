"""The cells, their sightings and their labels, from raw trial mazes (PLAN.md).

    python extract.py G [G ...]          # -> ~/.cache/saccade_runs/20261223_maze_memory_facts/cells-G.npz
"""
import sys
from pathlib import Path

import numpy as np

RAW = Path.home() / ".cache/saccade_runs/20261223_maze_judge/raw"
OUT = Path.home() / ".cache/saccade_runs/20261223_maze_memory_facts"
FOCAL, MID = 32 / np.tan(np.radians(40)), 32.
FRAMES, MOST, WINDOW, KEEP = 24, 96, 4, 25                               # frames per maze; sightings per cell, the newest; the denoiser's window; other cells per frame
at = (7 * np.arange(9)[:, None] + np.array([1, 3, 5])).ravel()
PIXEL = np.stack(np.meshgrid(at, at, indexing="ij"), -1).reshape(9, 3, 9, 3, 2).transpose(0, 2, 1, 3, 4).reshape(729, 2)
RAY = np.stack([(PIXEL[:, 1] + .5 - MID) / FOCAL, -(PIXEL[:, 0] + .5 - MID) / FOCAL, -np.ones(729)], 1)
POOL = np.array([[1, 1, 1, 0, 0, 0, 0], [0, 0, 1, 1, 1, 0, 0], [0, 0, 0, 0, 1, 1, 1]], np.float32) / 3     # what the encoder sees of 7 pixels: 3
NEW, JUST, MIDDLE, RETURN = 1, 2, 3, 4                                   # the judge's labels; 0: none of them


def project(x, cam, rot):
    """World points [n, 3] in cameras [s] -> pixel column and row [s, n], and the distance along the axis."""
    rel = np.einsum("spi,sij->spj", x[None] - cam[:, None], rot)
    w = -rel[..., 2]
    s = np.maximum(w, 1e-6)
    return MID + FOCAL * rel[..., 0] / s, MID - FOCAL * rel[..., 1] / s, w


def labels(cam, rot, code, t):
    """The judge's label of each cell of frame t and its most similar old direction in degrees, from depth images."""
    d = 0.1 * 1000 ** (code[t][PIXEL[:, 0], PIXEL[:, 1]] / 255.)
    solid, x = d < 95, cam[t] + (RAY * d[:, None]) @ rot[t].T
    c, r, w = project(x, cam[:t], rot[:t])
    on = (w > 0.05) & (c >= 0) & (c < 63) & (r >= 0) & (r < 63) & solid
    then = 0.1 * 1000 ** (code[np.arange(t)[:, None], np.where(on, r, 0).astype(int), np.where(on, c, 0).astype(int)] / 255.)
    seen = (on & (np.abs(np.log(then / np.maximum(w, 1e-6))) < 0.08)).reshape(t, 81, 9)
    count, ago = seen.sum(-1), t - np.arange(t)
    top = lambda m: count[m].max(0) if m.any() else np.zeros(81, int)
    old, recent, just = ago >= 65, ago < 65, ago <= 8
    label = np.select([~solid.reshape(81, 9).all(1), count.sum(0) == 0, top(just) >= 5, (top(old) >= 5) & (count[recent].sum(0) == 0),
                       (top(recent) >= 5) & (count[just].sum(0) == 0)], [0, NEW, JUST, RETURN, MIDDLE], 0)
    a, b = x[4::9][None] - cam[:t, None], x[4::9] - cam[t]
    cos = np.einsum("spi,pi->sp", a, b) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-9)
    best = np.where((count >= 5) & old[:, None], cos, -1).max(0)
    return label, np.degrees(np.arccos(np.clip(best, -1, 1)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for g in map(int, sys.argv[1:]):
        raw, rows = np.load(RAW / f"raw-{g:05d}.npz"), []
        for j in range(24):
            rng, q = np.random.default_rng([g, j]), lambda k: raw[f"{j}_{k}"]
            cam, rot, image, depth = q("cam"), q("rot").reshape(-1, 3, 3), q("image"), q("depth").reshape(-1, 81).astype(float)
            code, T = image[..., 3], len(cam)
            small = np.einsum("trhcwk,ih,jw->trcijk", image[..., :3].reshape(T, 9, 7, 9, 7, 3).astype(np.float32), POOL, POOL, optimize=True).reshape(T, 81, 27)
            x = cam[:, None] + np.einsum("tij,cj,tc->tci", rot, RAY[4::9], depth)                 # every stored cell's point
            scan = np.arange(80, T, 8)
            most = sorted(((labels(cam, rot, code, int(t))[0] == RETURN).sum(), int(t)) for t in scan)[::-1][:FRAMES // 2]
            most = [t for _, t in most]
            for t in sorted(most + rng.choice(np.setdiff1d(np.arange(80, T), most), FRAMES - len(most), replace=False).tolist()):
                label, angle = labels(cam, rot, code, t)
                n = t - WINDOW
                c, r, w = project(x[:n].reshape(-1, 3), cam[t:t + 1], rot[t:t + 1])
                c, r, w = c[0] / 7, r[0] / 7, w[0]
                i = np.flatnonzero((w > 0.05) & (c >= 0) & (c < 9) & (r >= 0) & (r < 9) & (depth[:n].ravel() < 99))
                cell, row = (r[i].astype(int) * 9 + c[i].astype(int)), i // 81
                a, b = x[:n].reshape(-1, 3)[i] - cam[t], x[:n].reshape(-1, 3)[i] - cam[row]
                a, b = a / np.linalg.norm(a, axis=1, keepdims=True), b / np.linalg.norm(b, axis=1, keepdims=True)
                fact = np.stack([np.log(t - row), np.log(w[i]), np.log(depth[:n].ravel()[i] / w[i]), c[i] - np.floor(c[i]) - .5, r[i] - np.floor(r[i]) - .5,
                                 (a * b).sum(1), a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], 1).astype(np.float32)
                ask = np.flatnonzero(np.isin(label, (RETURN, MIDDLE)))
                rest = np.flatnonzero(np.isin(label, (JUST, NEW)))
                for k in np.concatenate([ask, rng.permutation(rest)[:KEEP]]):
                    s = np.flatnonzero(cell == k)[-MOST:]
                    if len(s):
                        rows.append((g * 100 + j, t, k, label[k], angle[k], len(s), fact[s], small[row[s], i[s] % 81], small[t, k]))
        F, V = np.zeros((len(rows), MOST, 7), np.float32), np.zeros((len(rows), MOST, 27), np.uint8)
        for z, row in enumerate(rows):
            F[z, :row[5]], V[z, :row[5]] = row[6], np.round(row[7])
        np.savez_compressed(OUT / f"cells-{g:05d}.npz", facts=F, values=V, target=np.stack([r[8] for r in rows]).astype(np.float32),
                            **{k: np.array([r[z] for r in rows]) for z, k in enumerate(("maze", "t", "cell", "label", "angle", "count"))})
        print(g, len(rows), np.bincount([r[3] for r in rows], minlength=5), flush=True)


if __name__ == "__main__":
    main()
