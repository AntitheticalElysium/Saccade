"""The glimpse crops G2 needs (AP1's TSP target), re-rendered from the original action tapes of the training
batches: the corpus kept tokens and packed states, not frames. Same seeds, laws and actions as collect.py; every
frame's position and sleep flag must equal the archive, and the frozen periphery encoder must reproduce the archived
tokens on sampled frames."""

import json
import sys
from importlib import import_module
from pathlib import Path
import numpy as np
import jax

C = import_module("artifacts.experiments.20261218_phase2.collect")
D = import_module("artifacts.experiments.20261218_request_context.data_dir")
OUT = Path.home() / ".cache/saccade_runs/20261218_memory_in_belief"
N, STEPS, CHUNK = C.N, 5000, 100
TRAIN = (0, 1, 2, 3, 5, 6, 7, 8)


@jax.jit
def replay(s, initial, params, keys, act):
    def step(s, y):
        key, a = y
        k = jax.random.split(key, 4)[3]
        _, sn, _, _, _ = jax.vmap(C.env.step)(jax.random.split(k, N), s, a, params)
        dead = jax.vmap(C.L.dead)(sn)
        nxt = C.old.choose(dead, jax.vmap(C.old.restart)(sn, initial, initial.player_position), sn)
        out = (jax.vmap(C.observe)(s), s.player_position, s.is_sleeping,
               jax.vmap(C.observe)(sn), sn.player_position, sn.is_sleeping, dead)
        return nxt, out

    return jax.lax.scan(step, s, (keys, act))


def crop(frames, fix):
    r = (fix[:, 0, None] - 1) * 7 + np.arange(21)
    c = (fix[:, 1, None] - 1) * 7 + np.arange(21)
    return frames[np.arange(len(frames))[:, None, None], r[:, :, None], c[:, None, :]]


def batch(g):
    path = OUT / f"crop{g}.npy"
    if path.exists():
        return
    z = dict(np.load(D.DATA / f"meta{g}.npz"))
    fix = np.load(D.DATA / f"{g}_fix.npy", mmap_mode="r")
    width = fix.shape[1]
    dense = z["valid"] & ~z["done"] & ~z["final"]
    assert (dense.sum(1) == STEPS).all()
    pos = [np.where(dense[j])[0] for j in range(N)]
    par = C.L.stack(json.loads((D.DATA / f"batch{g}.json").read_text())["rules"])
    key = jax.random.PRNGKey(21826010 + g)
    _, initial = jax.vmap(C.env.reset)(jax.random.split(jax.random.fold_in(key, 0), N), par)
    keys = jax.random.split(jax.random.fold_in(key, 1), STEPS)
    action = np.stack([z["act"][j, pos[j]] for j in range(N)], 1)
    tmp = OUT / f"crop{g}.part.npy"
    out = np.lib.format.open_memmap(tmp, "w+", np.uint8, (N, width, 21, 21, 3))
    sample = {}
    seen = np.zeros((N, width), bool)
    s = initial
    for base in range(0, STEPS, CHUNK):
        s, (f0, p0, s0, f1, p1, s1, dead) = replay(s, initial, par, keys[base:base + CHUNK], action[base:base + CHUNK])
        f0, p0, s0, f1, p1, s1, dead = map(np.asarray, (f0, p0, s0, f1, p1, s1, dead))
        for j in range(N):
            k = np.arange(base, base + CHUNK)
            t = pos[j][k]
            assert np.array_equal(p0[:, j], z["pos"][j, t]) and np.array_equal(s0[:, j], z["sleeping"][j, t])
            t = t[t < width]
            out[j, t] = crop(f0[: len(t), j], fix[j, t].astype(int))
            seen[j, t] = True
            end = dead[:, j] | (k == STEPS - 1)
            te = pos[j][k[end]] + 1
            assert (z["done"][j, te] | z["final"][j, te]).all() and np.array_equal(z["done"][j, te], dead[end, j])
            assert np.array_equal(p1[end, j], z["pos"][j, te]) and np.array_equal(s1[end, j], z["sleeping"][j, te])
            keep = te < width
            out[j, te[keep]] = crop(f1[end, j][keep], fix[j, te[keep]].astype(int))
            seen[j, te[keep]] = True
            if base == 0 and j < 2:
                sample[j] = f0[:64, j].copy()
        if base % 1000 == 0:
            print(g, base, flush=True)
    assert seen[z["valid"][:, :width]].all()
    out.flush()
    del out
    np.save(OUT / f"frames{g}_sample.npy", np.stack([sample[0], sample[1]]))
    tmp.replace(path)
    print("rendered", g, flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for g in [int(a) for a in sys.argv[1:]] or TRAIN:
        batch(g)
