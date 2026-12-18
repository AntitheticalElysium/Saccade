"""Recover the exact state from the original action tape. Intervene only on the renderer."""

from pathlib import Path
from importlib import import_module
import json
import numpy as np
import jax
import jax.numpy as jnp

C = import_module("artifacts.experiments.20261218_phase2.collect")
D = import_module("artifacts.experiments.20261218_request_context.data_dir")
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "run"
N = C.N


def select(z, g):
    result = []
    t = np.arange(z["first"].shape[1])[None]
    age = t - np.maximum.accumulate(t * z["first"], 1)
    ok = z["valid"] & z["anchor"] & ~z["done"] & ~z["final"] & (age >= 8) & (z["delta"] == 0).all(-1)
    prev = np.roll(z["sleeping"], 1, 1)
    act = np.roll(z["act"], 1, 1)
    state = z["sleeping"]
    groups = {
        "on": ok & ~prev & state,
        "failed": ok & ~prev & ~state & (act == 6),
        "hold": ok & prev & state,
        "wake": ok & prev & ~state,
        "awake": ok & ~prev & ~state & (act == 0),
    }
    action_ix = np.cumsum(z["valid"] & ~z["done"] & ~z["final"], axis=1) - 2
    for j in range(N):
        world = g * N + j
        if world == 273:
            assert groups["on"][j, 3474]
            result.append((j, 3474, int(action_ix[j, 3474]), "anchor"))
            continue
        rng = np.random.default_rng(world + 833691)
        for tag, group in groups.items():
            for light in [False, True]:
                cand = np.where(group[j] & ((z["light"][j] >= 0.5) == light))[0]
                if not len(cand):
                    continue
                count = 2 if tag in ("on", "failed") else 1
                for v in rng.choice(cand, min(count, len(cand)), replace=False):
                    result.append((j, int(v), int(action_ix[j, v]), tag))
    return result


@jax.jit
def replay(s, initial, params, keys, act):
    def step(s, y):
        key, a = y
        k = jax.random.split(key, 4)[3]
        _, sn, _, _, _ = jax.vmap(C.env.step)(jax.random.split(k, N), s, a, params)
        dead = jax.vmap(C.L.dead)(sn)
        resp = jax.vmap(C.old.restart)(sn, initial, initial.player_position)
        return C.old.choose(dead, resp, sn), sn

    return jax.lax.scan(step, s, (keys, act))


@jax.jit
def two(states, ids, lane):
    s = jax.tree.map(lambda a: a[ids, lane], states)
    ref = jax.vmap(C.observe)(s)
    alt = jax.vmap(C.observe)(s.replace(is_sleeping=~s.is_sleeping))
    return ref, alt, s.is_sleeping, s.player_position


def main():
    for g in range(9, 13):
        path = OUT / f"events{g}.npz"
        if path.exists():
            continue
        z = dict(np.load(D.DATA / f"meta{g}.npz"))
        rgb = np.load(D.DATA / f"rgb{g}.npy", mmap_mode="r")
        rows = select(z, g)
        lane, t, ix, tag = map(np.asarray, zip(*rows))
        par = C.L.stack(json.loads((D.DATA / f"batch{g}.json").read_text())["rules"])
        key = jax.random.PRNGKey(21826010 + g)
        _, initial = jax.vmap(C.env.reset)(jax.random.split(jax.random.fold_in(key, 0), N), par)
        keys = jax.random.split(jax.random.fold_in(key, 1), 5000)
        action = z["act"][z["valid"] & ~z["done"] & ~z["final"]].reshape(N, 5000).T
        s = initial
        alt = np.zeros((len(t), 63, 63, 3), np.uint8)
        errors = np.full(len(t), -1)
        for base in range(0, 5000, 100):
            s, h = replay(s, initial, par, keys[base : base + 100], action[base : base + 100])
            pick = np.where((ix >= base) & (ix < base + 100))[0]
            for i in range(0, len(pick), 24):
                take = pick[i : i + 24]
                sl = np.resize(take, 24)
                ref, other, sleep, pos = jax.tree.map(np.asarray, two(h, ix[sl] - base, lane[sl]))
                q = lane[sl], t[sl]
                assert np.array_equal(sleep, z["sleeping"][q])
                assert np.array_equal(pos, z["pos"][q])
                e = np.abs(ref.astype(int) - rgb[q]).max(axis=(1, 2, 3))
                assert e.max() <= 1, (base, e)
                alt[take] = other[: len(take)]
                errors[take] = e[: len(take)]
            if base % 1000 == 0:
                print(g, base, flush=True)
        assert errors.min() >= 0
        print(g, len(t), errors.max(), np.unique(tag, return_counts=True), flush=True)
        np.savez_compressed(path, world=lane + N * g, t=t, tag=tag, alt=alt, errors=errors)


if __name__ == "__main__":
    main()
