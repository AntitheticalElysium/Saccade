"""Choose real image windows by motion only, and re-render the original frames at selected times."""

import numpy as np
import time
import sys
from support import candidates
from generate import S, L, N, SEEDS, RUN, initial, evolve, jax, jnp
from craftax.craftax_classic.renderer import make_craftax_pixel_renderer


def select(i, data):
    items = []
    times = set()
    for j in range(N):
        p = data["pos"][:, j].astype(int)
        life = np.r_[0, np.cumsum(data["dead"][:-1, j])]
        group = []
        for x, y, r, a, b, q, c, trail in candidates(p):
            if c is None:
                continue
            # Choose the latest second visit with no A in view between it and b, if available.
            stops = np.where((p[b:q, 1] - y) * r < 3)[0]
            end = min(q - 9, b + stops[0] - 1 if len(stops) else q - 9)
            choices = trail[(trail >= b + 5) & (trail <= end)]
            u = choices[-1] if len(choices) else b
            group.append([j, a, b, u, q, c, r, life[b], life[q], x, y])
        if not group:
            continue
        rng = np.random.default_rng(192837 + i * 128 + j)
        rows = np.array(group)[rng.permutation(len(group))[:128]]
        for row in rows:
            j, a, b, u, q, c, r, _, _, x, y = row
            assert (
                p[[a, b, u, q, c]]
                == np.array([[x, y], [x, y + 6 * r], [x, y + 6 * r], [x, y - 3 * r], [x, y + 6 * r]])
            ).all()
            assert (p[b : u + 1, 1] * r >= y * r + 3).all()
            assert b - a >= 5 and q - u >= 9 and c > q
            for t in row[1:6]:
                times.add((int(t), int(j)))
            items.append(row)
    return np.stack(items), np.array(sorted(times))


renderer = make_craftax_pixel_renderer(7)


@jax.jit
def images(states):
    return jax.vmap(lambda s: jnp.clip(jnp.round(renderer(s)), 0, 255).astype(jnp.uint8))(states)


@jax.jit
def segment(s0, orig, keys, act, params):
    def advance(s, inp):
        key, a = inp
        new, dead, _ = evolve(s, orig, params, jax.random.split(key, 4)[3], a)
        return new, (s, dead, jax.vmap(S.pack)(s))

    return jax.lax.scan(advance, s0, (keys, act))


@jax.jit
def pick(states, t, j):
    return jax.tree.map(lambda z: z[t, j], states)


def run(i, smoke=False):
    path = RUN / f"obs{i}.npz"
    if path.exists():
        return
    data = dict(np.load(RUN / f"world{i}.npz"))
    rows, which = select(i, data)
    print("selected", i, len(rows), len(which), flush=True)
    key = jax.random.PRNGKey(SEEDS[i])
    keys = jax.random.split(jax.random.fold_in(key, 1), 5000)
    params = L.standard(N)
    _, orig = initial(key, params)
    prior = orig
    act = jnp.array(data["a"], dtype=jnp.int32)
    tic = time.monotonic()
    # Only requested observations are converted to pixels.
    frame = np.empty((len(which), 63, 63, 3), np.uint8)
    n = 0
    for a in range(0, 5000, 50):
        b = a + 50
        prior, (history, dead, packed) = segment(prior, orig, keys[a:b], act[a:b], params)
        np.testing.assert_array_equal(history.player_position, data["pos"][a:b])
        np.testing.assert_array_equal(dead, data["dead"][a:b])
        np.testing.assert_array_equal(packed, data["packed"][a:b])
        lower, h = np.searchsorted(which[:, 0], [a, b])
        for lo in range(lower, h, 64):
            hi = min(lo + 64, h)
            ids = which[np.minimum(np.arange(lo, lo + 64), hi - 1)]
            cut = pick(history, jnp.array(ids[:, 0] - a), jnp.array(ids[:, 1]))
            img = np.array(images(cut))
            frame[lo:hi] = img[: hi - lo]
            n += hi - lo
        if smoke and b == 100:
            # Check one exact frame unbatched against the public sensor.
            loc = which[lower]
            scalar = jax.tree.map(lambda z: z[int(loc[0] - a), int(loc[1])], history)
            ref = np.asarray(jnp.clip(jnp.round(jax.jit(renderer)(scalar)), 0, 255).astype(jnp.uint8))
            print(
                "renderer difference",
                np.abs(frame[lower].astype(int) - ref).max(),
                float((frame[lower] != ref).mean()),
            )
            assert np.abs(frame[lower].astype(int) - ref).max() <= 1
            return
        if b == 50 or b % 1000 == 0:
            print(i, b, n, round(time.monotonic() - tic, 1), flush=True)
    assert n == len(which)
    tmp = RUN / f"tmp{i}.npz"
    np.savez(tmp, rows=rows, which=which, frames=frame)
    tmp.replace(path)


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        run(0, True)
    else:
        for i in range(7):
            run(i)
