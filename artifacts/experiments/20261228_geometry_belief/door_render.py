"""Open one previously seen passage on a copy of a Memory Maze scene.
No observations, instructions or episodes are changed in the recorded datasets.
"""

import numpy as np, json, sys, time, gc, hashlib
from unittest.mock import patch
from pathlib import Path
from opening import RAW, HOME, HERE, cost
import recolour as CPU
from recolour import S
from memory_maze.maze import TextMazeVaryingWalls

WORLDS = json.loads((HERE / "opening_census.json").read_text())
x = (np.arange(63) + 0.5 - 32) / (32 / np.tan(np.deg2rad(40)))
X, Y = np.meshgrid(x, x)
RAYS = np.stack([X, -Y, -np.ones_like(X)], -1)


def location(layout, xy):
    return np.asarray(xy) * 2.0 + 1 - len(layout)


def open_world(item, layout):
    g, j, x, y = [item[k] for k in ("g", "j", "x", "y")]
    original = TextMazeVaryingWalls.regenerate
    hits = []

    def edited(self):
        original(self)
        grid = self.entity_layer
        inside = grid[1:-1, 1:-1][::-1]
        walkable = np.isin(inside, [" ", "P", "G"])
        if np.array_equal(walkable, layout):
            hist = self.variations_layer[1:-1, 1:-1][::-1]
            hits.append((str(inside[y, x]), str(hist[y, x])))
            assert walkable[y, x] == 0
            inside[y, x] = " "
            hist[y, x] = "."

    with patch.object(TextMazeVaryingWalls, "regenerate", edited):
        z, _, size, seed = S.new(g, j)
    modified = layout.copy()
    modified[y, x] = 1
    assert len(hits) >= 1 and np.array_equal(modified, z.layout)
    a, b = map(tuple, item["ends"])
    assert cost(layout, a, b) == item["before"] and cost(z.layout, a, b) == 2
    return z, seed, hits


def render(z):
    rgb = z.cam.render().copy()[:63, :63]
    d = z.cam.render(depth=True).copy()[:63, :63]
    return np.dstack([rgb, S.depth_code(d)]), np.minimum(d[np.ix_(S.CELL, S.CELL)], 100.0)


def through(cam, rot, mid, pixel):
    # Test rays toward a real wall face, allowing for quantization at either surface.
    ray = RAYS[pixel] @ rot.reshape(3, 3).T
    ray = np.where(abs(ray) < 1.0e-10, 1.0e-10, ray)
    first = (np.r_[mid, 0.0] - np.array([1.02, 1.02, 0.01]) - cam) / ray
    last = (np.r_[mid, 0.0] + np.array([1.02, 1.02, 1.52]) - cam) / ray
    origin = np.minimum(first, last).max(1)
    finish = np.maximum(first, last).min(1)
    return (finish >= np.maximum(0.0, origin)) & (origin > 0)


def gaps(count):
    a = np.flatnonzero(count)
    return [(int(p), int(v), int(v - p - 1)) for p, v in zip(a, a[1:]) if v - p - 1 >= 65]


def variant(item):
    g, j = item["g"], item["j"]
    st = time.monotonic()
    with np.load(RAW / f"raw-{g:05}.npz") as raw:
        read = lambda name: raw[f"{j}_{name}"]
        layout = read("layout")
        z, seed, role = open_world(item, layout)
        gl = z.inner.physics.contexts.gl
        with gl.make_current() as ctx:
            renderer = ctx.call(CPU.renderer)
        assert seed == int(read("seed")) and "llvmpipe" in renderer.lower()
        assert np.allclose(z.d.geom_xpos[z.geoms], read("objects"), rtol=0.0, atol=1.0e-6)
        assert np.array_equal(z.colours, read("colours"))
        mid = location(layout, (item["x"], item["y"]))
        actual = read("image")
        depth = read("depth").reshape(-1, 9, 9)
        cam, rotation, asked, action, rewards = [read(k) for k in ("cam", "rot", "goal", "action", "reward")]
    limit = item["until"] + 1
    count = np.zeros((limit, 6), int)
    traces = []
    pics = []
    measured = []
    dt = 0.0
    end = limit
    try:
        for t in range(limit):
            pos, mat = z.pose()
            discrepancy = max(abs(pos - cam[t]).max(), abs(mat - rotation[t]).max())
            if discrepancy > 1.0e-6 or z.goal != asked[t]:
                end = t
                break
            dt = max(dt, float(discrepancy))
            view, seen = render(z)
            err = abs(view.astype(int) - actual[t].astype(int))
            diff = err.max(2) > 0
            clear = err.max(2) >= 3
            any_range = abs(seen.astype(float) - depth[t])
            count[t, 0] = int(diff.sum())
            count[t, 1] = int(clear.sum())
            count[t, 2] = int(np.count_nonzero(any_range))
            count[t, 3] = int(np.count_nonzero(any_range > 0.10))
            if clear.any():
                hit = through(pos, mat, mid, clear)
                count[t, 4] = int(hit.sum())
                count[t, 5] = int(hit.size - hit.sum())
            if diff.any() or any_range.max() > 0:
                traces.append(t)
                pics.append(view)
                measured.append(seen)
            if t < limit - 1:
                income, *_ = z.step(int(action[t]))
                if income != rewards[t]:
                    end = t + 1
                    break
    finally:
        z.env.close()
    count = count[:end]
    notes = dict(
        seed=seed,
        role=role,
        until=limit - 1,
        valid=end,
        max_position=dt,
        renderer=renderer,
        gap=gaps(count[:, 0] + count[:, 2]),
        gap3=gaps(count[:, 1] + count[:, 3]),
        gapwall=gaps(count[:, 4]),
        inside=int(count[:, 4].sum()),
        outside=int(count[:, 5].sum()),
        other=int(((count[:, 4] == 0) & ((count[:, 0] + count[:, 2]) > 0)).sum()),
        shifted=len(traces),
        sec=time.monotonic() - st,
    )
    return dict(
        frame=np.array(traces, dtype=int),
        image=np.array(pics),
        depth=np.array(measured),
        change=count,
        metadata=json.dumps(notes),
        item=json.dumps(item),
    )


def run(keys):
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for key in keys:
        dest = HOME / f"door-{key}.npz"
        if dest.exists():
            with np.load(dest) as a:
                assert str(a["source"]) == digest
            continue
        q = variant(WORLDS[key])
        with dest.with_suffix(".part").open("wb") as stream:
            np.savez_compressed(stream, **q, source=digest)
        dest.with_suffix(".part").replace(dest)
        print(key, q["metadata"], flush=True)
        del q
        gc.collect()


if __name__ == "__main__":
    tasks = sys.argv[1:]
    if tasks == ["dev"]:
        tasks = [k for k, v in WORLDS.items() if 2 <= v["g"] <= 5]
    assert tasks
    run(tasks)
