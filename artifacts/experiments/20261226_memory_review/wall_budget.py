"""Budget-matched support for the original way-of-asking scripted teacher, disabled camera."""

import time, gc, ctypes
import numpy as np
from maze_correct import D, ST, x, R, T as K

NN = K.Q.NEVER
YX = np.indices((15, 15))
grid = np.arange(225)


def one(i):
    g, j = (int(x[k][i]) for k in ("g", "j"))
    rows0 = np.load(ST / f"20261225_way_of_asking/way-{g}.npy")
    rows0 = rows0[rows0[:, 0] == 100 * g + j]
    with np.load(ST / f"20261223_maze_judge/raw/raw-{g:05d}.npz") as z:
        start = int(z[f"{j}_seed"])
        cam, rot, count, layout, objects = [
            z[f"{j}_{k}"] for k in ("cam", "rot", "shown_pixels", "layout", "objects")
        ]
    env = K.C.Maze(K.Q.MAKE[15], start)
    try:
        assert (
            env.cam is None
            and np.array_equal(layout, env.layout)
            and np.allclose(objects, env.d.geom_xpos[env.geoms])
        )
        eyes = K.Teacher(env, 0.0, 0)
        mind = K.Teacher(env, 0.0, 0)

        def command(known, o, t):
            mind.open, mind.wall = np.full((15, 15), NN), np.where(known, t, NN)
            mind.aim, mind.stuck, mind.last = None, 0, None
            env.task._current_target_ix = o
            return mind.act(t, cam[t], -mat[:2, 2])

        history = []
        src = []
        for t in range(1000):
            mat = rot[t].reshape(3, 3)
            eyes.notice(t, cam[t], mat, count[t].astype(int))
            if t < 100 or t % 10:
                continue
            mind.there, mind.searched = eyes.there, eyes.searched
            all_ = (eyes.wall >= 0) & (eyes.open < 0)
            recent = (eyes.wall >= t - 64) & (eyes.open < t - 64)
            older = all_ & ~recent
            a = np.array(eyes.square(cam[t][:2]), float)
            eq = lambda v: np.hypot(YX[0] - v[0], YX[1] - v[1])
            me = eq(a)

            def line(delta):
                k = np.clip(
                    ((YX[0] - a[0]) * delta[0] + (YX[1] - a[1]) * delta[1]) / max((delta**2).sum(), 1), 0, 1
                )
                return np.hypot(YX[0] - a[0] - delta[0] * k, YX[1] - a[1] - delta[1] * k)

            for o in range(6):
                if eyes.there[o] < 0 or count[t, o] >= K.NOTICE:
                    continue
                ref = command(all_, o, t)
                if mind.lost:
                    continue
                near = command(recent, o, t)
                b = np.array(eyes.squares[o], float)
                ds = [me, line(b - a), eq(b), line(np.array([a[1] - b[1], b[0] - a[0]]))]
                where = rows0[len(src)]
                assert (near == ref) == bool(where[1]) and int(older.sum()) == int(where[4])
                disk, corridor = [d <= 3 for d in ds[:2]]
                observed = [command(recent | (older & domain), o, t) for domain in (disk, corridor)]
                assert np.array_equal(np.asarray(observed) == ref, where[[6, 10]].astype(bool))
                for k, d in enumerate(ds):
                    order = np.lexsort((grid, me.ravel(), d.ravel()))
                    older_order = order[older.ravel()[order]]
                    for n, cap in enumerate((int(disk.sum()), 32, 64, 4, 8)):
                        pick = (order if n < 3 else older_order)[:cap]
                        offer = np.zeros(225, bool)
                        offer[pick] = True
                        wall = older & offer.reshape(15, 15)
                        cand = command(recent | wall, o, t)
                        if n == 0 and k == 0:
                            assert cand == observed[0]
                        history.append((wall.sum(), cand))
                src.append(
                    (
                        i,
                        t,
                        o,
                        ref,
                        near,
                        *observed,
                        disk.sum(),
                        corridor.sum(),
                        (older & disk).sum(),
                        (older & corridor).sum(),
                    )
                )
        assert len(src) == len(rows0)
        return np.asarray(src, dtype="int32"), np.array(history, dtype="int32").reshape(-1, 4, 5, 2)
    finally:
        env.env.close()


if __name__ == "__main__":
    start = time.monotonic()
    rows = []
    reps = []
    for i in range(120):
        f = R / f"walls_{i}.npz"
        if not f.is_file():
            a, b = one(i)
            with f.with_suffix(".part").open("wb") as h:
                np.savez_compressed(h, rows=a, reps=b)
            f.with_suffix(".part").replace(f)
            gc.collect()
            ctypes.CDLL(None).malloc_trim(0)
            print(i, len(a), round(time.monotonic() - start, 2), flush=True)
        with np.load(f) as z:
            rows.append(z["rows"])
            reps.append(z["reps"])
    np.savez_compressed(D / "walls.npz", rows=np.concatenate(rows), reps=np.concatenate(reps))
