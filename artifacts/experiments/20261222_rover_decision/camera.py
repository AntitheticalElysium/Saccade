"""Sensor pressure and an actually recorded software-rendered state trajectory."""

from drive import TEST, scene, mj, json, np, Path, settled, step, pose, choice, time
from PIL import Image


def retina(x):
    t = np.asarray(Image.fromarray(x).resize((63, 63), Image.Resampling.BOX))
    a = t.reshape(9, 7, 9, 7, 3).astype(np.float32)
    # Exact 7→3 adaptive pool as used on the 7×7 cells of the 63×63 input.
    small = np.stack(
        [np.stack([a[:, i : i + 3, :, j : j + 3].mean((1, 3)) for j in [0, 2, 4]], 2) for i in [0, 2, 4]], 1
    )
    return t, np.rint(small).astype("uint8").reshape(27, 27, 3)


def main():
    from drive import ACTIONS

    stats = []
    out = Path("run")
    out.mkdir(exist_ok=True)
    for seed in TEST:
        m = scene.build(seed)[0]
        d = settled(m)
        gid = m.geom("pad").id
        assert not (m.geom_group == 2).any() and mj.MjvOption().geomgroup[2]
        m.geom_group[gid] = 2
        opt = mj.MjvOption()
        opt.geomgroup[2] = 0
        with mj.Renderer(m, 126, 126) as r:

            def rgb(cam="wide", off=False):
                if off:
                    r.update_scene(d, camera=cam, scene_option=opt)
                else:
                    r.update_scene(d, camera=cam)
                return r.render().copy()

            def area(cam="wide"):
                r.enable_segmentation_rendering()
                a = rgb(cam)
                r.disable_segmentation_rendering()
                return int(((a[:, :, 1] == int(mj.mjtObj.mjOBJ_GEOM)) & (a[:, :, 0] == gid)).sum())

            a = rgb()
            b = rgb(off=True)
            aa, low = retina(a)
            bb, other = retina(b)

            def diff(x, y):
                return np.abs(x.astype(int) - y).max(-1)

            stats.append(
                dict(
                    seed=seed,
                    wide=area(),
                    eye=area("eye"),
                    at63=int((diff(aa, bb) > 0).sum()),
                    at27=int((diff(low, other) > 0).sum()),
                    strong27=int((diff(low, other) >= 32).sum()),
                    peak27=int(diff(low, other).max()),
                )
            )
            if seed == 1000:
                from OpenGL import GL

                print(GL.glGetString(GL.GL_RENDERER), flush=True)
                ims = []
                poses = []
                acts = []
                steps = []
                target = 0
                start = time.perf_counter()
                for t in range(201):
                    p = pose(d)
                    goals = [m.geom("pad").pos[:2], np.zeros(2)]
                    if np.linalg.norm(p[:2] - goals[target]) <= 0.55:
                        target += 1
                        steps.append(t)
                    cap = rgb()
                    small, coarse = retina(cap)
                    ims.append(cap)
                    poses.append(p)
                    if target == 2 or t == 200:
                        break
                    act = choice(p, goals[target])
                    acts.append(act)
                    step(m, d, ACTIONS[act])
                np.savez(out / "episode.npz", images=ims, pose=poses, cmd=acts)
                seconds = time.perf_counter() - start
                measured = dict(
                    seconds=seconds,
                    n=len(ims),
                    steps=steps,
                    rate=len(ims) / seconds,
                    raw_bytes=(out / "episode.npz").stat().st_size,
                )
                print(measured, flush=True)
            if seed % 8 == 0:
                print(stats[-1], flush=True)
    assert sum(x["wide"] for x in stats) > 0
    summary = {
        k: dict(
            median=float(np.median([r[k] for r in stats])),
            nonzero=sum(r[k] > 0 for r in stats),
            max=max(r[k] for r in stats),
        )
        for k in stats[0]
        if k != "seed"
    }
    print(summary)
    Path("camera.json").write_text(
        json.dumps(dict(engine=mj.__version__, measured=measured, summary=summary, rows=stats), indent=1)
        + "\n"
    )


if __name__ == "__main__":
    main()
