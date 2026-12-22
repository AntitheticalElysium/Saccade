"""Actual chase camera recordings, teacher harness only. Render a half-tick from a private state copy."""

from drive import *
import copy
from PIL import Image


def shoot():
    out = Path("run")
    out.mkdir(exist_ok=True)
    ref = np.load("inset.npz")
    m = scene.build(1000)[0]
    d = settled(m)
    fixes = np.random.default_rng(1000 + 6789).normal(0, 0.1, (20, 2))
    frames = {}
    with mj.Renderer(m, 318, 480) as r:
        cam = mj.MjvCamera()
        mj.mjv_defaultCamera(cam)
        cam.distance = 2.32
        cam.elevation = -24

        def exposure(d):
            p = pose(d)
            # Keep the body at the lower center and look beyond the chassis.
            cam.azimuth = np.degrees(p[2])
            cam.lookat[:] = d.body("rover").xpos + [0.49 * np.cos(p[2]), 0.49 * np.sin(p[2]), 0.23]
            r.update_scene(d, camera=cam)
            return r.render().copy()

        for label in ["wheels", "heading", "periodic"]:
            score, tr, a, _ = mission(
                m,
                "heading" if label == "periodic" else label,
                stop=0.20,
                fixes=fixes if label == "periodic" else None,
            )
            np.testing.assert_allclose(tr, ref["1000_" + label], atol=1e-10)
            print(label, score, flush=True)
            d = settled(m)
            path = []
            stream = out / f"{label}.rgb"
            with stream.open("wb") as fp:
                for i in range(2 * len(a) + 1):
                    if i > 0:
                        if i % 2 == 1:
                            d.ctrl[:4] = scene.drive(*ACTIONS[a[i // 2]])
                            extra = copy.copy(d)
                            mj.mj_step(m, extra, nstep=10)
                            mj.mj_forward(m, extra)
                        else:
                            step(m, d, ACTIONS[a[i // 2 - 1]])
                    v = extra if i % 2 else d
                    if i % 2 == 0:
                        np.testing.assert_allclose(pose(v), tr[i // 2], atol=1e-10)
                    im = exposure(v)
                    fp.write(im.tobytes())
                    path.append(pose(v))
                    if i in [0, 70, 122, 2 * len(a)]:
                        Image.fromarray(im).save(out / f"{label}-{i}.png")
                        print(i, flush=True)
            frames[label] = np.asarray(path)
    np.savez_compressed(out / "shots.npz", **frames)


if __name__ == "__main__":
    shoot()
