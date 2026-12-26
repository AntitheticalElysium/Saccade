"""Reconstruct absent TRAIN segmentation only for the pixel-localization positive control.

Use the simulator's own virtualenv. CPU rendering. Demand the same recorded
pose, reward and per-object pixel counts as the source archive. Do not train
Saccade with this data.
"""

import gc, sys, ctypes, json, time, os
from pathlib import Path
import numpy as np

os.environ.update(CUDA_VISIBLE_DEVICES="", MUJOCO_GL="egl", MUJOCO_EGL_DEVICE_ID="2", LP_NUM_THREADS="1", PYOPENGL_PLATFORM="egl")
D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent / "20261223_maze_judge"))
import collect as C


def recreate(g, j, t):
    assert 10 <= g < 130
    with np.load(C.RAW / f"raw-{g:05d}.npz") as lab:
        pixels = lab[f"{j}_shown_pixels"][t]
        actions = lab[f"{j}_action"]
        paid = lab[f"{j}_reward"]
        pos = lab[f"{j}_cam"]
        rot = lab[f"{j}_rot"]
        s = int(lab[f"{j}_seed"])
        assert int(lab[f"{j}_size"]) == 15
    output = np.zeros((len(t), 63, 63), np.uint8)
    needed = np.where(pixels.sum(-1) > 0)[0]
    if len(needed) > 0:
        z, _, size, seed = C.new(g, j)
        try:
            assert size == 15 and seed == s
            a = 0
            for k in sorted(needed, key=lambda u: t[u]):
                while a < t[k]:
                    r = z.step(int(actions[a]))[0]
                    assert r == paid[a], (g, j, a, r, paid[a])
                    a += 1
                np.testing.assert_allclose(z.pose()[0], pos[a], atol=1.0e-5)
                np.testing.assert_allclose(z.pose()[1], rot[a], atol=1.0e-5)
                _, _, out = z.look()
                counts = np.bincount(out.ravel(), minlength=7)[1:]
                assert np.array_equal(counts, pixels[k]), (g, j, a, counts, pixels[k])
                output[k] = out
        finally:
            z.env.close()
    return output


if __name__ == "__main__":
    t0 = time.time()
    scenes = json.loads((D / "run" / "fit_scenes.json").read_text())
    dest = D / "run" / "masks"
    dest.mkdir(exist_ok=True)
    for k, (i, g, j, ids) in enumerate(scenes):
        path = dest / f"{g}_{j}.npz"
        if path.exists():
            continue
        t = np.array([t for _, t, _ in ids])
        masks = recreate(g, j, t)
        np.savez_compressed(path, t=t, shown=masks)
        print(k, i, g, j, len(masks), round(time.time() - t0, 1), flush=True)
        gc.collect()
        ctypes.CDLL(None).malloc_trim(0)
