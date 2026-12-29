"""Re-render the collected walks in the same simulator using Mesa software only.
Change one pair of object materials. Stored poses, decisions, illumination and physics are held fixed.
"""

import os, sys, json, time, ctypes as C
from pathlib import Path
import numpy as np
from survey import RAW, OUT, PICK

HERE = Path(__file__).resolve().parent
assert os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] == "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
assert os.environ["LIBGL_ALWAYS_SOFTWARE"] == "1" and os.environ["GALLIUM_DRIVER"] == "llvmpipe"
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
lib = C.CDLL("libEGL.so.1")
lib.eglGetProcAddress.argtypes = [C.c_char_p]
lib.eglGetProcAddress.restype = C.c_void_p


def fn(name, r, *types):
    return C.CFUNCTYPE(r, *types)(lib.eglGetProcAddress(name))


devices = (C.c_void_p * 32)()
number = C.c_int()
assert fn(b"eglQueryDevicesEXT", C.c_uint, C.c_int, C.POINTER(C.c_void_p), C.POINTER(C.c_int))(
    32, devices, C.byref(number)
)
ext = fn(b"eglQueryDeviceStringEXT", C.c_char_p, C.c_void_p, C.c_int)
assert b"EGL_MESA_device_software" in ext(devices[int(os.environ["MUJOCO_EGL_DEVICE_ID"])], 0x3055)
sys.path.insert(0, str(HERE.parent / "20261223_maze_judge"))
import collect as S
from OpenGL import GL


def renderer():
    return GL.glGetString(GL.GL_RENDERER).decode()


BASE = OUT / "material"


def one(c, smoke=False):
    g, j = c["group"], c["slot"]
    tmax = c["tmax"] + 1
    z, _, size, seed = S.new(g, j)
    raw = np.load(RAW / f"raw-{g:05d}.npz")
    gl = z.inner.physics.contexts.gl
    with gl.make_current() as ctx:
        device = ctx.call(renderer)
    assert "llvmpipe" in device.lower(), device

    def get(k):
        return raw[f"{j}_{k}"]

    assert np.array_equal(z.colours, get("colours")) and seed == int(get("seed"))
    pos, rot = get("cam"), get("rot")
    pixels = get("shown_pixels")[:, [c["i"], c["j"]]].sum(-1)
    original = get("image")
    new = original[:tmax, :, :, :3].copy()
    act = get("action")
    asked, rewards = get("goal"), get("reward")
    ids = z.geoms[[c["i"], c["j"]]]
    base = z.m.geom_matid[ids].copy()
    assert min(base) >= 0 and base[0] != base[1]
    wrong = 0
    camdiff = 0.0
    for t in range(tmax):
        p, r = z.pose()
        camdiff = max(camdiff, float(abs(p - pos[t]).max()), float(abs(r.ravel() - rot[t].ravel()).max()))
        assert camdiff < 1e-6 and z.goal == asked[t], (g, j, t, camdiff)
        # Full factual render on each changed frame, plus a regular grid for off-target drift.
        # Material changes cannot affect the depth channel or dynamics.
        if pixels[t] or t % 50 == 0:
            real = z.cam.render().copy()[:63, :63]
            wrong = max(wrong, int(abs(real.astype(int) - original[t, :, :, :3]).max()))
            assert wrong <= 1, (g, j, t, wrong)
        z.m.geom_matid[ids] = base[::-1]
        im = z.cam.render().copy()[:63, :63]
        z.m.geom_matid[ids] = base
        new[t] = im
        if t < tmax - 1:
            reward, wall, touched = z.step(int(act[t]))
            assert reward == rewards[t]
    z.env.close()
    shift = (new != original[:tmax, :, :, :3]).any(-1).sum((1, 2))
    rows = PICK[c["indices"]]
    clean = [bool(not shift[t - 64 : t + 1].any()) for t in rows]
    stats = dict(
        renderer=device,
        changed=int((shift > 0).sum()),
        full=len(new),
        qualified=clean,
        foreseen=int((pixels[:tmax] > 0).sum()),
        worst_factual=wrong,
        pose_delta=camdiff,
    )
    assert shift.sum() > 0 and int((shift[pixels[:tmax] > 0] > 0).sum()) > 0
    dst = BASE / f"{g}-{j}.npz"
    with dst.with_suffix(".part").open("wb") as f:
        np.savez(f, time=np.where(shift > 0)[0], image=new[shift > 0], delta=shift, stats=json.dumps(stats))
    dst.with_suffix(".part").replace(dst)
    return stats


def run(smoke):
    tic = time.monotonic()
    BASE.mkdir(exist_ok=True)
    cases = json.loads((HERE / "counterfactual.json").read_text())["cases"]
    for name, c in cases.items():
        if (BASE / f"{name}.npz").exists():
            continue
        r = one(c, smoke)
        print(
            name,
            r["renderer"],
            r["changed"],
            r["worst_factual"],
            sum(r["qualified"]),
            len(r["qualified"]),
            round(time.monotonic() - tic, 2),
            flush=True,
        )
        if smoke:
            return


if __name__ == "__main__":
    run(bool(sys.argv[1:]))
