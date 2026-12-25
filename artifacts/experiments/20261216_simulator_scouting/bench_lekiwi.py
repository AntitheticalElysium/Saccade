"""The simulated LeKiwi (Ekumen-OS/lekiwi, Apache-2.0: 3 omni-wheels by anisotropic contact friction + SO-ARM100 +
front camera): does it drive as commanded, how fast does it simulate and render, and does it run in MuJoCo Warp?

Usage (sims venv; the clone at ~/.cache/sims/ekumen-lekiwi):  python bench_lekiwi.py [cpu] [warp]
Writes run/lekiwi.json and run/img_lekiwi_*.png.
"""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import mujoco
from PIL import Image

PKG = Path.home() / ".cache/sims/ekumen-lekiwi/packages/lekiwi_sim/lekiwi_sim"
sys.path.insert(0, str(PKG.parent))
from lekiwi_sim.kinematics import LeKiwiMobileBase

OUT = Path(__file__).parent / "run"
SCENE = PKG / "assets/scene.xml"
WHEELS = ("base_left_wheel", "base_right_wheel", "base_back_wheel")


def body_twist(m, d, base):
    """Planar velocity of the base in its own frame [vx, vy, omega]."""
    v = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, base, v, 1)   # local frame: [rot, lin]
    return np.array([v[3], v[4], v[2]])


def cpu():
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)
    kin = LeKiwiMobileBase(wheel_radius=0.05, robot_base_radius=0.125)
    base = m.body("base_plate_layer_1_link").id
    acts = [m.actuator(w).id for w in WHEELS]
    res = {"timestep": m.opt.timestep, "nbody": m.nbody, "ngeom": m.ngeom, "nv": m.nv, "nu": m.nu,
           "cameras": [m.camera(i).name for i in range(m.ncam)], "tracking": {}}
    mujoco.mj_forward(m, d)
    for _ in range(int(1.0 / m.opt.timestep)):          # settle
        mujoco.mj_step(m, d)
    for name, cmd in (("forward", [0.15, 0, 0]), ("left", [0, 0.15, 0]), ("rotate", [0, 0, 1.0])):
        w = kin.inverse_kinematics(np.array(cmd, float))
        d.ctrl[acts] = np.clip(w, -3.14, 3.14)
        got = []
        for k in range(int(2.0 / m.opt.timestep)):
            mujoco.mj_step(m, d)
            if k * m.opt.timestep > 1.0:
                got.append(body_twist(m, d, base))
        res["tracking"][name] = {"commanded": cmd, "wheel_rad_s": np.round(w, 3).tolist(),
                                 "achieved_mean": np.round(np.mean(got, 0), 3).tolist()}
    d.ctrl[acts] = 0
    t = time.perf_counter()
    n = 4000
    for _ in range(n):
        mujoco.mj_step(m, d)
    res["physics_steps_per_s"] = n / (time.perf_counter() - t)
    res["sim_seconds_per_wall_second"] = res["physics_steps_per_s"] * m.opt.timestep
    cam = m.camera(0).name
    for r in (64, 128):
        ren = mujoco.Renderer(m, r, r)
        ren.update_scene(d, camera=cam)
        img = ren.render()
        t = time.perf_counter()
        for _ in range(200):
            ren.update_scene(d, camera=cam); ren.render()
        res[f"render_{r}_fps"] = 200 / (time.perf_counter() - t)
        Image.fromarray(img).resize((256, 256), Image.NEAREST).save(OUT / f"img_lekiwi_front_{r}.png")
    ren = mujoco.Renderer(m, 256, 256)
    c = mujoco.MjvCamera(); c.lookat[:] = d.xpos[base]; c.distance = 0.9; c.elevation = -30; c.azimuth = 140
    ren.update_scene(d, camera=c)
    Image.fromarray(ren.render()).save(OUT / "img_lekiwi_third.png")
    return res


def warp(nworlds=(16, 256)):
    import warp as wp
    import mujoco_warp as mjw
    wp.init()
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    res = {}
    for n in nworlds:
        try:
            mw = mjw.put_model(m)
            dw = mjw.make_data(m, nworld=n, nconmax=64, njmax=400)
            kin = LeKiwiMobileBase(wheel_radius=0.05, robot_base_radius=0.125)
            ctrl = np.zeros((n, m.nu), np.float32)
            for i, w in enumerate(WHEELS):
                ctrl[:, m.actuator(w).id] = kin.inverse_kinematics(np.array([0.15, 0, 0]))[i]
            wp.copy(dw.ctrl, wp.array(ctrl))
            mjw.step(mw, dw)
            steps = int(0.1 / m.opt.timestep)                # one 10 Hz agent frame
            with wp.ScopedCapture() as cap:
                for _ in range(steps):
                    mjw.step(mw, dw)
            for _ in range(10):
                wp.capture_launch(cap.graph)
            wp.synchronize()
            t = time.perf_counter()
            for _ in range(10):
                wp.capture_launch(cap.graph)
            wp.synchronize()
            phys = (time.perf_counter() - t) / 10
            base = m.body("base_plate_layer_1_link").id
            x = dw.xpos.numpy()[:, base]
            res[str(n)] = {"steps_per_frame": steps, "physics_s_per_frame": phys, "frames_per_s": n / phys,
                           "base_x_after_3s_mean": float(x[:, 0].mean())}
            print(n, res[str(n)], flush=True)
        except Exception as e:
            res[str(n)] = {"error": repr(e)[:500]}
            print(n, "failed", repr(e)[:500], flush=True)
            break
    return res


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    parts = sys.argv[1:] or ["cpu", "warp"]
    out = {}
    for p in parts:
        out[p] = {"cpu": cpu, "warp": warp}[p]()
        print(p, json.dumps(out[p], default=float)[:1500], flush=True)
    prev = json.loads((OUT / "lekiwi.json").read_text()) if (OUT / "lekiwi.json").exists() else {}
    (OUT / "lekiwi.json").write_text(json.dumps({**prev, **out}, indent=1, default=float))   # keep other parts
