"""Throughput and capability of MuJoCo (CPU physics + OpenGL/EGL) and MuJoCo Warp (GPU physics + batch ray caster)
on the scouting rover scene. One agent frame = 20 physics steps (10 Hz) + the wide camera at RES_WIDE + the eye at RES_EYE.

Usage (the project's sims venv, GPU free):  python bench_mujoco.py cpu|procs|warp|change|all
Writes run/mujoco_<part>.json and sample images run/img_*.png.
"""

import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import mujoco
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import scene as S

OUT = Path(__file__).parent / "run"
SUB = 20                    # physics steps per agent frame
RES_WIDE, RES_EYE = 128, 64


def gpu_mib(pid=None):
    """Used GPU memory [MiB]: this process's if listed, else the whole device."""
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout
    for line in q.strip().splitlines():
        p, mem = [x.strip() for x in line.split(",")]
        if pid is not None and int(p) == pid:
            return int(mem)
    tot = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(tot.strip())


def night(m, on):
    sun, lamp = m.light("sun").id, m.light("headlamp").id
    m.light_diffuse[sun] = [.03, .03, .05] if on else [.85, .85, .8]
    m.light_diffuse[lamp] = [1.0, .95, .85] if on else [0, 0, 0]
    m.vis.headlight.ambient[:] = .03 if on else .25


def save(img, name):
    Image.fromarray(img).resize((256, 256), Image.NEAREST).save(OUT / f"img_{name}.png")


# ---------------------------------------------------------------- CPU: one process
def cpu():
    m, _, _ = S.build(0)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    res = {}
    t = time.perf_counter()
    for _ in range(2000):
        mujoco.mj_step(m, d)
    res["physics_steps_per_s"] = 2000 / (time.perf_counter() - t)
    for r in (64, 128, 256):
        ren = mujoco.Renderer(m, r, r)
        for _ in range(5):
            ren.update_scene(d, camera="wide"); ren.render()
        t = time.perf_counter()
        for _ in range(200):
            ren.update_scene(d, camera="wide"); img = ren.render()
        res[f"render_wide_{r}_fps"] = 200 / (time.perf_counter() - t)
        ren.close()
    wide, eye = mujoco.Renderer(m, RES_WIDE, RES_WIDE), mujoco.Renderer(m, RES_EYE, RES_EYE)
    rng = np.random.default_rng(0)
    t = time.perf_counter()
    for f in range(200):
        d.ctrl[:4] = S.drive(8.0, rng.uniform(-3, 3))
        d.ctrl[4:] = rng.uniform(-90, 90), rng.uniform(-30, 20)
        for _ in range(SUB):
            mujoco.mj_step(m, d)
        wide.update_scene(d, camera="wide"); a = wide.render()
        eye.update_scene(d, camera="eye"); b = eye.render()
    res["agent_frames_per_s_one_process"] = 200 / (time.perf_counter() - t)
    save(a, "cpu_wide_day"); save(b, "cpu_eye_day")
    night(m, True)
    wide.update_scene(d, camera="wide"); save(wide.render(), "cpu_wide_night")
    res["gpu_mib_this_process"] = gpu_mib(os.getpid())
    return res


# ---------------------------------------------------------------- CPU: many processes
def _worker(args):
    seed, frames, q = args
    m, _, _ = S.build(seed)
    d = mujoco.MjData(m)
    wide, eye = mujoco.Renderer(m, RES_WIDE, RES_WIDE), mujoco.Renderer(m, RES_EYE, RES_EYE)
    rng = np.random.default_rng(seed)
    q.put("ready")
    t = time.perf_counter()
    for f in range(frames):
        d.ctrl[:4] = S.drive(8.0, rng.uniform(-3, 3))
        for _ in range(SUB):
            mujoco.mj_step(m, d)
        wide.update_scene(d, camera="wide"); wide.render()
        eye.update_scene(d, camera="eye"); eye.render()
    return frames / (time.perf_counter() - t)


def procs():
    res = {}
    ctx = mp.get_context("spawn")
    for n in (1, 4, 8, 11):
        with ctx.Manager() as man:
            q = man.Queue()
            with ctx.Pool(n) as pool:
                t = time.perf_counter()
                rates = pool.map(_worker, [(s, 300, q) for s in range(n)])
                wall = time.perf_counter() - t
        res[f"{n}_processes_agent_frames_per_s"] = sum(rates)
        res[f"{n}_processes_wall_s"] = wall
        print(n, "processes", round(sum(rates)), "frames/s", flush=True)
    return res


# ---------------------------------------------------------------- GPU: MuJoCo Warp
def warp_bench(nworlds=(16, 64, 256, 1024), shadows=False):
    import warp as wp
    import mujoco_warp as mjw
    wp.init()
    m, _, _ = S.build(0)
    res = {"warp": wp.__version__, "mujoco_warp": mjw.__version__ if hasattr(mjw, "__version__") else "?"}
    cam_wide, cam_eye = m.camera("wide").id, m.camera("eye").id
    cams = [None, None]
    cams[cam_wide], cams[cam_eye] = (RES_WIDE, RES_WIDE), (RES_EYE, RES_EYE)
    base = gpu_mib()
    for n in nworlds:
        try:
            mw = mjw.put_model(m, batch_sizes={"light_diffuse": n})
            dw = mjw.make_data(m, nworld=n, nconmax=96, njmax=600)
            rng = np.random.default_rng(1)
            # every world: its own controls; half the worlds at night (per-world sun and headlamp)
            diff = np.tile(m.light_diffuse[None], (n, 1, 1)).astype(np.float32)
            sun, lamp = m.light("sun").id, m.light("headlamp").id
            diff[n // 2:, sun] = [.03, .03, .05]
            diff[n // 2:, lamp] = [1.0, .95, .85]
            mw.light_diffuse = wp.array(diff, dtype=wp.vec3)
            ctrl = np.zeros((n, m.nu), np.float32)
            for i in range(n):
                ctrl[i, :4] = S.drive(8.0, rng.uniform(-3, 3))
                ctrl[i, 4:] = rng.uniform(-90, 90), rng.uniform(-30, 20)
            wp.copy(dw.ctrl, wp.array(ctrl))
            mjw.step(mw, dw)                     # compile kernels
            with wp.ScopedCapture() as cap:
                for _ in range(SUB):
                    mjw.step(mw, dw)
            graph = cap.graph
            for _ in range(3):
                wp.capture_launch(graph)
            wp.synchronize()
            t = time.perf_counter()
            for _ in range(10):
                wp.capture_launch(graph)
            wp.synchronize()
            phys = (time.perf_counter() - t) / 10
            rc = mjw.create_render_context(m, nworld=n, cam_res=cams, render_rgb=True, render_depth=False,
                                           use_shadows=shadows)
            out_w = wp.empty((n, RES_WIDE, RES_WIDE), dtype=wp.vec3)
            out_e = wp.empty((n, RES_EYE, RES_EYE), dtype=wp.vec3)

            def render():
                mjw.refit_bvh(mw, dw, rc)
                mjw.render(mw, dw, rc)
                mjw.get_rgb(rc, cam_wide, out_w)
                mjw.get_rgb(rc, cam_eye, out_e)

            for _ in range(3):
                render()
            wp.synchronize()
            t = time.perf_counter()
            for _ in range(10):
                render()
            wp.synchronize()
            ren = (time.perf_counter() - t) / 10
            mem = gpu_mib() - base
            res[str(n)] = {"physics_s_per_frame": phys, "render_s_per_frame": ren,
                           "agent_frames_per_s": n / (phys + ren), "physics_only_frames_per_s": n / phys,
                           "render_only_frames_per_s": n / ren, "gpu_mib_above_baseline": mem}
            print(n, res[str(n)], flush=True)
            if n == nworlds[0]:
                for k, i in (("day", 0), ("night", n - 1)):
                    a = (np.clip(out_w.numpy()[i], 0, 1) * 255).astype(np.uint8)
                    b = (np.clip(out_e.numpy()[i], 0, 1) * 255).astype(np.uint8)
                    save(a, f"warp_wide_{k}{'_shadow' if shadows else ''}")
                    save(b, f"warp_eye_{k}{'_shadow' if shadows else ''}")
            del rc, out_w, out_e, dw, mw, graph
        except Exception as e:                      # record the failure (e.g. out of memory) and stop scaling
            res[str(n)] = {"error": repr(e)[:400]}
            print(n, "failed", repr(e)[:400], flush=True)
            break
    return res


# ---------------------------------------------------------------- lifelong-world operations
def change():
    """Operations a never-resetting world needs, on CPU MuJoCo: move an object, flip day/night, add a new
    obstacle in place while preserving the running state (MjSpec + recompile)."""
    xml, h = S.mjcf(0)
    spec = mujoco.MjSpec.from_string(xml)
    m = spec.compile()
    d = mujoco.MjData(m)
    d.ctrl[:4] = S.drive(8.0, 0.0)
    for _ in range(2000):
        mujoco.mj_step(m, d)
    rover = m.body("rover").id
    before = d.xpos[rover].copy(), d.time
    res = {}
    # move item0 to a new place (a free body: write its qpos)
    adr = m.jnt_qposadr[m.body("item0").jntadr[0]]
    d.qpos[adr:adr + 3] = [2.0, 2.0, S.ground(h, 2.0, 2.0) + 0.5]
    mujoco.mj_forward(m, d)
    res["moved_item0_to"] = d.xpos[m.body("item0").id].round(2).tolist()
    # add a new rock in front of the rover without resetting
    t = time.perf_counter()
    spec.worldbody.add_geom(name="new_rock", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=[0.5, 0.5, 0.4],
                            pos=[before[0][0] + 3, before[0][1], S.ground(h, before[0][0] + 3, before[0][1])],
                            rgba=[.6, .2, .2, 1])
    m2, d2 = spec.recompile(m, d)
    res["recompile_s"] = time.perf_counter() - t
    mujoco.mj_forward(m2, d2)
    res["rover_before"] = before[0].round(3).tolist()
    res["rover_after_recompile"] = d2.xpos[m2.body("rover").id].round(3).tolist()
    res["time_preserved"] = d2.time == before[1]
    res["ngeom_before_after"] = [m.ngeom, m2.ngeom]
    ren = mujoco.Renderer(m2, 128, 128)
    ren.update_scene(d2, camera="wide"); save(ren.render(), "cpu_wide_new_rock")
    return res


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    parts = sys.argv[1:] or ["all"]
    if "all" in parts:
        parts = ["cpu", "change", "procs", "warp"]
    for p in parts:
        r = {"cpu": cpu, "procs": procs, "warp": warp_bench, "change": change,
             "warp_shadow": lambda: warp_bench((16, 256), shadows=True)}[p]()
        (OUT / f"mujoco_{p}.json").write_text(json.dumps(r, indent=1, default=float))
        print(p, json.dumps(r, default=float)[:1500], flush=True)
