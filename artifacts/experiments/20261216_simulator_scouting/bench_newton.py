"""The scouting rover scene in Newton (Isaac Lab 3.0's kit-less backend): MJCF import, MuJoCo Warp physics through
SolverMuJoCo, and Newton's tiled ray-traced camera following each world's rover.

Usage (Isaac Lab venv, GPU free):  python bench_newton.py
Writes run/newton.json and run/img_newton_*.png. The rover idles (no controls), so physics is a contact-load floor.
Physics is timed as a captured CUDA graph of the 20 steps, as in bench_mujoco.py's MuJoCo Warp timing.
"""

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp

import newton
from newton.sensors import SensorTiledCamera

sys.path.insert(0, str(Path(__file__).parent))
import scene as S

OUT = Path(__file__).parent / "run"
SUB, RES_WIDE, RES_EYE = 20, 128, 64


def gpu_mib():
    return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip())


def quat_xyaxes(x, y):
    """Quaternion (x, y, z, w) of a camera whose image x/y axes are the given world vectors (looks along -z)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    R = np.stack([x, y, np.cross(x, y)], 1)
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    return wp.quatf((R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w)


@wp.kernel
def follow(body_q: wp.array[wp.transformf], rover: wp.array[wp.int32], offset: wp.transformf,
           out: wp.array2d[wp.transformf]):
    w = wp.tid()
    out[0, w] = wp.transform_multiply(body_q[rover[w]], offset)


def run(n, xml_path):
    t0 = time.perf_counter()
    one = newton.ModelBuilder()
    one.add_mjcf(str(xml_path), force_show_colliders=True)   # untyped MJCF geoms import as colliders, hidden from cameras otherwise
    b = newton.ModelBuilder()
    for _ in range(n):
        b.begin_world()
        b.add_builder(one)
        b.end_world()
    model = b.finalize()
    build_s = time.perf_counter() - t0
    names = list(model.body_label) if hasattr(model, "body_label") else list(model.body_key)
    rover = wp.array(np.array([i for i, k in enumerate(names) if k.split("/")[-1] == "rover"], np.int32))
    assert len(rover) == n, (len(rover), names[:20])
    solver = newton.solvers.SolverMuJoCo(model, nconmax=96, njmax=600)
    s0, s1, ctl = model.state(), model.state(), model.control()
    contacts = None
    dt = S.TIMESTEP

    def physics():
        nonlocal s0, s1
        for _ in range(SUB):
            s0.clear_forces()
            solver.step(s0, s1, ctl, contacts, dt)
            s0, s1 = s1, s0

    physics()                                    # compile; SUB is even, so the swaps return s0, s1 to their objects
    with wp.ScopedCapture() as cap:              # the same CUDA-graph capture the MuJoCo Warp timing uses
        physics()
    for _ in range(3):
        wp.capture_launch(cap.graph)
    wp.synchronize()
    t = time.perf_counter()
    for _ in range(10):
        wp.capture_launch(cap.graph)
    wp.synchronize()
    phys = (time.perf_counter() - t) / 10

    cams = {}
    for name, res, fov, off in (("wide", RES_WIDE, 110.0, (0.31, 0, 0.06)), ("eye", RES_EYE, 40.0, (0.2, 0, 0.62))):
        sensor = SensorTiledCamera(model=model)
        sensor.default_render_config.enable_shadows = False
        sensor.default_render_config.enable_textures = True
        sensor.utils.create_default_light(enable_shadows=False)
        rays = sensor.utils.compute_camera_rays_pinhole(res, res, camera_fovs=math.radians(fov))
        img = sensor.utils.create_color_image_output(res, res, 1)
        tf = wp.empty((1, n), dtype=wp.transformf)
        offset = wp.transformf(wp.vec3f(*off), quat_xyaxes((0, -1, 0), (0, 0, 1)))
        cams[name] = (sensor, rays, img, tf, offset)

    def render():
        model.bvh_refit_shapes(s0)
        for sensor, rays, img, tf, offset in cams.values():
            wp.launch(follow, n, [s0.body_q, rover, offset], outputs=[tf])
            sensor.update(s0, tf, rays, color_image=img, clear_data=SensorTiledCamera.GRAY_CLEAR_DATA)

    render()
    wp.synchronize()
    t = time.perf_counter()
    for _ in range(10):
        render()
    wp.synchronize()
    ren = (time.perf_counter() - t) / 10
    for name, (sensor, rays, img, tf, offset) in cams.items():
        rgba = sensor.utils.to_rgba_from_color(img).numpy()          # (world * camera, H, W, 4)
        from PIL import Image
        Image.fromarray(rgba[0, ..., :3]).resize((256, 256), Image.NEAREST).save(OUT / f"img_newton_{name}.png")
    return {"build_s": build_s, "physics_s_per_frame": phys, "render_s_per_frame": ren,
            "agent_frames_per_s": n / (phys + ren), "physics_only_frames_per_s": n / phys,
            "render_only_frames_per_s": n / ren}


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    wp.init()
    xml, h = S.mjcf(0)
    xml_path = OUT / "scene.xml"
    xml_path.write_text(xml)
    res = {"newton": newton.__version__, "warp": wp.__version__}
    base = gpu_mib()
    for n in (16, 64, 256):
        try:
            r = run(n, xml_path)
            r["gpu_mib_above_baseline"] = gpu_mib() - base
            res[str(n)] = r
            print(n, r, flush=True)
        except Exception as e:
            res[str(n)] = {"error": repr(e)[:600]}
            print(n, "failed", repr(e)[:600], flush=True)
            break
    (OUT / "newton.json").write_text(json.dumps(res, indent=1))
