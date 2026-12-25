"""The scouting rover scene in Genesis World (genesis-world 1.6, Madrona BatchRenderer): MJCF import, batched
physics, and a rover-attached camera across environments. Each stage is recorded; a failure stops later stages.

Usage (genesis venv, GPU free):  python bench_genesis.py
Writes run/genesis.json and run/img_genesis_wide.png. Needs run/scene.xml.
"""

import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "run"
SUB, RES = 20, 128
res = {"stages": {}}


def gpu_mib():
    return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip())


def record(stage, **kw):
    res["stages"][stage] = {**kw, "gpu_mib_used": gpu_mib()}
    (OUT / "genesis.json").write_text(json.dumps(res, indent=1, default=str))
    print(stage, res["stages"][stage], flush=True)


def run(n):
    import genesis as gs
    t = time.perf_counter()
    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=0.005), show_viewer=False,
                     renderer=gs.renderers.BatchRenderer(use_rasterizer=True))
    import scene as S
    hs = 2 * S.SIZE / (S.NROW - 1)
    scene.add_entity(gs.morphs.Terrain(height_field=(HF.T * S.ELEV).astype(np.float32), horizontal_scale=hs,
                                       vertical_scale=1.0, pos=(-S.SIZE, -S.SIZE, 0.0)))
    ent = scene.add_entity(gs.morphs.MJCF(file=str(OUT / "scene_noterrain.xml")))
    cam = scene.add_camera(res=(RES, RES), pos=(0.0, 0.0, 1.5), lookat=(3.0, 0.0, 1.2), fov=110, GUI=False)
    scene.build(n_envs=n)
    link = ent.get_link("rover")
    T = np.eye(4)
    T[:3, :3] = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])   # camera x=-y, y=+z, looks along +x (OpenGL -z)
    T[:3, 3] = [0.31, 0.0, 0.06]
    cam.attach(link, T)
    build = time.perf_counter() - t
    for _ in range(SUB):
        scene.step()
    rgb = cam.render(rgb=True)[0]
    t = time.perf_counter()
    for _ in range(3):
        for _ in range(SUB):
            scene.step()
    gs.tc.sync() if hasattr(gs, "tc") else None
    phys = (time.perf_counter() - t) / 3
    t = time.perf_counter()
    for _ in range(10):
        cam.move_to_attach()
        rgb = cam.render(rgb=True)[0]
    ren = (time.perf_counter() - t) / 10
    a = rgb.cpu().numpy() if hasattr(rgb, "cpu") else np.asarray(rgb)
    from PIL import Image
    Image.fromarray(a.reshape(-1, RES, RES, a.shape[-1])[0, ..., :3].astype(np.uint8)).resize(
        (256, 256), Image.NEAREST).save(OUT / "img_genesis_wide.png")
    scene.destroy() if hasattr(scene, "destroy") else None
    return {"build_s": build, "physics_s_per_frame": phys, "render_s_per_frame": ren,
            "agent_frames_per_s": n / (phys + ren), "physics_only_frames_per_s": n / phys}


HF = None


def main():
    global HF
    OUT.mkdir(exist_ok=True)
    sys.path.insert(0, str(HERE))
    import scene as S
    xml, HF = S.mjcf(0, terrain=False)
    (OUT / "scene_noterrain.xml").write_text(xml)
    import genesis as gs
    t = time.perf_counter()
    gs.init(backend=gs.cuda, logging_level="warning")
    record("init", seconds=time.perf_counter() - t, version=gs.__version__)
    base = gpu_mib()
    for n in (16, 256):
        try:
            r = run(n)
            record(f"n{n}", **r, gpu_mib_above_baseline=gpu_mib() - base)
        except Exception:
            res[f"error_n{n}"] = traceback.format_exc()[-3000:]
            (OUT / "genesis.json").write_text(json.dumps(res, indent=1, default=str))
            print(res[f"error_n{n}"], flush=True)
            break


if __name__ == "__main__":
    main()
