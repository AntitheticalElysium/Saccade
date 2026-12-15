"""Isaac Sim 6.2 (full Kit, RTX renderer, PhysX) on this laptop: does it start, import the scouting rover MJCF,
render the rover camera, and at what rate and memory? Each stage is recorded; a failure stops later stages.

Usage (Isaac Lab .venv-isaacsim, GPU free):  OMNI_KIT_ACCEPT_EULA=YES python bench_isaacsim.py
Writes run/isaacsim.json and run/img_isaacsim_wide.png. Needs run/scene.xml (written by bench_newton.py or here).
"""

import json
import os
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "run"
RES = int(os.environ.get("RES", "128"))
res = {"resolution": RES, "stages": {}}


def gpu_mib():
    return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip())


def record(stage, **kw):
    res["stages"][stage] = {**kw, "gpu_mib_used": gpu_mib(),
                            "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    (OUT / "isaacsim.json").write_text(json.dumps(res, indent=1, default=str))
    print(stage, res["stages"][stage], flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    sys.path.insert(0, str(HERE))
    if not (OUT / "scene.xml").exists():
        import scene as S
        (OUT / "scene.xml").write_text(S.mjcf(0)[0])
    base = gpu_mib()
    res["gpu_mib_before"] = base
    t = time.perf_counter()
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})
    record("startup", seconds=time.perf_counter() - t)
    try:
        t = time.perf_counter()
        from isaacsim.asset.importer.mjcf import MJCFImporter, MJCFImporterConfig
        cfg = MJCFImporterConfig(mjcf_path=str(OUT / "scene.xml"), usd_path=str(OUT / "isaac_usd"), import_scene=True)
        usd = MJCFImporter(cfg).import_mjcf()
        import omni.usd
        omni.usd.get_context().open_stage(str(usd))
        for _ in range(10):
            app.update()
        stage = omni.usd.get_context().get_stage()
        lights_imported = [p.GetPath().pathString for p in stage.Traverse() if "Light" in p.GetTypeName()]
        from pxr import UsdLux, Gf                 # the MJCF importer brings no lights: add the sun and a sky
        sun = UsdLux.DistantLight.Define(stage, "/World/sun")
        sun.CreateIntensityAttr(3000.0)
        sun.AddRotateXYZOp().Set(Gf.Vec3f(-40.0, 30.0, 0.0))
        UsdLux.DomeLight.Define(stage, "/World/sky").CreateIntensityAttr(800.0)
        for _ in range(5):
            app.update()
        prims = [p.GetPath().pathString for p in stage.Traverse()]
        rover = [p for p in prims if p.split("/")[-1] == "rover"]
        record("mjcf_import", seconds=time.perf_counter() - t, usd=str(usd), prims=len(prims), rover=rover[:3],
               lights_imported=lights_imported,
               sample=prims[:12])
        from isaacsim.sensors.experimental.rtx import RtxCamera, CameraSensor
        import isaacsim.core.experimental.utils.app as app_utils
        t = time.perf_counter()
        # rover frame: x forward, z up; USD cameras look along -z with +y up: rotate so -z -> +x, +y -> +z (wxyz)
        cam = RtxCamera(f"{rover[0]}/scout_wide", tick_rate=0.0, translations=[[0.31, 0.0, 0.06]],
                        orientations=[[0.5, 0.5, -0.5, -0.5]])     # 6.2 API (the bundled skill doc's kwargs are stale)
        try:
            cam.camera.set_clipping_ranges(0.04, 200.0)
        except AttributeError:
            pass
        sensor = CameraSensor(cam, resolution=(RES, RES), annotators=["rgb"])
        app_utils.play(commit=True)
        for _ in range(5):
            app.update()
        img = sensor.get_data("rgb")
        record("camera", seconds=time.perf_counter() - t, shape=str(getattr(img, "shape", type(img))))
        t = time.perf_counter()
        n = 100
        for _ in range(n):
            app.update()
            img = sensor.get_data("rgb")
        dt = time.perf_counter() - t
        import numpy as np
        a = img[0] if isinstance(img, tuple) else img
        a = a.numpy() if hasattr(a, "numpy") else np.asarray(a)
        record("frames", frames=n, seconds=dt, fps=n / dt, gpu_mib_above_before=gpu_mib() - base,
               image_shape=list(a.shape), image_mean=float(a[..., :3].mean()), image_std=float(a[..., :3].std()))
        from PIL import Image
        Image.fromarray(np.asarray(a)[..., :3].astype(np.uint8)).resize((256, 256), Image.NEAREST).save(
            OUT / "img_isaacsim_wide.png")
    except Exception:
        res["error"] = traceback.format_exc()[-3000:]
        (OUT / "isaacsim.json").write_text(json.dumps(res, indent=1, default=str))
        print(res["error"], flush=True)
    app.close()


if __name__ == "__main__":
    main()
