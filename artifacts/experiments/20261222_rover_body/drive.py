"""Does the rover move as commanded, climb what its real counterpart climbs, and what does it cost? (RESULTS.md)
    MUJOCO_GL=egl ~/.cache/sims/mujoco-venv/bin/python drive.py [--pictures DIR]"""
import math, os, sys, time
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

import rover as V

FLOOR = lambda mu: f'<geom name="floor" type="plane" size="30 30 .1" {V.ground(mu)} rgba=".62 .42 .28 1"/>'


def run(r, v, w, seconds, settle=1.0):
    for _ in range(int(settle * r.RATE)):
        r.command(0, 0), r.step()
    p0, y0, *_ = r.pose()
    path, amps, yaw, last, grip = 0.0, [], 0.0, y0, set()
    for _ in range(int(seconds * r.RATE)):
        r.command(v, w)
        a, q = r.pose()[0], r.step()
        p, y, pitch, roll = r.pose()
        grip |= set(r.grip())
        path, amps, yaw, last = path + np.linalg.norm(p[:2] - a[:2]), [*amps, q["amps"].sum()], yaw + (y - last + math.pi) % (2 * math.pi) - math.pi, y
    return dict(moved=p - p0, path=path, yaw=yaw, amps=np.mean(amps), pitch=pitch, roll=roll, battery=q["battery"], grip=sorted(grip), up=r.d.body("rover").xmat[8])


def main():
    r = V.Rover(FLOOR(0.7))
    for _ in range(10):
        r.command(0, 0), r.step()
    tyre = [r.d.geom(f"{a}_tyre_{b}").id for a, b in r.wheels]
    load = {g: 0.0 for g in tyre}
    f = np.zeros(6)
    for i in range(r.d.ncon):
        mujoco.mj_contactForce(r.m, r.d, i, f)
        for g in r.d.contact[i].geom:
            if g in load:
                load[g] += f[0]
    print(f"mass {r.m.body_subtreemass[r.m.body('rover').id]:.1f} kg, {r.m.nv} degrees of freedom; at rest the six wheels carry {[round(float(x), 1) for x in load.values()]} N; body height {r.pose()[0][2]:.3f} m")
    for v in (0.2, 0.5, 1.0, 1.5):
        q = run(V.Rover(FLOOR(0.7)), v, 0, 6)
        print(f"straight at {v} m/s for 6 s: {q['moved'][0]:.2f} m, {abs(q['moved'][1]) * 100:.1f} cm aside, {q['amps']:.1f} A")
    for v, w in ((0.5, 0.5), (0.5, -0.5), (0.3, 0.6), (0.0, 0.6), (0.0, -1.0)):
        q = run(V.Rover(FLOOR(0.7)), v, w, 6)
        print(f"turn: {v} m/s, {w} rad/s for 6 s: turned {q['yaw']:.2f} of {6 * w:.2f} rad, path {q['path']:.2f} m, {q['amps']:.1f} A")
    for h in (0.04, 0.08, 0.12, 0.16, 0.20):
        q = run(V.Rover(FLOOR(0.7) + f'<geom type="box" size="4 2 {h / 2}" pos="4.6 0 {h / 2}" {V.ground(0.7)}/>'), 0.25, 0, 12)
        print(f"step of {h * 100:.0f} cm at 0.25 m/s: {'climbed' if q['moved'][2] > h - 0.03 and q['up'] > 0.9 else 'stopped'} (rose {q['moved'][2] * 100:.0f} cm), {q['amps']:.1f} A")
    for deg in (10, 20, 30, 35):
        t = math.radians(deg)
        ramp = lambda mu: f'<geom type="box" size="4 2 .1" pos="{0.8 + 4 * math.cos(t) + 0.1 * math.sin(t)} 0 {4 * math.sin(t) - 0.1 * math.cos(t)}" euler="0 {-deg} 0" {V.ground(mu)}/>'
        q = run(V.Rover(FLOOR(0.7) + ramp(0.7)), 0.4, 0, 12)
        print(f"slope of {deg} degrees at 0.4 m/s: rose {q['moved'][2]:.2f} m in 12 s, {q['amps']:.1f} A")
        for mu in (0.7, 0.4, 0.2) if deg == 20 else ():
            r = V.Rover(FLOOR(mu) + ramp(mu))
            q = run(r, 0.4, 0, 12)
            assert q["grip"] == [mu], q["grip"]                          # the ground's friction is the one in force
            print(f"  the same slope, friction {mu} (measured {q['grip'][0]}): advanced {q['moved'][0]:.2f} m, rose {q['moved'][2]:.2f} m in 12 s")
    r = V.Rover(FLOOR(0.7))
    r.wh = 0.002
    for _ in range(25):
        r.command(0.5, 0), r.step()
    a = r.pose()[0][0]
    for _ in range(25):
        r.command(0.5, 0), r.step()
    print(f"empty battery: charge {r.wh:.3f} Wh, then {r.pose()[0][0] - a:.3f} m in 5 s")
    for size in (0, 12, 30):
        land = f'<geom type="hfield" hfield="land" {V.ground(0.7)}/>' if size else FLOOR(0.7)
        r = V.Rover(land, f'<hfield name="land" nrow="64" ncol="64" size="{size} {size} 1.2 .2"/>' if size else "")
        cam, scene = mujoco.MjvCamera(), mujoco.MjvScene(r.m, maxgeom=200)
        cam.type, cam.fixedcamid = mujoco.mjtCamera.mjCAMERA_FIXED, r.m.camera("mast").id
        mujoco.mjv_updateScene(r.m, r.d, mujoco.MjvOption(), None, cam, mujoco.mjtCatBit.mjCAT_ALL, scene)
        near, far = scene.camera[0].frustum_near, scene.camera[0].frustum_far
        assert abs(near - V.NEAR) < 1e-3 and abs(far - V.FAR) < 0.1
        print(f"camera on {'a plane' if not size else f'{2 * size} m of terrain'}: sees from {near:.2f} to {far:.0f} m")
    r, t = V.Rover(FLOOR(0.7)), time.time()
    for _ in range(100):
        r.command(0.5, 0.2), r.step()
    s = time.time() - t
    ren = mujoco.Renderer(r.m, V.CAMERA["pixels"], V.CAMERA["pixels"])
    t = time.time()
    for _ in range(50):
        ren.update_scene(r.d, "mast"), ren.render(), ren.enable_depth_rendering(), ren.render(), ren.disable_depth_rendering()
    print(f"speed: {100 / s:.0f} commands per second ({20 / s:.0f}x real time), colour and depth in {(time.time() - t) * 20:.1f} ms")
    hours = V.BATTERY_WH * 0.8 / (12 * 6 * V.IDLE_AMPS + V.COMPUTE_W)
    q = run(V.Rover(FLOOR(0.7)), 0.5, 0, 6)
    print(f"battery: about {V.BATTERY_WH / (12 * q['amps'] + V.COMPUTE_W):.1f} h driving at 0.5 m/s")
    if "--pictures" in sys.argv:
        pictures(sys.argv[sys.argv.index("--pictures") + 1])


def pictures(out):
    from PIL import Image
    g = np.random.default_rng(1)
    n = 240
    k = np.fft.fftfreq(n)[:, None] ** 2 + np.fft.fftfreq(n)[None] ** 2
    h = np.fft.ifft2(np.fft.fft2(g.normal(size=(n, n))) / (k + 2e-4) ** 1.1).real
    h = (h - h.min()) / np.ptp(h)
    assets = f'<hfield name="land" nrow="{n}" ncol="{n}" size="12 12 1.2 .2"/><texture name="soil" type="2d" builtin="flat" mark="random" random=".25" rgb1=".60 .38 .24" markrgb=".45 .28 .18" width="512" height="512"/><material name="soil" texture="soil" texrepeat="14 14"/>'
    ground = lambda x, y: 1.2 * h[int((y / 24 + .5) * (n - 1)), int((x / 24 + .5) * (n - 1))]
    rocks = "".join(f'<geom type="ellipsoid" pos="{x:.2f} {y:.2f} {ground(x, y) + c * .5:.2f}" size="{a:.2f} {b:.2f} {c:.2f}" euler="0 0 {e:.0f}" {V.ground(0.8)} rgba="{.42 + t} {.3 + t} {.24 + t} 1"/>'
                    for x, y, a, b, c, e, t in zip(g.uniform(-9, 9, 90), g.uniform(-9, 9, 90), g.uniform(.06, .3, 90), g.uniform(.06, .25, 90),
                                                      g.uniform(.05, .22, 90), g.uniform(0, 180, 90), g.uniform(-.06, .08, 90)) if x * x + y * y > 1)
    r = V.Rover('<geom name="land" type="hfield" hfield="land" material="soil" ' + V.ground(0.7) + '/>' + rocks, assets)
    r.m.hfield_data[:] = h.ravel()
    r.d.qpos[2] = 1.2 * h[n // 2 - 8:n // 2 + 8, n // 2 - 8:n // 2 + 8].max() + 0.33
    big, small = mujoco.Renderer(r.m, 640, 960), mujoco.Renderer(r.m, V.CAMERA["pixels"], V.CAMERA["pixels"])
    for i in range(60):
        r.command(0.4 if i > 5 else 0, 0.15), r.step()
    big.update_scene(r.d, "chase"), Image.fromarray(big.render()).save(f"{out}/rover_chase.png")
    small.update_scene(r.d, "mast")
    rgb = small.render().copy()
    small.enable_depth_rendering(), small.update_scene(r.d, "mast")
    d = np.log(np.clip(small.render(), .1, 60) / .1) / np.log(600)
    Image.fromarray(np.concatenate([rgb, (255 * d[..., None]).astype(np.uint8).repeat(3, 2)], 1)).resize((1008, 504), 0).save(f"{out}/rover_mast.png")
    p = r.pose()
    print(f"rough ground, 12 s: at {np.round(p[0], 2)}, pitch {p[2]:.0f}, roll {p[3]:.0f} degrees")


if __name__ == "__main__":
    main()
