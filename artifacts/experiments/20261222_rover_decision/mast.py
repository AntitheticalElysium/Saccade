"""Read physical joint and actuator ranges, measure an actual step response, size the data stream."""

from drive import *


def main():
    angles = {}
    for seed in TEST:
        m = scene.build(seed)[0]
        d = settled(m)
        start = d.cam("wide").xpos - d.cam("eye").xpos
        d.ctrl[4] = np.deg2rad(45.0)
        trial = []
        for _ in range(4):
            step(m, d, (10, 0))
            trial.append(float(np.degrees(d.joint("pan").qpos[0])))
        angles[seed] = trial
    geom = {
        k: dict(joint=m.joint(k).range.tolist(), actuator=m.actuator(k).ctrlrange.tolist())
        for k in ["pan", "tilt"]
    }
    rays = {
        str(w): {str(frames): w * w * 3 * frames / 2**30 for frames in [300000, 3000000, 5100000]}
        for w in (63, 126, 252)
    }
    props = {
        "fovy": m.cam_fovy.tolist(),
        "lens_separation_m": float(np.linalg.norm(start)),
        "range": geom,
        "pan_degrees": angles,
        "median": np.median(list(angles.values()), axis=0).tolist(),
        "raw_GiB": rays,
    }
    print(geom, props["median"], rays)
    Path("mast.json").write_text(json.dumps(props, indent=1) + "\n")


if __name__ == "__main__":
    main()
