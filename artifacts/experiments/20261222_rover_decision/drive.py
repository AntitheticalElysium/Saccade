"""Survey the original scouting terrain. Only the instructor and judges can see poses."""

import json, sys, time
from pathlib import Path
import numpy as np
import mujoco as mj

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20261216_simulator_scouting"))
import scene

DEV = range(100, 112)
TEST = range(1000, 1048)
ACTIONS = [(10, 0), (8, 5), (8, -5), (0, 11), (0, -11)]
RADIUS = 0.55


def angle(x):
    return np.arctan2(np.sin(x), np.cos(x))


def pose(d):
    b = d.body("rover")
    return np.array([*b.xpos[:2], np.arctan2(b.xmat[3], b.xmat[0])])


def settled(m):
    d = mj.MjData(m)
    mj.mj_step(m, d, nstep=160)
    mj.mj_forward(m, d)
    return d


def wheels(d):
    return -0.1 * np.array([d.joint(j).qpos[0] for j in ["fl", "bl", "fr", "br"]])


def step(m, d, cmd):
    d.ctrl[:4] = scene.drive(*cmd)
    mj.mj_step(m, d, nstep=20)
    mj.mj_forward(m, d)


def odom(q0, q1):
    a, b, c, d = q1 - q0
    return (a + b + c + d) * 0.25, (c + d - a - b)  # difference divided by 0.5m track


def cal():
    rows = []
    for seed in DEV:
        m = scene.build(seed)[0]
        for cmd in ACTIONS[1:]:
            d = settled(m)
            p0, w0 = pose(d), wheels(d)
            for _ in range(9):
                step(m, d, cmd)
            rows.append([odom(w0, wheels(d))[1], angle(pose(d)[2] - p0[2])])
    x, y = np.array(rows).T
    return float((x @ y) / (x @ x))


def choice(p, dest):
    delta = dest - p[:2]
    a = angle(np.arctan2(delta[1], delta[0]) - p[2])
    if abs(a) < 0.12:
        return 0
    return (3 if abs(a) > 0.53 else 1) + int(a < 0)


def mission(m, access="teacher", gain=1.0, save=False, stop=RADIUS, fixes=None):
    d = settled(m)
    goals = [m.geom("pad").pos[:2].copy(), np.zeros(2)]
    p0 = pose(d)
    w0 = wheels(d)
    est = np.zeros(3)
    leg = 0
    hits = []
    log = []
    states = []
    path = []
    errs = []
    for t in range(201):
        p = pose(d)
        path.append(p.copy())
        errs.append([np.linalg.norm(est[:2] - p[:2]), abs(angle(est[2] - p[2]))])
        if save:
            states.append(d.qpos.copy())
        if len(hits) < 2 and np.linalg.norm(p[:2] - goals[len(hits)]) <= RADIUS:
            hits.append(t)
        view = p if access == "teacher" else est
        if np.linalg.norm(view[:2] - goals[leg]) <= stop:
            leg += 1
            if leg == 2:
                break
        if t == 200:
            break
        a = choice(view, goals[leg])
        log.append(a)
        step(m, d, ACTIONS[a])
        p1 = pose(d)
        w1 = wheels(d)
        distance, yaw = odom(w0, w1)
        yaw = angle(p1[2] - p0[2]) if access == "heading" else gain * yaw
        h = est[2] + yaw / 2.0
        est += np.array([distance * np.cos(h), distance * np.sin(h), yaw])
        if fixes is not None and (t+1)%10==0:
            est[:2]=p1[:2]+fixes[(t+1)//10-1]
        w0, p0 = w1, p1
    info = dict(
        real=hits,
        done=leg == 2,
        steps=t,
        error_m=errs[-1][0],
        error_deg=float(np.degrees(errs[-1][1])),
        home_m=np.linalg.norm(path[-1][:2]),
        counts=np.bincount(log, minlength=5).tolist(),
    )
    return info, np.asarray(path), np.array(log), np.array(states)


def assess():
    start = time.monotonic()
    gain = cal()
    print("turn scale", gain, flush=True)
    rows = {}
    traces = {}
    for seed in TEST:
        m = scene.build(seed)[0]
        results = {}
        for arm in ["teacher", "wheels", "calibrated", "heading"]:
            score, path, cmd, q = mission(m, arm, gain if arm == "calibrated" else 1, arm == "teacher")
            results[arm] = score
            traces[f"{seed}_{arm}"] = path
            if arm == "teacher":
                traces[f"{seed}_a"] = cmd
                traces[f"{seed}_q"] = q
        rows[seed] = results
        if seed % 8 == 0:
            print(seed, time.monotonic() - start, flush=True)
    out = {}
    for arm in results:
        rr = [x[arm] for x in rows.values()]
        out[arm] = dict(
            visits=sum(len(r["real"]) >= 1 for r in rr),
            success=sum(len(r["real"]) == 2 for r in rr),
            declared=sum(r["done"] for r in rr),
            median={
                k: float(np.median([r[k] for r in rr])) for k in ["steps", "error_m", "error_deg", "home_m"]
            },
            false_finish=sum(r["done"] and len(r["real"]) < 2 for r in rr),
        )
    print(out)
    Path("drive.json").write_text(
        json.dumps(dict(mujoco=mj.__version__, calibration=gain, summary=out, rows=rows), indent=1) + "\n"
    )
    np.savez_compressed("drive.npz", **traces)


if __name__ == "__main__":
    assess()
