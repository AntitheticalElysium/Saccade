"""Match the first step without rendering from a CPU reset. Check activated flags separately from actual contacts."""

from maze_correct import D, ST, T, C, Q
from paired import dump
import numpy as np
import json, sys, gc, ctypes


def read(g, j):
    with np.load(ST / f"20261223_maze_judge/raw/raw-{g:05d}.npz") as z:
        return {
            k: z[f"{j}_{k}"] for k in ("seed", "size", "action", "goal", "touched", "reward", "cam", "objects")
        }


def run(g, j, mode):
    info = read(g, j)
    env = C.Maze(Q.MAKE[int(info["size"])], int(info["seed"]))
    try:
        assert env.cam is None
        np.testing.assert_allclose(env.pose()[0], info["cam"][0], atol=1e-7)
        np.testing.assert_allclose(env.d.geom_xpos[env.geoms], info["objects"])
        goal = int(env.goal)
        mask = sum(1 << i for i, q in enumerate(env.targets) if q.activated)
        assert goal == int(info["goal"][0])
        active = bool(mask >> goal & 1)
        if mode == "neutral":
            for target in env.targets:
                target._activated = False
        a = int(info["action"][0])
        if mode == "official":
            result = env.env.step(a)
            reward = float(result.reward)
            touches = int(info["touched"][0])
        else:
            reward, wall, touches = env.step(a)
            assert touches == int(info["touched"][0])
        row = dict(
            g=g,
            j=j,
            way=mode,
            rule=int(info["reward"][0]),
            contact=int(touches >> goal & 1),
            prior=active,
            paid=float(reward),
            same_goal=bool(env.goal == info["goal"][1]),
            pose_err=float(np.max(np.abs(env.pose()[0] - info["cam"][1]))),
        )
        print(row, flush=True)
        return row
    finally:
        env.env.close()


def main():
    data = json.load(open(D / "first_contact.json"))
    pairs = [(r["shard"], r["slot"]) for r in data["exceptions"]]
    chosen = pairs[:4] if "quick" in sys.argv else pairs
    for g, j in (pairs[0], pairs[2]):
        controls = [q for q in range(24) if (g, q) not in pairs and (q + j) % 2 == 0]
        chosen.append((g, controls[0]))
    results = []
    for g, j in chosen:
        for mode in ("collector", "official", "neutral"):
            results.append(run(g, j, mode))
            gc.collect()
            ctypes.CDLL(None).malloc_trim(0)
    dump("initial_activation" + ("_quick" if "quick" in sys.argv else ""), dict(rows=results))


if __name__ == "__main__":
    main()
