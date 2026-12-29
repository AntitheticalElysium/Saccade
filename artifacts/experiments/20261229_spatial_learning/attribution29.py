"""Descriptive decomposition of the original reader intervention and the sum of uncertainty increments."""

from pathlib import Path
import json, sys
import numpy as np
from score29 import RUN, HERE, write, boots, ci, selection, result


def report(key, mode):
    with np.load(RUN / f"dev-{key}-{mode}.npz") as x:
        group = {}
        for v in ("return", "ordinary", "recent", "whole"):
            orig, weight, move, full = [x[n + ":" + v][:, 1] for n in ["file", "weight", "move", "full"]]
            place = (move - orig + full - weight) / 2
            conf = (weight - orig + full - move) / 2
            assert np.allclose(conf + place, full - orig)
            bag = boots(len(full))
            cases = {}
            for lab, m in [
                ("place", place),
                ("uncertainty", conf),
                ("effect", full - orig),
                ("interaction", full - move - weight + orig),
            ]:
                cases[lab] = [m.sum() / orig.sum(), *ci((bag @ m) / (bag @ orig))]
            group[v] = cases
    store = []
    for g, j in selection("dev"):
        with np.load(RUN / "evaluation-dev" / key / f"{mode}-{g}-{j}.npz") as x:
            z = x["risk"].astype(float).copy()
            t = x["pose"].astype(float)
            assert (z > 0).all()
            travel = np.linalg.norm(np.diff(t[:, :2], axis=0), axis=-1)
            change = np.abs(np.diff(t[:, 2]))
            step = (travel > 0.1) & (change < 0.02)
            q = np.sort(z)
            store.append(
                [
                    z.mean(),
                    q[-10:].sum() / z.sum(),
                    q[-100:].sum() / z.sum(),
                    step.mean(),
                    z[1:][step].sum() / z[1:].sum(),
                ]
            )
    group["increment"] = {
        k: [a.mean(), *ci((bag @ a) / len(a))]
        for k, a in zip(["mean", "ten", "hundred", "straight_time", "straight_share"], np.array(store).T)
    }
    return group


if __name__ == "__main__":
    key = sys.argv[1]
    doc = {m: report(key, m) for m in sys.argv[2].split(",")}
    write("separation_" + key, doc)
    print(json.dumps({c: v["return"] for c, v in doc.items()}, indent=1))
