"""Factor the unobserved body motion in the command replay. Oracle used only in the scorer."""

from contextlib import nullcontext
import numpy as np
import json
from pathlib import Path
import torch
import sensors as T
from sensors import LAB, ROOT
from cross import extra, J
import optics as O


def analysis(second):
    tag = "72" if second else ""
    with extra() if second else nullcontext():
        report = json.loads((ROOT / ("command-native" + tag + ".json")).read_text())
        scale = report["conversion"]
        _, edge, maze, t, source, slot, target = J.eligible()
        idx = np.lexsort((slot, source, edge))
        best = np.full(len(t), -1)
        best[edge[idx]] = idx
        active = best >= 0
        old = source[best[active]]
        when = t[active]
        cell = slot[best[active]]
        lane = maze[active]
        truth = J.records()["pose"].numpy()
        real = J.rebase(truth, truth[:, :1])
        eps = J.episodes(T.R.configuration())
        wanted = np.stack([T.measured(e, "command").numpy() for e in eps]).astype(np.float64)
        measured = J.motions()[0].astype(np.float64)
        with np.load(LAB / ("command-native" + tag + "-count.npz")) as a:
            predicted = a["depth"][lane, old, cell]
            stored = a["post"]
            recorded = J.addresses.project(a["sources"][best[active]], a["prior"][lane, when], target[active])
        assert np.max(abs(stored - O.integrate(torch.from_numpy(wanted)).numpy())) < 0.002
        wanted[:, :, :2] *= scale
        ray = O.rays(9, "cpu").flatten(1).T.numpy()[cell] * predicted[:, None] * scale
        counts = np.bincount(lane, minlength=J.N)
        results, raw = {}, {}
        for case in ("neither", "yaw", "translation", "both"):
            rate = wanted.copy()
            if case in ("yaw", "both"):
                rate[:, :, 2] = measured[:, :, 2]
            if case in ("translation", "both"):
                rate[:, :, :2] = measured[:, :, :2]
            placed = O.integrate(torch.from_numpy(rate)).numpy()
            past = placed[lane, old]
            xyz = np.c_[past[:, :2] + J.drift.turn(ray[:, :2], past[:, 2]), ray[:, 2]]
            hits = J.addresses.project(xyz, placed[lane, when], target[active])
            drift = np.linalg.norm(placed[..., :2] - real[..., :2], axis=2)[:, 200:].mean(1)
            units = np.bincount(lane, weights=hits, minlength=J.N)
            raw[case] = (units, drift)
            result = results[case] = dict(
                hit=J.ratios(units, counts),
                metres=J.ci(drift),
                gain=J.ratios(units - raw["neither"][0], counts),
                delta=J.ci(drift - raw["neither"][1]),
            )
            if case == "neither":
                result["moved_by_rounding"] = int((hits != recorded).sum())
                assert result["moved_by_rounding"] <= 2
                assert abs(result["metres"][0] - report["native"]["count"]["mae"][0]) < 0.00015
            print(tag, case, [round(x, 5) for x in result["hit"]], [round(x, 4) for x in result["metres"]])
        print("check", results["neither"]["moved_by_rounding"])
        return results


if __name__ == "__main__":
    rows = {str(n): analysis(n == 72) for n in (24, 72)}
    (ROOT / "physical.json").write_text(json.dumps(rows, indent=1, default=float, allow_nan=False) + "\n")
