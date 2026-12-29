"""Evaluate the optical fits with the lens that they inferred.
Ground-truth rays identify eligible older samples only.
"""

from pathlib import Path
import math
from unittest.mock import patch
import json
import torch
import addresses as A
import grade as G
import optics as O
import data_view as D
from lens_learn import SETTINGS, label


@torch.inference_mode()
def run():
    out = {}
    for mode in ("video", "noisy"):
        for key, f in SETTINGS:
            stamp = label(mode, key, f)
            net = G.fetch(stamp)
            scale = G.calibration(net, None) if mode == "video" else 1.0
            trials = []
            steps = []
            depth = []
            for group in D.SPLIT["dev"]:
                truth = G.judge_data(group)
                u, d = G.infer(net, group)
                report = G.score(u, d, truth, scale)
                trials.append({k: v for k, v in report.items() if not k.startswith(("proj", "bin"))})
                steps.append(u)
                depth.append(d)
            u = torch.cat(steps)
            d = torch.cat(depth)
            final = json.loads((D.HOME / (stamp + ".json")).read_text())["history"][-1]
            p = math.radians(final["tilt"])
            prior = u.roll(1, 1) if mode == "video" else u.clone()
            prior[:, 0] = 0.0
            with patch.multiple(O, FOCAL=final["f"], C=math.cos(p), S=math.sin(p)):
                torch.testing.assert_close(O.rays(9, "cpu"), net.distance.ray[0], atol=1e-5, rtol=1e-5)
                rows, hits = A.retrieve(u, d, prior)
            a = A.stats(rows, hits)["all"]
            assert a["available"] == 9944
            v = G.mean(trials)
            out[stamp] = dict(stats=v, scale=scale, final=final, address=a)
            print(
                stamp,
                *[round(float(v[k][0]), 4) for k in ("within", "pos64", "yaw64")],
                round(float(a["newest"][0]), 4),
                flush=True,
            )
    Path(__file__).with_name("lens_effect.json").write_text(
        json.dumps(out, indent=1, allow_nan=False, default=float) + "\n"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
