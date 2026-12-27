"""Frozen local estimates with one symmetry applied. No geometry in the inference call."""

from pathlib import Path
import json
import torch
import numpy as np
import sensors as T
import grade
import view_model as V
from grade import ci
import optics as O


def compute():
    d = json.loads((T.D / "evidence.json").read_text())["dev"]
    results = {}
    for k in ("action", "video", "both"):
        tag = k + "_2401_2400"
        model = grade.fetch(tag)
        scale = d[k]["calibration"]
        old, chosen = [], []
        for g in range(2, 6):
            x = grade.read(g, "rgb") if k != "action" else None
            actions = grade.read(g, "command") if k != "video" else None
            ori = np.load(T.D / "run" / ("pred-" + tag + "-" + str(g) + ".npz"))["step"]

            def run(flip):
                cmd = None
                if actions is not None:
                    a = actions if not flip else torch.tensor([0, 1, 3, 2, 5, 4])[actions]
                    cmd = V.command_order(a)
                out = []
                with torch.inference_mode():
                    for w in range(24):
                        if x is None:
                            l, r = None, None
                        else:
                            original = x[w].float() / 255.0
                            if flip:
                                original = original.flip(-1)
                            l, r = original[:-1], original[1:]
                        value = model.pair(l, r, cmd[w] if cmd is not None else None)
                        out.append(value)
                return torch.nn.functional.pad(torch.stack(out), (0, 0, 1, 0))

            u = run(False)
            torch.testing.assert_close(u, torch.from_numpy(ori), rtol=1e-4, atol=3.0e-6)
            both = (u + run(True) * torch.tensor([1.0, -1.0, -1.0])) * 0.5
            true = O.integrate(grade.read(g, "instrument").double())

            def metrics(step):
                st = step.double().clone()
                st[..., :2] *= scale
                trajectory = O.integrate(st)

                def displacement(traj):
                    jump = traj[:, 64:] - traj[:, :-64]
                    v = O.rot(jump[..., :2], -traj[:, :-64, 2])
                    return v, jump[..., 2]

                p, h = displacement(trajectory)
                b, q = displacement(true)
                angle = torch.atan2((h - q).sin(), (h - q).cos()).abs().rad2deg().mean(1)
                return torch.stack(
                    [
                        (p - b).norm(dim=-1).mean(1),
                        angle,
                        (trajectory[..., :2] - true[..., :2]).norm(dim=-1).mean(1),
                    ],
                    1,
                )

            old.append(metrics(u))
            chosen.append(metrics(both))
        a, b = torch.cat(old).numpy(), torch.cat(chosen).numpy()
        row = results[k] = {}
        for i, name in enumerate(["pos64", "yaw64", "path"]):
            row[name] = dict(original=ci(a[:, i]), reflected=ci(b[:, i]), change=ci(b[:, i] - a[:, i]))
            print(
                k,
                name,
                np.round(row[name]["original"], 4),
                np.round(row[name]["reflected"], 4),
                np.round(row[name]["change"], 4),
            )
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(results, allow_nan=False, indent=1, default=float) + "\n"
    )


if __name__ == "__main__":
    compute()
