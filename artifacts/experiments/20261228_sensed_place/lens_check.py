"""Apply the recorded calibration with no change to the parameters on ordinary movement."""

from pathlib import Path
import numpy as np
import json
import torch
from intrinsics import read, solve_angles, proposal
from grade import ci

HERE = Path(__file__).parent


def check():
    np_rng = np.random.default_rng(3041)
    xs, ys, commands = [], [], []
    for g in range(2, 6):
        x, q = read(g, "rgb"), read(g, "instrument")
        for raw, motion in zip(x, q):
            rows = np_rng.choice(1000, 32, replace=False)
            xs.append(raw[rows])
            ys.append(raw[rows + 1])
            commands.append(motion[rows + 1])
    x, y = torch.cat(xs).float() / 255.0, torch.cat(ys).float() / 255.0
    u = torch.cat(commands)
    delta = u[:, :2].norm(dim=1)
    shift, _, chosen = proposal(x, y)
    sets = dict(
        all=torch.ones_like(chosen),
        near=delta < 0.1,
        moving=delta > 0.2,
        turn=u[:, 2].abs() > 0.05,
        candidate=chosen,
    )
    readings = dict(population={k: int(v.sum()) for k, v in sets.items()}, angles=[])
    for row in json.loads((HERE / "lens.json").read_text())["scores"]:
        f, p = row["f"], row["p"]
        a = torch.cat(
            [
                solve_angles(x[i : i + 256], y[i : i + 256], shift[i : i + 256], f, p)
                for i in range(0, len(x), 256)
            ]
        )
        error = (u[:, 2] - a).rad2deg().abs()
        err = {name: float(error[j].mean()) for name, j in sets.items()}
        readings["angles"].append(
            dict(
                arm=row["name"],
                start=row["initial"],
                focal=f,
                pitch=p,
                est=ci(error.view(-1, 32).mean(1).numpy()),
                errors=err,
            )
        )
        print(row["name"], row["initial"], err, flush=True)
    (HERE / "lens_ordinary.json").write_text(
        json.dumps(readings, indent=1, allow_nan=False, default=float) + "\n"
    )


if __name__ == "__main__":
    check()
