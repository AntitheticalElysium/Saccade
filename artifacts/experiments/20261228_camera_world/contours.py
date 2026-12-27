"""Respect the orientation and probability distribution of the predicted scale."""

import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import chi2, f
from expected import judge as J

ROOT, records, rebase, ci, S = J.ROOT, J.records, J.rebase, J.ci, J.S

HERE = Path(__file__).resolve().parent


def ellipse(data, truth, before):
    x, p = ("prior", "prior_cov") if before else ("post", "spread")
    error = (data[x][:, 200:, :2] - truth[:, 200:, :2]).astype(np.float64)
    scale = data[p][:, 200:, :2, :2].astype(np.float64)
    mat = (scale + scale.swapaxes(-2, -1)) / 2
    assert np.linalg.eigvalsh(mat).min() > 0
    m = (np.linalg.solve(mat, error[..., None])[..., 0] * error).sum(-1)
    r2 = np.trace(mat, axis1=-2, axis2=-1) * 0.5
    df = S.C.NU
    radius = 2 * f.ppf(0.95, 2, df)
    return dict(
        df=df,
        radius=radius,
        horizontal_student50=ci((m < 2 * f.ppf(0.5, 2, df)).mean(1)),
        horizontal_student95=ci((m < radius).mean(1)),
        horizontal_gaussian95=ci((m < chi2.ppf(0.95, 2)).mean(1)),
        circle=ci(((error * error).sum(-1) < 2.45**2 * r2).mean(1)),
        student_area=ci((np.pi * radius * np.sqrt(np.linalg.det(mat))).mean(1)),
        correction_to95=np.sqrt(np.quantile(m, 0.95) / radius),
    )


def report(labels):
    trajectory = records()["pose"].numpy()
    primary = rebase(trajectory, trajectory[:, :1])
    table = {}
    for tag in labels:
        if tag.endswith("72"):
            import cross

            second = cross.other()["pose"].numpy()
            target = rebase(second, second[:, :1])
        else:
            target = primary
        table[tag] = {}
        for k in ("intact", "clean", "count"):
            if not (ROOT / (tag + "-" + k + ".npz")).exists():
                continue
            with np.load(ROOT / (tag + "-" + k + ".npz")) as data:
                slot = table[tag][k] = {
                    stage: ellipse(data, target, stage == "before") for stage in ("before", "after")
                }
            print(
                tag,
                k,
                "area, circle, 95 ellipse, half ellipse",
                [
                    [
                        round(v[name][0], 4)
                        for name in ("student_area", "circle", "horizontal_student95", "horizontal_student50")
                    ]
                    for v in slot.values()
                ],
            )
    (HERE / "coverage.json").write_text(json.dumps(table, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    report(sys.argv[1:] or ["pilot", "adapt", "expected"])
