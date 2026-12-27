"""Separate delayed calibration from accumulated error on the switching-sensor test.
The learner receives no switch label. The measurement knows time since a switch.
"""

from pathlib import Path
import json
import numpy as np
from cross import J, extra

HOME = Path(__file__).parent


def run():
    trace = J.records()["pose"].numpy()
    real = J.rebase(trace, trace[:, :1])
    result = {}

    def summary(label):
        row = {}
        with np.load(J.ROOT / (label + "-intact.npz")) as x:
            scale = x["factor"][:, :, 0]
            err = np.linalg.norm(x["post"][..., :2] - real[..., :2], axis=-1)
            row["blocks"] = []
            for a in range(0, 1000, 64):
                sl = slice(a, min(a + 64, 1001))
                row["blocks"].append(
                    dict(
                        index=a,
                        mean=np.exp(J.ci(np.log(scale[:, a]))).tolist(),
                        median=float(np.median(scale[:, a])),
                        maximum=float(np.max(scale[:, a])),
                        position=J.ci(err[:, sl].mean(1)),
                    )
                )
            if label.endswith("Ch72"):
                shocks = []
                for a in [250, 500, 750]:
                    b = 64 * ((a + 63) // 64)
                    for t in [a, b, b + 64, b + 128]:
                        shocks.append(
                            dict(
                                switch=a,
                                time=t,
                                lag=t - a,
                                median=float(np.median(scale[:, t])),
                                mae=J.ci(err[:, t]),
                            )
                        )
                row["switches"] = shocks
        return row

    for tag in ("pilotcue72", "pilotcueMid72", "pilotcueCh72"):
        result[tag] = summary(tag)
        print(tag, [round(x["median"], 3) for x in result[tag]["blocks"]])
    (HOME / "switching.json").write_text(json.dumps(result, indent=1, allow_nan=False, default=float) + "\n")


if __name__ == "__main__":
    with extra():
        run()
