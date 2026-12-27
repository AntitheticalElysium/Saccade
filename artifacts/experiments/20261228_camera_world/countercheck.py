"""Compare interventions with the exact same camera and held-out instances."""

import sys
import numpy as np
import json
from pathlib import Path
from contextlib import nullcontext
from cross import J, extra
from contours import ellipse

HERE = Path(__file__).parent.resolve()


def compare(a, b, count):
    _, edge, maze, t, source, sample, target = J.eligible()
    order = np.lexsort((sample, source, edge))
    pick = np.full(len(maze), -1)
    pick[edge[order]] = order
    mask = pick >= 0

    def group(value):
        return np.bincount(maze, weights=value * mask, minlength=J.N)

    original = J.records()["pose"].numpy()
    correct = J.rebase(original, original[:, :1])
    den = group(mask)

    def read(name, tag):
        with np.load(J.ROOT / (name + "-" + tag + ".npz")) as f:
            ap = J.addresses.project(f["sources"][pick], f["prior"][maze, t], target)
            delta = np.linalg.norm(f["post"][..., :2] - correct[..., :2], axis=-1)
            stats = ellipse(f, correct, False)
            amp = f["factor"][:, 64::64, 0] if "factor" in f else np.ones((J.N, 15))
            return dict(
                address=group(ap),
                distance=delta[:, 200:].mean(1),
                picture=f["g1"][:, 1:].mean(1),
                cell=group(f["weighted"]),
                maximum=delta.max(1),
                gain=amp.max(1),
                spread=stats["horizontal_student95"],
            )

    def contrast(x, y, s=None):
        if s is None:
            s = np.ones(J.N, dtype=bool)
        return dict(
            placement=J.ratios(x["address"][s] - y["address"][s], den[s]),
            distance=J.ci(x["distance"][s] - y["distance"][s]),
            g1=np.array(J.bootratio(x["picture"][s], y["picture"][s])) - 1,
            returning=np.array(J.bootratio(x["cell"][s], y["cell"][s])) - 1,
        )

    out = dict(count=int(den.sum()), n=J.N, arm=a, comparator=b)
    for tag, other in (("clean", "clean_count"), ("intact", "count")):
        x = read(a, tag)
        y = read(b, tag)
        z = read(count, other)
        if tag == "clean":
            steady = y["maximum"] < 1
        excluded = np.flatnonzero(~steady)
        data = out[tag] = dict(
            paired=contrast(x, y),
            over_count=contrast(x, z),
            steady=contrast(x, y, steady),
            resolved_episodes=J.panel[J.INDEX[excluded]].tolist(),
            measured=J.ratios(x["address"], den),
            mean=J.ci(x["distance"]),
            best=J.ci(y["distance"]),
            coverage=x["spread"],
            gain=np.quantile(x["gain"], [0, 0.5, 0.95, 1.0]),
            max_before=float(y["maximum"].max()),
            max_after=float(x["maximum"].max()),
            worst=J.panel[J.INDEX[np.argmax(x["maximum"])]].tolist(),
            risk_before=int((y["maximum"] > 1).sum()),
            risk_after=int((x["maximum"] > 1).sum()),
            every_other=dict(old=y["maximum"][excluded], new=x["maximum"][excluded]),
        )
        print(
            a,
            tag,
            "over count",
            np.round(data["over_count"]["placement"], 4),
            "change",
            np.round(data["paired"]["placement"], 4),
            "peak",
            round(data["max_before"], 3),
            round(data["max_after"], 3),
            "risk",
            data["risk_before"],
            data["risk_after"],
        )
    (HERE / (a + "_paired.json")).write_text(
        json.dumps(out, indent=1, default=lambda v: v.tolist(), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    for key in sys.argv[1:]:
        ext = key.endswith("72")
        p = "72" if ext else ""
        base = "pilotcue72" if ext else "pilotscaled"
        with extra() if ext else nullcontext():
            if key.startswith("only"):
                compare("pilotprotected" + key, base, base)
            elif key.startswith(("joint", "slope")):
                compare("pilotprotected" + key, "pilot" + key, base)
            elif key.startswith("late"):
                compare("pilotlong", base, base)
            elif key.startswith("lag"):
                compare("laggedinfo" + p, "lagged" + p, "lagged" + p)
            elif key.startswith("lens"):
                compare("pilotslope" + p, "pilotjoint" + p, base)
            else:
                raise ValueError(key)
