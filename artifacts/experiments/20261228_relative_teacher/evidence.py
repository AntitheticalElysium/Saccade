"""No training. This is the only place where a unit conversion is allowed for the command experiment."""

import json, sys
from contextlib import nullcontext
import numpy as np
from sensors import W, ROOT, LAB, D
import cross
from cross import J


def analyze(kind, mode, number):
    assert number in (24, 72)
    more = number == 72
    prefix = kind + "-" + mode + ("72" if more else "")
    with cross.extra() if more else nullcontext():
        _, ed, maze, instant, prior, slot, target = J.eligible()
        n = len(instant)
        order = np.lexsort((slot, prior, ed))
        latest = np.full(n, -1)
        latest[ed[order]] = order
        seen = latest >= 0
        assert np.sum(seen) == (7489 if more else 2455)
        assert (instant[ed] - prior >= 65).all()
        truth = J.records()["pose"].numpy()
        metric = J.rebase(truth, truth[:, :1])
        coefficient = 1.0
        if kind == "command":
            coefficient = json.loads((D / "evidence.json").read_text())["dev"]["action"]["calibration"]

        def pool(v):
            return np.bincount(maze, weights=v * seen, minlength=J.N)

        den = pool(seen)

        def collect(file):
            with np.load(file) as x:
                hits = J.addresses.project(x["sources"], x["prior"][maze[ed], instant[ed]], target[ed])
                some = np.bincount(ed, hits, minlength=n) > 0
                path = x["post"][..., :2]
                err = np.linalg.norm(path * coefficient - metric[..., :2], axis=-1)
                self_scale = np.linalg.norm(path - metric[..., :2], axis=-1)
                return dict(
                    new=pool(hits[latest]),
                    any=pool(some),
                    mae=err[:, 200:].mean(1),
                    unit_1=self_scale[:, 200:].mean(1),
                    max=err.max(1),
                    g1=x["g1"][:, 1:].mean(1),
                    cell=pool(x["weighted"]),
                )

        def stats(values):
            return {
                k: J.ratios(v, den) if k in ["new", "any", "cell"] else J.ci(v) for k, v in values.items()
            }

        def paired(x, y):
            delta = stats({k: x[k] - y[k] for k in x if k not in ("g1", "cell")})
            for k in ("g1", "cell"):
                delta[k] = np.asarray(J.bootratio(x[k], y[k])) - 1
            delta["lower"] = int((x["mae"] < y["mae"]).sum())
            return delta

        data = dict(kind=kind, condition=mode, maps=J.N, samples=int(seen.sum()), conversion=coefficient)
        for c, cases in [("drift", ["intact", "count", "foreign"]), ("accurate", ["clean", "clean_count"])]:
            if mode != "external" and c == "accurate":
                continue
            raw = {
                k: collect(LAB / (prefix.replace("-external", "-physical") + "-" + k + ".npz")) for k in cases
            }
            if mode == "external":
                assert kind == "odometer"
                raw["reference"] = collect(
                    W / "run" / ("pilotprotectedslope" + ("72" if more else "") + "-" + cases[0] + ".npz")
                )
            table = data[c if mode == "external" else "native"] = {k: stats(v) for k, v in raw.items()}
            table["contrast"] = {k: paired(raw[cases[0]], v) for k, v in raw.items() if k != cases[0]}
            for k in raw:
                print(
                    prefix,
                    k,
                    *[round(float(table[k][m][0]), 5) for m in ("new", "any", "mae", "unit_1", "g1")],
                )
            for k, v in table["contrast"].items():
                print(
                    "over",
                    k,
                    "new",
                    np.round(np.asarray(v["new"]) * 100, 2),
                    "G1%",
                    np.round(v["g1"] * 100, 3),
                    "cell%",
                    np.round(v["cell"] * 100, 3),
                )
        (ROOT / (prefix + ".json")).write_text(
            json.dumps(data, indent=1, allow_nan=False, default=lambda x: x.tolist()) + "\n"
        )


if __name__ == "__main__":
    for label in sys.argv[1:]:
        k, s, n = label.split("-")
        analyze(k, s, int(n))
