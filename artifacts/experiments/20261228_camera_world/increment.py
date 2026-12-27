"""Judge additive and redundant effects of a proposed step revision under the exact equal draws."""

from pathlib import Path
import numpy as np
import json
import sys
from cross import J, extra

HERE = Path(__file__).parent.resolve()


def null():
    result = {}
    for k in ("intact", "clean"):
        a, b = [np.load(J.ROOT / (tag + "-" + k + ".npz")) for tag in ("pilotscaled", "pilotunchanged")]
        assert a.files == b.files
        result[k] = {n: float(np.max(np.abs(a[n] - b[n]))) for n in a.files}
        print(k, result[k])
    (HERE / "neutral_path.json").write_text(json.dumps(result, indent=1) + "\n")
    assert max(max(b.values()) for b in result.values()) == 0.0


def assess(suffix="", basis="joint"):
    _, edge, maze, time, src, slot, cell = J.eligible()
    order = np.lexsort((slot, src, edge))
    latest = np.full(len(time), -1)
    latest[edge[order]] = order
    good = latest >= 0
    denom = np.bincount(maze[good], minlength=J.N)
    ref = J.records()["pose"].numpy()
    truth = J.rebase(ref, ref[:, :1])

    def summary(z):
        return np.bincount(maze, z * good, minlength=J.N)

    def read(name, k):
        with np.load(J.ROOT / (name + "-" + k + ".npz")) as f:
            hit = J.addresses.project(f["sources"][latest], f["prior"][maze, time], cell)
            position = np.linalg.norm(truth[:, 200:, :2] - f["post"][:, 200:, :2], axis=-1)
            return dict(
                address=summary(hit),
                position=position.mean(1),
                cell=summary(f["weighted"]),
                g1=f["g1"][:, 1:].mean(1),
            )

    result = {"eligible": int(denom.sum())}
    first = "pilotscaled" if not suffix else "pilotcue" + suffix
    second = "pilot" + basis + suffix
    for tag, count in (("intact", "count"), ("clean", "clean_count")):
        arms = {
            "count": read(first, count),
            "map": read(first, tag),
            "optical": read(second, count),
            "both": read(second, tag),
        }
        block = result[tag] = {}
        for arm, q in arms.items():
            slot = block[arm] = dict(
                score=J.ratios(q["address"], denom), metres=J.ci(q["position"]), g1=J.ci(q["g1"])
            )
            if arm == "both" or arm == "optical":
                for a, z in arms.items():
                    if arm == a:
                        continue
                    slot["over_" + a] = dict(
                        address=J.ratios(q["address"] - z["address"], denom),
                        metres=J.ci(q["position"] - z["position"]),
                        cell=np.array(J.bootratio(q["cell"], z["cell"])) - 1,
                        g1=np.array(J.bootratio(q["g1"], z["g1"])) - 1,
                    )
            print(tag, arm, round(float(slot["score"][0]), 4), round(float(slot["metres"][0]), 3))
        for k in ("over_map", "over_count"):
            print(k, {n: np.round(v, 5).tolist() for n, v in block["both"][k].items()})
    (HERE / (("live_gain" if basis == "joint" else "live_slope") + suffix + ".json")).write_text(
        json.dumps(result, indent=1, allow_nan=False, default=lambda v: v.tolist()) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "null":
        null()
    elif sys.argv[1] == "slope":
        assess("", "slope")
    elif sys.argv[1] == "slope72":
        with extra():
            assess("72", "slope")
    elif sys.argv[1] == "second":
        with extra():
            assess("72")
    else:
        assess()
