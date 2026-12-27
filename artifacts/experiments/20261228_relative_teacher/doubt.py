"""How much trust should the world give to a movement inferred from previous commands?"""

from pathlib import Path
import sys, json
from contextlib import nullcontext
from unittest.mock import patch
import numpy as np
import trial as X
from trial import J, LAB, S, scale, cross, crossed, one_view

HERE = Path(__file__).resolve().parent


def run(group):
    assert group in ("first", "second")
    with X.evaluation("command", group == "second", "own") as name:
        src = J.ROOT

        class Out:
            def __truediv__(self, filename):
                if filename.endswith(".pt"):
                    return src / filename
                assert filename.startswith("command-")
                return LAB / (name + "-" + label + ".npz")

        with patch.object(J, "ROOT", Out()):
            for label, condition, mode, signed in [
                ("cueplace", "intact", "cue", False),
                ("plainplace", "intact", "off", False),
                ("plainboth", "intact", "off", True),
                ("plainforeign", "foreign", "off", True),
            ]:
                print(label, mode, signed, flush=True)
                with (
                    patch.object(scale.Scalar, "mode", mode),
                    one_view.use() if signed else nullcontext(),
                    patch.object(S, "prepare", crossed.borrow(S.prepare))
                    if condition == "foreign"
                    else nullcontext(),
                ):
                    J.run("command", [condition])


def score(group):
    other = group == "second"
    tag = "72" if other else ""
    with cross.extra() if other else nullcontext():
        _, edges, maze, t, s, slots, targets = J.eligible()
        rank = np.lexsort((slots, s, edges))
        end = np.full(len(t), -1)
        end[edges[rank]] = rank
        yes = end >= 0

        def reduce(x):
            return np.bincount(maze, weights=yes * x, minlength=J.N)

        den = reduce(yes)
        data = json.loads((HERE / ("command-native" + tag + ".json")).read_text())
        pose = J.records()["pose"].numpy()
        real = J.rebase(pose, pose[:, :1])[..., :2]
        rows = {}
        raw = {}
        for key in ["count", "intact", "cueplace", "plainplace", "plainboth", "plainforeign"]:
            with np.load(LAB / ("command-native" + tag + "-" + key + ".npz")) as d:
                hits = J.addresses.project(d["sources"][end], d["prior"][maze, t], targets)
                diff = np.linalg.norm(d["post"][..., :2] * data["conversion"] - real, axis=-1)
                # Movement uncertainty is computed per segment, not per moment.
                factor = d["factor"][:, 64:960:64, 0]
                if key.startswith("plain"):
                    assert (factor == 1.0).all()
                v = dict(
                    hit=reduce(hits),
                    drift=diff[:, 200:].mean(1),
                    g1=d["g1"][:, 1:].mean(1),
                    cell=reduce(d["weighted"]),
                )
                raw[key] = v
                rows[key] = dict(
                    hit=J.ratios(v["hit"], den),
                    drift=J.ci(v["drift"]),
                    g1=J.ci(v["g1"]),
                    factor=np.quantile(factor, [0.01, 0.25, 0.5, 0.75, 0.99]),
                )
                if key in ("count", "intact"):
                    np.testing.assert_allclose(
                        rows[key]["hit"], data["native"][key]["new"], rtol=1e-8, atol=1e-8
                    )
                print(key, np.round(rows[key]["hit"], 4), round(float(rows[key]["drift"][0]), 3))
        changes = {}
        for a, b in [
            ("plainboth", "intact"),
            ("plainplace", "cueplace"),
            ("plainboth", "count"),
            ("plainplace", "count"),
            ("intact", "cueplace"),
            ("plainboth", "plainplace"),
            ("plainboth", "plainforeign"),
        ]:
            x, y = raw[a], raw[b]
            d = changes[f"{a}-{b}"] = dict(
                hit=J.ratios(x["hit"] - y["hit"], den),
                drift=J.ci(x["drift"] - y["drift"]),
                g1=np.array(J.bootratio(x["g1"], y["g1"])) - 1,
                cell=np.array(J.bootratio(x["cell"], y["cell"])) - 1,
            )
            print(a, b, np.round(d["hit"], 4), np.round(d["cell"], 4))
        (HERE / ("doubt" + tag + ".json")).write_text(
            json.dumps(
                dict(values=rows, changes=changes), indent=1, allow_nan=False, default=lambda x: x.tolist()
            )
            + "\n"
        )


if __name__ == "__main__":
    action, group = sys.argv[1:]
    assert group in ("first", "second")
    if action == "replay":
        run(group)
    elif action == "score":
        score(group)
    else:
        raise ValueError()
