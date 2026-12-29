"""Matched estimation and controls for serving both visual mechanisms during development."""

import json, sys
from pathlib import Path
import cross
import numpy as np
from contextlib import nullcontext
from cross import J

HERE = Path(__file__).parent.resolve()


def verify():
    a, b = [json.loads((HERE / (tag + ".json")).read_text()) for tag in ("complete", "shadow")]
    for arm in (a, b):
        assert all(arm["transferred"].values())
    assert a["rate"] == b["rate"]
    for k, v in b["sources"].items():
        if k == "new":
            assert all(a["sources"][k][j] == fingerprint for j, fingerprint in v.items())
        else:
            assert a["sources"][k] == v
    for x, y in zip(a["history"], b["history"], strict=True):
        assert all(x[k] == y[k] for k in ("update", "digest", "rng"))
    first = a["history"][0]
    baseline = b["history"][0]
    diff = {k: first[k] - baseline[k] for k in ("g1", "position", "photo", "global_grad")}
    print("matched histories", a["history"][-1]["update"], diff)
    assert diff["g1"] == 0.0 and max(abs(v) for v in diff.values()) < 1.0e-4
    return dict(init=diff, updates=a["history"][-1]["update"] - 896, matched=a["history"][-1]["digest"])


def compare(held):
    tag = "72" if held else ""
    out = verify()
    _, edge, maze, t, src, c, at = J.eligible()
    order = np.lexsort((c, src, edge))
    last = np.full(len(t), -1)
    last[edge[order]] = order
    good = last >= 0
    den = np.bincount(maze[good], minlength=J.N)
    path = J.records()["pose"].numpy()
    real = J.rebase(path, path[:, :1])

    def group(q):
        return np.bincount(maze, weights=q * good, minlength=J.N)

    def evaluate(label, case):
        with np.load(J.ROOT / (label + tag + "-" + case + ".npz")) as record:
            hit = J.addresses.project(record["sources"][last], record["prior"][maze, t], at)
            delta = np.linalg.norm(record["post"][..., :2] - real[..., :2], axis=-1)
            return dict(
                placement=group(hit),
                mae=delta[:, 200:].mean(1),
                peak=delta.max(1),
                g1=record["g1"][:, 1:].mean(1),
                cell=group(record["weighted"]),
            )

    for kind, motion in (("intact", "count"), ("clean", "clean_count")):
        values = dict(
            now=evaluate("complete", kind),
            wait=evaluate("shadowlens", kind),
            count=evaluate("complete", motion),
        )
        if kind == "intact":
            values["wrong"] = evaluate("complete", "wrong")
        block = out[kind] = {}
        for key, row in values.items():
            stats = block[key] = dict(
                placement=J.ratios(row["placement"], den),
                mae=J.ci(row["mae"]),
                peak=float(max(row["peak"])),
                g1=J.ci(row["g1"]),
            )
            if key != "now":
                x = values["now"]
                stats["change"] = dict(
                    placement=J.ratios(x["placement"] - row["placement"], den),
                    mae=J.ci(x["mae"] - row["mae"]),
                    g1=np.array(J.bootratio(x["g1"], row["g1"])) - 1,
                    cell=np.array(J.bootratio(x["cell"], row["cell"])) - 1,
                )
                print(
                    kind,
                    key,
                    round(float(stats["placement"][0]), 4),
                    "change",
                    np.round(stats["change"]["placement"], 4),
                    "g1",
                    np.round(stats["change"]["g1"], 4),
                )
            else:
                print(kind, key, stats["placement"], stats["peak"])
    (HERE / ("training_gain" + tag + ".json")).write_text(
        json.dumps(out, indent=1, allow_nan=False, default=lambda z: z.tolist()) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        verify()
    else:
        held = sys.argv[1] == "second"
        with cross.extra() if held else nullcontext():
            compare(held)
