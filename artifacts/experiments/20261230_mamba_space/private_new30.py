"""Exact same probes on the two terminal fresh-world checkpoints.
Stage the large recurrent matrices only for as long as their matched probes need them."""

import json, sys, gc, time
from tempfile import TemporaryDirectory
from unittest.mock import patch
from pathlib import Path
from base30 import C, D, E, HERE, RUN, torch, np, sha, save, check, TR, GPU, replacement
import private30 as P
import linear30 as L
import twodates30 as R
import component30 as H
import develop30 as A
from inspect30 import clear


def current(_prior, name):
    family, key = name.split("-")
    return A.model(family + ".json", key)


def trial(name):
    tag = "inspected_" + name
    if (HERE / (tag + ".json")).exists():
        old = json.loads((HERE / (tag + ".json")).read_text())
        assert old["wrapper"] == sha(__file__)
        assert all(sha(HERE / f) == v for f, v in old["reports"].items())
        print(name, "complete", flush=True)
        return
    read = [('name == "joint"', 'name == "development-youngjoint"')]
    primary = replacement(L.run, read)
    oldpair = replacement(R.run, read)
    duration = HERE / ("duration_" + name + ".json")
    book = json.loads(duration.read_text())
    indices = tuple(
        int(k)
        for k in np.argsort(np.array(book["poor"]["256"]["heads"]).reshape(-1))[-2:][
            ::-1
        ]
    )
    smaller = replacement(H.one, [('"duration_study-"', '"duration_"')], INDEX=indices)
    tic = time.monotonic()
    with TemporaryDirectory(dir=RUN, prefix=name + "-matrices-") as tmp:
        root = Path(tmp)
        folder = root / ("private-" + name)
        with (
            patch.object(P, "RUN", root),
            patch.object(L, "matrixfile", lambda q: root / ("private-" + q)),
            patch.object(E, "opened", current),
        ):
            check(True)
            P.collect(name)
            files = {x.name: sha(x) for x in sorted(folder.glob("*.npz"))}
            assert len(files) == 45
            clear()
            primary(name)
            clear()
            oldpair(name)
            clear()
            smaller(name, R.targets())
            clear()
        signatures = {}
        for head in ("ridge", "twodates", "component"):
            path = HERE / (head + "_" + name + ".json")
            data = json.loads(path.read_text())
            assert data.get("model", data.get("identity")) == book["model"]
            assert data.get("data", data.get("responses")) == sha(
                RUN / (head + "_" + name + ".npz")
            )
            signatures[path.name] = sha(path)
        save(
            tag,
            dict(
                input=files,
                selection=sha(duration),
                reports=signatures,
                wrapper=sha(__file__),
                indices=indices,
                elapsed=time.monotonic() - tic,
            ),
        )
        print(name, "readings validated", round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    assert GPU
    torch.backends.cuda.matmul.allow_tf32 = False
    for name in sys.argv[1:]:
        assert name in ("development-young", "development-youngjoint")
        trial(name)
