"""Reproduce the previous physical reading with the new grading wrapper without writing anything upstream."""

from base30 import D, E, C, sha, save, HERE, RUN, OLD
import assess30 as A
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import json, numpy as np


def run():
    mode = "poor"
    name = "study-direct"
    key = "dev-" + name + "-" + mode
    with TemporaryDirectory(dir=RUN) as u:
        root = Path(u)
        (root / "evaluation-dev").symlink_to(
            D.RUN / "evaluation-dev", target_is_directory=True
        )

        def write(n, table):
            save(n, table, root)

        with (
            patch.object(A, "RUN", root),
            patch.object(A, "HERE", root),
            patch.object(A, "MODES", [mode]),
            patch.object(A, "save", write),
        ):
            A.calc(name)
        old = json.loads((OLD / (key + ".json")).read_text())
        new = json.loads((root / (key + ".json")).read_text())
        assert old.keys() == new.keys()
        assert old == new
        with np.load(D.RUN / (key + ".npz")) as m, np.load(root / (key + ".npz")) as q:
            assert set(m.files) == set(q.files)
            assert all(np.array_equal(m[k], q[k]) for k in q.files)
            n = len(q.files)
        save(
            "graded",
            dict(
                case=key,
                digest=sha(OLD / (key + ".json")),
                arrays=n,
                exact=True,
                scorer=sha(A.__file__),
            ),
        )
        print("same", n)


if __name__ == "__main__":
    run()
