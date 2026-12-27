"""Exploratory checks on all four additional actors, following the first imitation exam."""

import sys, json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from live_scores import estimate, stats

ROOT = Path(__file__).resolve().parent
EXTRA = ["parallel", "carry_direct", "split_skip", "early"]
PAIRS = [
    ("parallel", "packed"),
    ("carry", "parallel"),
    ("carry_direct", "carry"),
    ("carry_direct", "packed"),
    ("carry_direct", "split"),
    ("split_skip", "split"),
    ("split", "early"),
    ("early", "late"),
    ("carry", "early"),
]


def run(tag, n):
    import classic

    def supplementary(name):
        assert name == "extra"
        return [(a, "predictive") for a in EXTRA]

    with patch.object(classic, "tested", supplementary):
        classic.real(tag, "extra", batches=n, n=16)


def read(tags, n):
    args = ["packed", "carry", "split", "late"] + EXTRA
    rows = {a: [] for a in args}
    for tag in tags:
        data = ROOT / "run" / tag / "classic_16"
        keys = set()
        for b in range(n):
            anchor = None
            for a in args:
                with np.load(data / f"{a}_predictive_{b}.npz") as x:
                    assert int(x["seed"]) == b
                    keys.add(str(x["parent"]))
                    if anchor is None:
                        anchor = x["gaze"]
                    else:
                        # Verify the active tape is the same uniform fallback
                        # even after physical histories depart.
                        np.testing.assert_array_equal(x["gaze"], anchor)
                    assert int(x["version"]) == 0
                    rows[a].append(stats(x))
        assert len(keys) == 1
    turns = np.arange(n * 16)

    def measures(table):
        return dict(zip(table, estimate(list(table.values()), turns)))

    out = dict(labels=tags, starts=len(turns), actors={}, pairs={})
    values = {}
    for name, records in rows.items():
        z = {s: np.stack([x[s] for x in records]).reshape(len(tags), -1).mean(0) for s in records[0]}
        assert len(z["reward"]) == len(turns)
        values[name] = z
        out["actors"][name] = measures(z)
        print(name, np.round(out["actors"][name]["reward"], 3))
    for a, b in PAIRS:
        d = measures({k: v - values[b][k] for k, v in values[a].items()})
        out["pairs"][a + "_minus_" + b] = d
        print(a, b, np.round(d["reward"], 3))
    name = "pooled" if len(tags) > 1 else tags[0]
    (ROOT / f"{name}_supplemental_{n * 16}.json").write_text(
        json.dumps(out, indent=1, allow_nan=False, default=lambda x: x.tolist()) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "real":
        run(sys.argv[2], int(sys.argv[3]))
    else:
        assert sys.argv[1] == "score"
        read(sys.argv[2].split(","), int(sys.argv[3]))
