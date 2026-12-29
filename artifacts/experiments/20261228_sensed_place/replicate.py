"""Disjoint evaluation for the pressure on movement uncertainty.
The panel was used for optical measurements but is outside all 24 primary walks.
"""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch
import sys
import functools
import numpy as np
import json
import torch
import matched as M
import combined as C
import score_combined as S
from grade import ci

LABELS = ("reliable", "variance")
SEEDS = (722, 922)
TESTS = ("estimated-2", "middle-2", "clean-2", "estimated-2-wrong")
SUBSET = np.setdiff1d(np.arange(96), C.INDEX)
assert len(SUBSET) == 72 and (SUBSET < 48).sum() == 36


@functools.lru_cache
def records():
    tracks = np.stack([C.drift.maze(i)[0] for i in SUBSET])
    tracks[..., 2] = np.unwrap(tracks[..., 2], axis=1)
    return {"pose": torch.from_numpy(tracks)}


@contextmanager
def panel():
    with ExitStack() as stack:
        for m in (C, M, S):
            stack.enter_context(patch.object(m, "INDEX", SUBSET))
            stack.enter_context(patch.object(m, "N", len(SUBSET)))
            stack.enter_context(patch.object(m, "records", records))
        yield


def label(name, k):
    return name if k == 722 else f"{name}-{k}"


def result(name, k):
    return f"hold-{name}-{k}"


def fit(name, seed):
    k = int(seed)
    assert k in SEEDS and name in LABELS
    tag = label(name, k)
    with patch.object(M, "SEED", k):
        if k == 922 and not (M.OUT / f"motion-{tag}.pt").exists():
            M.train(name, alias=tag)
        with panel():
            M.test(name, alias=tag, prefix=result(name, k), trials=TESTS)


def score():
    measurements = {}
    with panel():
        for name in LABELS:
            for k in SEEDS:
                a, den = S.grade(result(name, k), TESTS)
                assert len(a) == len(TESTS) + 3
                measurements[(name, k)] = a
    pairs = {}

    def contrast(a, b):
        n1, m1 = a
        n2, m2 = b
        return dict(address=S.ratios(n1 - n2, den), metric=ci(m1 - m2))

    for seed in (722, 922, "mean"):

        def part(method, key, seed=seed):
            if seed != "mean":
                return measurements[(method, seed)][key]
            return tuple(np.mean(d, axis=0) for d in zip(*(measurements[(method, k)][key] for k in SEEDS)))

        group = pairs[seed] = {}
        for test in TESTS[:3]:
            row = group[test] = {}
            for name in LABELS:
                dead = test.split("-")[0] + "-dead"
                row[name] = contrast(part(name, test), part(name, dead))
            row["conditional_minus_control"] = contrast(part("variance", test), part("reliable", test))
            print(
                seed,
                test,
                "gain",
                np.round(row["variance"]["address"], 4),
                "versus control",
                np.round(row["conditional_minus_control"]["address"], 4),
            )
        group["appearance_effect"] = {
            name: contrast(part(name, TESTS[0]), part(name, TESTS[3])) for name in LABELS
        }
    result_data = dict(n=float(den.sum()), ids=SUBSET.tolist(), comparisons=pairs)
    (M.D.HOME / "replication.json").write_text(
        json.dumps(result_data, indent=1, allow_nan=False, default=lambda v: v.item()) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score()
    else:
        M.stage("cuda")
        for tag in sys.argv[1:]:
            fit(*tag.split(":"))
