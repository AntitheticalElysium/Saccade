"""Change only the accuracy of the local reference, without modifying Claude's study."""

import numpy as np
import json
from pathlib import Path
import sys
import torch
from unittest.mock import patch
import replicate as T
from replicate import M, S, C, ci

HERE = Path(__file__).parent
CASES = ("variance", "good", "poor")


def label(kind, k, second=True):
    if kind == "variance":
        return T.result(kind, k) if second else "matched-variance"
    return f"between-{kind}-{k}" + ("-72" if second else "-24")


def simulate(increments, preset, index):
    random = np.random.default_rng([933, index])
    slip, sigma, yaw = C.drift.ROBOTS[preset]
    u = increments.double().numpy().copy()
    assert np.max(np.abs(u[0])) < 1e-10
    distance = np.linalg.norm(u[1:, :2], axis=1)
    slot = np.floor(distance.cumsum() / 20).astype(int)
    u[1:, :2] += u[1:, :2] * slip * random.normal(size=(int(slot.max()) + 1, 1))[slot] + sigma * distance[
        :, None
    ] * random.normal(size=(len(slot), 2))
    u[1:, 2] += np.radians(yaw) * np.sqrt(distance / 100) * random.normal(size=len(slot))
    return torch.as_tensor(u)


def measured(kind):
    tape = torch.cat([M.read(g, "instrument") for g in M.D.SPLIT["fit"]]).double()
    if kind == "variance":
        return tape
    return torch.stack([simulate(u, kind, i) for i, u in enumerate(tape)])


def measure():
    bank = {}
    for kind in CASES:
        path = M.O.integrate(measured(kind))
        if kind == "variance":
            reference = path
        arm = bank[kind] = {}
        for stride in [1, 50, 64, 256, 1000]:

            def relative(z):
                return C.O.rot(z[:, stride:, :2] - z[:, :-stride, :2], -z[:, :-stride, 2]), z[
                    :, stride:, 2
                ] - z[:, :-stride, 2]

            x, a = relative(path)
            y, b = relative(reference)
            arm[stride] = dict(
                travel=ci((x - y).norm(dim=-1).mean(1).numpy()),
                angle=ci((a - b).abs().rad2deg().mean(1).numpy()),
            )
        print(kind, arm[50], arm[1000])
    (HERE / "teacher_drift.json").write_text(json.dumps(bank, indent=1, allow_nan=False) + "\n")


def dataset(kind, device):
    shards = list(M.D.SPLIT["fit"])
    tapes, spread = M.load(shards, "inferred")
    tapes["pose"] = M.O.integrate(measured(kind))
    tapes["cue"] = M.cue.commands(shards)
    return {k: v.to(device) for k, v in tapes.items()}, spread


def check():
    a, b = dataset("variance", "cpu")
    x, y = M.inputs("variance", "cpu")
    for j in a:
        torch.testing.assert_close(a[j], x[j], rtol=0, atol=0)
    for k, v in zip(b, y):
        torch.testing.assert_close(k, v, rtol=0, atol=0)
    print("identical measurements for the reference input")
    measure()


def fit(kind, k):
    assert k in T.SEEDS and kind in CASES[1:]
    M.stage("cuda")
    name = f"accuracy-{kind}-{k}"
    with patch.object(M, "SEED", k), patch.object(M, "inputs", lambda n, d: dataset(kind, d)):
        if not (M.OUT / f"motion-{name}.pt").exists():
            M.train("variance", alias=name)
    if k == T.SEEDS[0]:
        M.test("variance", alias=name, prefix=label(kind, k, False), trials=M.FIXTURE)
    with T.panel():
        M.test("variance", alias=name, prefix=label(kind, k), trials=T.TESTS)


def score():
    for kind in CASES[1:]:
        S.grade(label(kind, T.SEEDS[0], False), M.FIXTURE)
    results = {}
    with T.panel():
        for k in T.SEEDS:
            for kind in CASES:
                results[k, kind], n = S.grade(label(kind, k), T.TESTS)
                assert len(results[k, kind]) == len(T.TESTS) + 3
    table = dict(n=int(n.sum()), tests={})

    def contrast(a, b):
        x, y = a
        u, v = b
        return dict(address=S.ratios(x - u, n), position=ci(y - v))

    for k in (*T.SEEDS, "mean"):

        def get(kind, key, k=k):
            if k != "mean":
                return results[k, kind][key]
            return tuple(np.mean(x, axis=0) for x in zip(*(results[j, kind][key] for j in T.SEEDS)))

        rows = table["tests"][k] = {}
        for key in T.TESTS[:3]:
            rows[key] = {}
            for kind in CASES:
                dead = key.split("-")[0] + "-dead"
                now = get(kind, key)
                for a, b in zip(get(kind, dead), get("variance", dead)):
                    np.testing.assert_array_equal(a, b)
                r = dict(
                    score=S.ratios(now[0], n),
                    error=ci(now[1]),
                    count=contrast(now, get(kind, dead)),
                    excellent=contrast(now, get("variance", key)),
                )
                if key == T.TESTS[0]:
                    r["appearance"] = contrast(now, get(kind, T.TESTS[3]))
                rows[key][kind] = r
                if k == "mean":
                    print(
                        kind,
                        key,
                        np.round(r["score"], 4),
                        np.round(r["count"]["address"], 4),
                        np.round(r["excellent"]["address"], 4),
                    )
    (HERE / "between.json").write_text(
        json.dumps(table, indent=1, allow_nan=False, default=lambda v: v.item()) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score()
    elif sys.argv[1] == "check":
        check()
    else:
        for item in sys.argv[1:]:
            method, k = item.split(":")
            fit(method, int(k))
