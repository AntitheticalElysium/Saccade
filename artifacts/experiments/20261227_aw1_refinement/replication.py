"""Hold the label and sensor tapes to account on each step of the two continuations."""

import sys, json
from pathlib import Path
import numpy as np
import decisions

ROOT = Path(__file__).resolve().parent


def training(labels):
    def get(name):
        d = ROOT / "run" / "recovery" / name
        raw = [json.loads(l) for l in (d / "log.jsonl").read_text().splitlines()]
        assert len(raw) == 1250
        sources = {v: json.loads((d / f"restore_{v}.json").read_text()) for v in [0, 4, 32, 1250]}
        return sources, raw

    (p, a), (q, b) = map(get, labels)
    assert p[0]["proof"] == q[0]["proof"] and p[0]["code"] == q[0]["code"]
    assert p[0]["init"] == 1226 and q[0]["init"] == 3319
    out = dict(labels=labels, parent=p[0]["parent"], updates=len(a), exposures=a[-1]["labels"], changed={})
    for j in p:
        assert p[j]["parent"] == q[j]["parent"] == p[0]["parent"]
        out["changed"][j] = [k for k in p[j]["proof"] if p[j]["proof"][k] != q[j]["proof"][k]]
    keys = [
        "turn",
        "update",
        "frames",
        "world_lr",
        "memory",
        "first",
        "checked",
        "eye",
        "digest",
        "lessons",
        "n",
        "labels",
        "rate",
    ]
    out["mismatches"] = {k: sum(x[k] != y[k] for x, y in zip(a, b)) for k in keys}
    assert not any(out["mismatches"].values()), out["mismatches"]
    x, y = [np.stack([r["world"] for r in stream]) for stream in [a, b]]
    assert x.shape == y.shape == (1250, 5)
    np.testing.assert_array_equal(x[0], y[0])
    out["step_one_gradient_norm_difference"] = abs(a[0]["norm"] - b[0]["norm"])
    out["abs_loss_change"] = dict(
        zip(["visual", "reward", "forecast", "continuation", "movement"], abs(x - y).mean(0))
    )
    out["world_means"] = [m.mean(0) for m in (x, y)]
    print(out["changed"], out["mismatches"], out["world_means"])
    return out


def measure(labels, n):
    x, y = [decisions.gather(ROOT / "run" / k / f"panel_{n}_8", n)[0] for k in labels]
    for k in x:
        if k != "agent":
            np.testing.assert_array_equal(x[k], y[k])
    mask = x["keep"]
    w = x["world"][mask]
    logits = [z["agent"][mask, :, 0].astype(float) for z in (x, y)]

    def norm(g):
        v = g - g.max(-1, keepdims=True)
        return np.exp(v) / np.exp(v).sum(-1, keepdims=True)

    def rows(a, b):
        dist = 0.5 * abs(norm(a) - norm(b)).sum(-1)
        return dict(zip(["variation", "different"], decisions.estimate([dist, a.argmax(-1) != b.argmax(-1)], w)))

    z = dict(n=len(w), test_worlds=len(np.unique(w)))
    for i, k in enumerate(decisions.EXPANDED):
        z[k] = rows(logits[0][:, i], logits[1][:, i])
    return z


def office(label):
    p = np.load(ROOT / "run" / label / "choices_512_256.npz")
    # Use exactly the deployed readout, rather than pooling the three
    # models used for the held-out diagnostic.
    x, y = p["intent"][0].astype(float), p["intent_swap"][0].astype(float)
    trial = []
    for n in range(256):
        a = np.load(ROOT / "run" / label / "looks_dev" / f"{n:04d}.npz")
        trial.extend([n] * len(a["t"]))
    assert x.shape == y.shape == (len(trial), 49)
    for v in (x, y):
        np.testing.assert_allclose(v.sum(1), 1, atol=2.0e-6)
    return dict(
        zip(
            ["tv", "change", "effective_windows"],
            decisions.estimate(
                [
                    abs(x - y).sum(-1) / 2,
                    x.argmax(1) != y.argmax(1),
                    np.exp(-(x * np.log(x.clip(min=1.0e-39))).sum(-1)),
                ],
                np.array(trial) % 128,
            ),
        )
    )


if __name__ == "__main__":
    fits = sys.argv[1].split(",")
    r = {k: office(k) for k in fits}
    if len(fits) == 2:
        r["handoff"] = training(fits)
        r["actors"] = measure(fits, 144)
    print(str(r[fits[0]])[:380])
    (ROOT / ("replicated.json" if len(fits) == 2 else fits[0] + "_targeting.json")).write_text(
        json.dumps(r, allow_nan=False, indent=1, default=lambda a: a.tolist()) + "\n"
    )
