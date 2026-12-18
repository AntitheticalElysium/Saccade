"""Fixed linear measurements, labels supplied for scoring a known transition. No retrieval training."""

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
A = ROOT.parent / "20261218_request_audit"
DATA = Path.home() / ".cache/saccade_runs/20261218_request_context/data"
GROUPS = [0, 1, 2, 3, 9, 10, 11, 12]
TAGS = ["drink", "cow", "plant"]


def probe(x, y, q):
    # Multiclass least squares. Same per-standardized-column L2 penalty in every comparison.
    x = x.astype(np.float64)
    mean = x.mean(0)
    sd = x.std(0).clip(min=1.0e-6)
    x = (x - mean) / sd
    q = (q - mean) / sd
    label = np.eye(10)[y.astype(int)]
    assert (y >= 0).all() and (y < 10).all()
    base = label.mean(0)
    gram = x.T @ x
    gram.flat[:: len(gram) + 1] += len(x) * 0.0001
    coef = np.linalg.solve(gram, x.T @ (label - base))
    return (q @ coef + base).argmax(-1)


def make(g):
    z = dict(np.load(DATA / f"meta{g}.npz"))
    labels = dict(np.load(A / f"run/logged{g}.npz"))
    v = np.load(DATA / f"{g}_p.npy", mmap_mode="r")
    s = np.load(ROOT / "run" / f"features{g}.npy", mmap_mode="r")
    if g < 4:
        items = [
            (int(col), int(t), k)
            for k in TAGS
            for col, t in zip(*np.where(labels[k] & ~labels["dead"] & z["variant"][:, None].astype(bool)))
        ]
    else:
        events = json.loads((A / "laws.json").read_text())["batches"][str(g)]["strict"]
        items = [(a["world"] % 24, a["source"], a["tag"]) for a in events]
    col, t, tag = map(np.array, zip(*items))
    frame = labels["time"][col, t]
    assert np.all(z["act"][col, frame] == 5) and not z["first"][col, frame + 1].any()
    assert all(labels[k][j, a] for j, a, k in items)
    dr = tag == "drink"
    slot = np.where(dr, 65, 64)
    x = dict(
        world=col + 24 * g,
        source=t,
        tag=tag,
        before=np.where(dr, labels["raw"][col, t], labels["food"][col, t]),
        delta=np.where(dr, labels["d"][col, t], labels["f"][col, t]),
        action=z["act"][col, frame],
        r=z["reward"][col, frame + 1],
        done=z["done"][col, frame + 1],
        coarse=np.stack([v[col, frame + k, slot] for k in (0, 1)], 1).astype(float),
        sensory=np.stack([s[col, frame + k, 0] for k in (0, 1)], 1),
        full=np.stack([s[col, frame + k, 1] for k in (0, 1)], 1),
    )
    x["after"] = x["before"] + x["delta"]
    if g >= 9:
        amount = np.array([a["law"] for a in events])
        assert np.array_equal(x["delta"], np.minimum(amount, 9 - x["before"]))
        print("uniquely identified, clipped", g, int((amount != x["delta"]).sum()))
        for kind, pre, diff in zip(tag, x["before"], x["delta"]):
            choices = {"drink": [1, 2, 3, 4], "cow": [1, 2, 3, 4, 6, 8], "plant": [1, 2, 4, 6, 8]}[kind]
            assert (np.minimum(choices, 9 - pre) == diff).sum() == 1
    return x


def decode():
    groups = [make(g) for g in GROUPS]
    z = {k: np.concatenate([x[k] for x in groups]) for k in groups[0]}
    y = z["delta"]
    train = z["world"] < 96
    assert (train.sum(), (~train).sum()) == (4006, 752)
    query = ~train
    # One set of coefficients per event kind. The action is constant; the reward and done are supplied separately.
    features = {"outcome": np.c_[z["r"], z["done"].astype(int)]}
    for k in ["full", "sensory", "coarse"]:
        f = z[k]
        features[k + "_before"] = f[:, 0]
        features[k + "_after"] = f[:, 1]
        features[k + "_pair"] = f.reshape(len(f), -1)
        features[k + "_pair_outcome"] = np.c_[features[k + "_pair"], features["outcome"]]
        features[k + "_difference"] = f[:, 1] - f[:, 0]
    data = {k: v[query] for k, v in z.items() if k in ["world", "source", "tag", "delta", "before", "after"]}
    data["mode"] = np.empty(query.sum(), int)
    for k in features:
        data[k] = np.empty(query.sum(), int)
    for tag in TAGS:
        fit = train & (z["tag"] == tag)
        test = query & (z["tag"] == tag)
        rows = data["tag"] == tag
        data["mode"][rows] = np.bincount(y[fit].astype(int)).argmax()
        for k, f in features.items():
            data[k][rows] = probe(f[fit], y[fit], f[test])
        for k in ["full", "sensory", "coarse"]:
            f = z[k]
            X = f[fit].reshape(-1, f.shape[2])
            Y = np.stack([z["before"][fit], z["after"][fit]], 1).ravel()
            answers = probe(X, Y, f[test].reshape(-1, f.shape[2])).reshape(-1, 2)
            data.setdefault(k + "_via_digits", np.empty(query.sum(), int))[rows] = (
                answers[:, 1] - answers[:, 0]
            )
            for i in [0, 1]:
                data.setdefault(k + "_digit" + str(i), np.empty(query.sum(), int))[rows] = answers[:, i]
    np.savez_compressed(ROOT / "predictions.npz", **data)
    return data


def report(d):
    _, keep = np.unique(np.c_[d["world"], d["source"]], axis=0, return_index=True)
    distinct = np.zeros(len(d["tag"]), bool)
    distinct[keep] = True
    labels = ["all", "distinct", *TAGS]
    result = {}
    for tag in labels:
        sel = (
            np.ones(len(distinct), bool)
            if tag == "all"
            else distinct
            if tag == "distinct"
            else d["tag"] == tag
        )
        world, inv = np.unique(d["world"][sel], return_inverse=True)
        draw = np.random.default_rng(39417).multinomial(
            len(world), np.full(len(world), 1 / len(world)), size=10000
        )
        counts = draw @ np.bincount(inv)
        o = result[tag] = dict(n=int(sel.sum()), worlds=len(world), scores={})

        def stat(x):
            z = draw @ np.bincount(inv, weights=x)
            return [float(x.mean()), *np.quantile(z / counts, [0.025, 0.975]).tolist()]

        for key, a in d.items():
            if key in ["tag", "world", "source", "delta", "before", "after"]:
                continue
            label = "before" if key.endswith("digit0") else "after" if key.endswith("digit1") else "delta"
            o["scores"][key] = stat(a[sel] == d[label][sel])
        for k, other in [
            ("sensory_pair", "full_pair"),
            ("coarse_pair", "sensory_pair"),
            ("full_pair", "mode"),
            ("sensory_pair", "mode"),
            ("sensory_pair", "sensory_before"),
        ]:
            o["scores"][k + "-" + other] = stat(
                (d[k][sel] == d["delta"][sel]).astype(float) - (d[other][sel] == d["delta"][sel])
            )
    (ROOT / "availability.json").write_text(json.dumps(result, indent=1) + "\n")
    for k, v in result.items():
        print(
            k,
            v["n"],
            [
                (q, round(v["scores"][q][0], 3))
                for q in [
                    "mode",
                    "outcome",
                    "full_before",
                    "full_pair",
                    "sensory_pair",
                    "coarse_pair",
                    "full_via_digits",
                    "sensory_via_digits",
                    "coarse_via_digits",
                ]
            ],
        )


if __name__ == "__main__":
    import sys

    report(dict(np.load(ROOT / "predictions.npz")) if "--report" in sys.argv else decode())
