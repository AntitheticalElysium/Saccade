"""Apply the old position judge after the walk, and measure actual geometric addresses too."""

import sys
import numpy as np
import torch
import json
import data_view as D
import optics as O
import addresses as A
from grade import ci

sys.path.insert(0, str(D.HOME.parent / "20261227_spatial_belief"))
import often
import drift

ROOT = D.OUT
WAYS = (
    "oracle estimated points appearance oracle-clean estimated-clean estimated-wrong command camera".split()
)


def prepare():
    items = []
    for n in range(5, 25):
        truth, rel, cam, solid = drift.maze(n)
        before = often.before(truth, rel, solid, 0.25)
        t, c = np.nonzero(
            (before[0] >= 0) & (np.arange(1001)[:, None] >= 200) & (np.arange(1001)[:, None] % 10 == 0)
        )
        delta = truth - truth[0]
        delta[:, :2] = drift.turn(delta[:, :2], -truth[0, 2])
        items.append((delta, rel, t, c, before[0, t, c], before[1, t, c]))
    return items


def as_steps(x):
    v = O.rot(x[:, 1:, :2] - x[:, :-1, :2], -x[:, :-1, 2])
    u = x[:, 1:, 2:] - x[:, :-1, 2:]
    return torch.nn.functional.pad(torch.cat([v, u], -1), (0, 0, 1, 0))


def addresses(label, out, mode):
    idx = range(5, 25)
    with np.load(A.fixture) as panel:
        sz = panel["rows"]
        start, stop = np.searchsorted(sz[:, 0], (5, 25))
        assert (sz[:, 0] == np.sort(sz[:, 0])).all()
        subset = sz[start:stop]
        links = panel["choices"]
        used = links[(links[:, 0] >= start) & (links[:, 0] < stop)].copy()
        used[:, 0] -= start
        maps = panel["groups"][5:25]
    root = label.split("-")[0]
    if root in ("oracle", "points"):
        cube = torch.stack([torch.as_tensor(drift.maze(i)[1]) for i in idx])
        depth = (cube[..., 0] * O.C - cube[..., 2] * O.S).float()
    else:
        src = {"command": "residual", "camera": "video"}.get(root, "noisy")
        d = {a: np.load(ROOT / f"pred-{src}_2401_2400-{a}.npz")["distance"] for a in np.unique(maps[:, 0])}
        depth = torch.from_numpy(np.stack([d[a][b] for a, b in maps]))
    f = torch.from_numpy(out[mode]).double()
    query = torch.from_numpy(out["prior"]).double() if mode == "post" else f.clone()
    steps = as_steps(f)
    other = as_steps(torch.cat([f[:, :1], query[:, 1:]], 1))
    other[:, 1:, :2] = O.rot(query[:, 1:, :2] - f[:, :-1, :2], -f[:, :-1, 2])
    other[:, 1:, 2] = query[:, 1:, 2] - f[:, :-1, 2]
    if mode == "dead":
        torch.testing.assert_close(steps, other)
    hit = A.paths(steps, depth, subset, used, np.arange(25) - 5, other)
    return A.stats(subset, hit)["all"]


def assess(obs, items, mode):
    out = []
    r = obs[mode].astype(float).copy()
    r[..., :2] *= float(obs["scale"])
    for s, (pose, rel, t, c, old, cell) in enumerate(items):
        x = r[s]
        e = np.linalg.norm(x[:, :2] - pose[:, :2], axis=-1)[200:]
        a = np.abs(np.arctan2(np.sin(x[:, 2] - pose[:, 2]), np.cos(x[:, 2] - pose[:, 2])))[200:]

        def visible(at):
            f = often.lay(rel, at)
            return np.linalg.norm(f[t, c] - f[old, cell], axis=-1)

        v = visible(x)
        sig = obs["sigma"][s, 200:, 0] * float(obs["scale"])
        out.append(
            [
                e.mean(),
                np.median(e),
                np.quantile(e, 0.95),
                np.rad2deg(a).mean(),
                (v < 0.25).mean(),
                (v < 0.5).mean(),
                (e < 2.45 * sig).mean(),
                (e < 1.515 * sig).mean(),
                sig.mean(),
                (e >= 2.0).mean(),
                e[-1],
            ]
        )
    return np.asarray(out)


def main(labels, age=1000, rows=1024, cells=12):
    items = prepare()
    results = {}
    raw = {}
    for label in labels:
        f = ROOT / f"walk-{label}-{age}-{rows}-{cells}.npz"
        if not f.exists():
            continue
        inp = dict(np.load(f))
        tab = results[label] = {
            "scale_report": float(inp["scale"]),
            "trust": list(inp["trust"][:, 200:].mean((0, 1))),
        }
        got = {k: assess(inp, items, k) for k in ["post", "prior", "dead"]}
        for k, v in got.items():
            raw[label + "-" + k] = v
        got["effect"] = got["post"] - got["dead"]
        for k, q in got.items():
            tab[k] = dict(
                zip(
                    [
                        "m",
                        "median",
                        "q95",
                        "yaw",
                        "reaches25",
                        "reaches50",
                        "covered95",
                        "covered68",
                        "sigma",
                        "over2",
                        "end",
                    ],
                    [ci(x) for x in q.T],
                )
            )
            if k in ("post", "dead"):
                tab[k]["address"] = addresses(label, inp, k)
        print(
            label,
            *[round(tab[k]["m"][0], 4) for k in ["dead", "prior", "post"]],
            *[round(tab[k]["reaches25"][0], 4) for k in ["dead", "post"]],
            *[round(tab[k]["address"]["newest"][0], 4) for k in ["dead", "post"]],
            round(tab["post"]["covered95"][0], 3),
            flush=True,
        )
    comparisons = {}
    for x, y in [
        ("estimated", "oracle"),
        ("estimated", "estimated-wrong"),
        ("points", "oracle"),
        ("appearance", "oracle"),
        ("estimated-clean", "oracle-clean"),
    ]:
        if x in results and y in results:
            vals = raw[x + "-post"] - raw[y + "-post"]
            comparisons[x + " minus " + y] = {
                k: ci(vals[:, j]) for k, j in [("position", 0), ("yaw", 3), ("alignment", 4)]
            }
    digest = (
        "1a2a1cf52729ab91103e774adde15ee3346d11be3dcb0baf0aaa4fc32fdb1bc7"
        if age == 4000
        else "37c151ba9e14e5a4abf18b96277e5b0eaf3f2c3b3e1c35a57290bfe451e461b9"
    )
    dest = f"transfer-{age}-{rows}-{cells}"
    data = {
        "inputs": dict(age=age, rows=rows, cells=cells, source=digest),
        "results": results,
        "compare": comparisons,
    }
    np.savez_compressed(ROOT / (dest + ".npz"), **raw)
    (D.HOME / (dest + ".json")).write_text(
        json.dumps(data, indent=1, default=lambda x: x.item(), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main(WAYS, *[int(x) for x in sys.argv[1:]])
