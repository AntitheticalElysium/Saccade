"""Geometric scope diagnostic. All earlier camera positions, on the same 768 forecast frames."""

import json, sys, time
from collections import defaultdict
import numpy as np, torch
from hidden import l2
import walk_data as W, relation as K, attribution as A
from walk_data import E, ROOT, turn


def panel(g):
    all_ = []
    for j in range(24):
        p = np.load(W.OUT / "world" / f"frame-{g}-{j}-clean-bare.npz")
        t = p["t"]
        assert len(t) == 8
        for a in t:
            s = np.r_[np.arange(a - 4), a]
            all_.append(np.c_[s * 0 + j, s, s * 0 + a])
    return np.concatenate(all_).T.astype(int)


@torch.no_grad()
def moments(g, context, ref):
    real = E.sensor(g)
    d = K.CE.supplied(g, context)
    data = d["pose"]
    truth = real["pose"]
    j, s, t = panel(g)
    out = {}
    movement = lambda p: turn(-p[j, t, 2], p[j, s, :2] - p[j, t, :2])
    compare = lambda delta: l2(movement(data) + turn(-data[j, t, 2], delta) - movement(truth))
    out["file"] = compare(np.zeros((len(s), 2)))
    lane, data_s, cell, data_t, asked = ref[ref[:, 0] == g, 1:].T
    # Keep only the eligible source rows in those return-rich frames.
    judged = {tuple(row) for row in zip(j, t)}
    keep = np.array([(a, b) in judged for a, b in zip(lane, data_t)])
    u, v, r, y, k = [x[keep] for x in (lane, data_s, cell, data_t, asked)]
    loc = W.RAY[r] * real["correct"][u, v, r, None]
    xy = turn(data[u, v, 2], loc[:, :2]) + data[u, v, :2]
    project = lambda shift: W.addresses.project(np.c_[xy + shift, loc[:, 2]], data[u, y], k).astype(float)
    hits = {"file": project(0.0)}
    for tag, scheme in [("time", "time"), ("linked", "persistent-linked")]:
        errors = []
        okay = []
        for i, seed in enumerate(E.SEEDS):
            m, _ = K.restore(scheme, seed)
            scale = K.temperature(scheme, seed)
            pars = K.CE.params(m, d, "correct", i, W.TIMES[::8])
            if tag == "time":
                fade = json.loads((ROOT / "attribution.json").read_text())["fade"]
                states = A.standalone(pars, fade)
            else:
                assert m.link and m.separate
                states = K.online(m, pars, (torch.empty(0), None))
            shift = K.read(m, scale, pars, states, j, s, t).numpy()
            errors.append(compare(shift))
            if tag == "linked":
                assert not shift[t == s].any()
            push = K.read(m, scale, pars, states, u, v, y).numpy()
            okay.append(project(push))
        out[tag] = np.mean(errors, axis=0)
        hits[tag] = np.mean(okay, axis=0)
    delay = t - s
    cases = {
        "same": delay == 0,
        "5_16": (delay >= 5) & (delay <= 16),
        "17_64": (delay > 16) & (delay <= 64),
        "65_256": (delay > 64) & (delay <= 256),
        "older": delay > 256,
    }
    rows = {}
    for tag, select in cases.items():
        unit = j[select]
        cnt = np.bincount(unit, minlength=24)
        assert cnt.min() > 0
        rows[tag] = {
            "n": int(cnt.sum()),
            **{key: np.bincount(unit, weights=item[select]) / cnt for key, item in out.items()},
        }
    return rows, dict(**hits, walk=g * 24 + u)


def run():
    queries = W.old_queries()
    data = {}
    tic = time.monotonic()
    for grade in ("poor", "clean"):
        tab = data[grade] = {}
        raw = [moments(g, grade, queries) for g in E.DEV]
        for group in raw[0][0]:
            q = [u[group] for u, _ in raw]
            h = {key: np.concatenate([x[key] for x in q]) for key in ("file", "time", "linked")}
            stats = lambda a: E.interval(a, np.arange(len(a)))
            tab[group] = dict(
                comparisons=sum(w["n"] for w in q),
                file=stats(h["file"]),
                time=stats(h["time"]),
                linked=stats(h["linked"]),
                time_gain=stats(h["file"] - h["time"]),
                linked_gain=stats(h["file"] - h["linked"]),
                vs_time=stats(h["time"] - h["linked"]),
            )
            print(grade, group, *[round(y.mean(), 4) for y in h.values()], flush=True)
        grid = {k: np.concatenate([v[k] for _, v in raw]) for k in raw[0][1]}
        assert len(grid["file"]) == 5921
        row = tab["returns"] = {k: E.interval(grid[k], grid["walk"]) for k in ("file", "time", "linked")}
        row["linked_minus_time"] = E.interval(grid["linked"] - grid["time"], grid["walk"])
        print(grade, "hits", row, round(time.monotonic() - tic, 2), flush=True)
    (ROOT / "local.json").write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    run()
