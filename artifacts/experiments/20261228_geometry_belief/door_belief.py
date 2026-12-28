"""Frozen predictions of the first changed view of an earlier barrier.
The world consumes only the prefix t-1. Which hypothesis is true at t is never passed to draw.
"""

from pathlib import Path
import sys, json, hashlib, time, gc
from unittest.mock import patch
import torch, numpy as np
import segments as S
from segments import W, WF, J
from world import M, SP, TR, N, D
from variants import replacement
from opening import HOME, HERE, RAW
from forecast import history

FOLDER = HOME / "read"
FOLDER.mkdir(exist_ok=True)
CONFIG = json.loads((HERE / "opening_census.json").read_text())
TAPES = 4
SITES = ("whole", "archive", "belief_record", "belief", "denied", "record", "control")


def choose(d):
    meta = json.loads(str(d["metadata"]))
    counts = d["change"]
    assert meta["max_position"] < 1.1e-6 and "llvmpipe" in meta["renderer"]
    candidates = []
    for b, t, gap in meta["gap"]:
        changed = int(counts[t, 4])
        before = counts[:t, 4].sum()
        ratio = float(before / max(counts[:t, 1].sum(), 1))
        if gap < 65 or counts[:t, 4].max() < 49 or changed < 12 or counts[t, 1] > changed * 2 or ratio < 0.80:
            continue
        assert not counts[t - 65 : t].any()
        candidates.append(
            dict(
                t=t,
                gap=gap,
                before=int(before),
                ratio=ratio,
                pixels=changed,
                frac=changed / int(counts[t, 1]),
            )
        )
    return max(candidates, key=lambda r: (r["pixels"], -r["t"])) if candidates else None


def load(item):
    p = HOME / f"door-{item}.npz"
    with np.load(p) as x:
        d = dict(x)
    assert str(d["source"]) == N.sha(HERE / "door_render.py")
    assert json.loads(str(d["item"])) == CONFIG[item]
    return d


def examples(z, choice):
    t = choice["t"]
    variables = json.loads(str(z["item"]))
    g, j = variables["g"], variables["j"]
    original = {name: a[:, : t + 1].clone() for name, a in N.record(g, j).items()}
    alt = {k: v.clone() for k, v in original.items()}
    with np.load(RAW / f"raw-{g:05d}.npz") as item:
        source = lambda label: item[f"{j}_{label}"][: t + 1]
        cam = source("cam")
        rot = source("rot").reshape(-1, 3, 3)
        frame = source("image")
        depth = source("depth").reshape(-1, 81)
    assert np.array_equal(original["frames"][0].numpy(), frame)
    take = np.where(z["frame"] <= t)[0]
    at = z["frame"][take]
    assert at[-1] == t and np.max(at[:-1]) <= t - 66
    dist = depth.copy()
    dist[at] = z["depth"][take].reshape(-1, 81)
    alt["frames"][0, at] = torch.from_numpy(z["image"][take])
    make = lambda x: torch.from_numpy(SP.camera(cam, rot, x, 32 / np.tan(np.deg2rad(40)), 32.0, 7))
    init = make(depth)
    changed = make(dist)
    gap = float((init - original["position"][0]).abs().max())
    assert gap < 0.0001, gap
    alt["position"][0, at, 12:336] = changed[at, 12:336]
    for a in original:
        assert torch.equal(alt[a][:, t - 65 : t], original[a][:, t - 65 : t])
        if a not in ("frames", "position"):
            assert torch.equal(alt[a], original[a])
    assert torch.equal(SP.view(original["position"]), SP.view(alt["position"]))
    assert torch.equal(SP.motion(original["position"]), SP.motion(alt["position"]))
    before, after = original["frames"][0, t].numpy(), alt["frames"][0, t].numpy()
    distinct = np.max(abs(before.astype(int) - after.astype(int)), axis=2) >= 3
    assert distinct.sum() == z["change"][t, 1]
    mask = distinct.reshape(9, 7, 9, 7).any((1, 3)).reshape(81)
    assert mask.any()
    return original, alt, mask, gap


# Use the last command's prediction from the true prefix without consuming any frame at t.
history_prefix = replacement(
    TR.live,
    [
        (
            "return torch.cat(before, 1), torch.cat(after, 1), st",
            "return torch.cat([*before,last], 1), torch.cat(after, 1), st",
        )
    ],
)
sample = replacement(
    WF.shared,
    [
        ("    assert not none", "    assert not none"),
        ("manual_seed(t)", 'manual_seed(t+w["replica"]*11749)'),
        ("signals.expand(k, -1).clone()", "signals.expand(1, -1).clone()"),
        ("signals[:, -1] = torch.arange(k)", "signals[:, -1] = 0"),
        ("run(n - 1, cache, k)", "run(n - 1, cache, 1)"),
    ],
)


def before(net, cfg, c, t):
    x = {k: v[:, :t] for k, v in c.items()}
    h = net.record.zero(1, "cpu")
    bank, states, past = [], [], []
    for start in range(0, t, 64):
        f = slice(start, start + 64)
        vis = net.perception(x["frames"][:, f], x["fixation"][:, f])
        old, new = net.record.scan(vis.p, x["first"][:, f], h)
        h = new[:, -1].clone()
        past.append(old)
        bank.append(vis.parts())
        states.append(net.belief.percept_embed(vis, new))
    parts = [torch.cat(v, 1) for v in zip(*bank)]
    see = M.Percept(*parts, x["fixation"])
    embed = torch.cat(states, 1)
    record = torch.cat(past, 1)
    pre, after, st = history_prefix(net, cfg, x, see, embed, record, torch.Generator().manual_seed(1))
    assert pre.size(1) == t + 1 and st.t == t + J.P
    assert torch.equal(st.point[:, J.P : st.t], SP.point(x["position"])[:, :, st.slots])
    mind = net.belief
    y, _ = mind(
        N.pack(net, x, embed),
        mind.initial(1, "cpu"),
        x["first"].long().cumsum(1).repeat_interleave(2, 1),
        fresh=x["first"],
    )
    solo = torch.cat([torch.zeros_like(y[:, :1]), y[:, 1::2]], 1)
    v = M.Percept(*[torch.cat([a, torch.zeros_like(a[:, :1])], 1) for a in parts], c["fixation"])
    return dict(P=v, st=st, before=pre, denied=solo, record=torch.cat([record, h[:, None]], 1))


def branch(net, cfg, root, memory, belief, record, c, t, replica, solo=False, challenge=False):
    # root holds the identical recent inputs. Only these inputs at times [t-8,t-1] reach draw.
    info = {**c, "position": c["position"].clone()}
    if not challenge:
        info["position"][:, t, 12:336] = 0.0
    if memory is None:
        info["world"] = torch.full_like(info["world"], -1)
    st = root["st"] if memory is None else memory["st"]
    v = root["P"]
    if challenge:
        v = v.replace(*[q.clone() for q in v.parts()])
        for q in v.parts():
            q[:, t] = 1.75
        info["position"][:, t, 12:336] = 3.1
    w = dict(
        c=info, P=v, record=record["record"], before=belief["denied" if solo else "before"], replica=replica
    )
    return sample(net, cfg, w, st, t)[0, 0].numpy()


def target(net, c, t):
    data = net.perception(c["frames"][:, t : t + 1], c["fixation"][:, t : t + 1])
    return data.p[0, 0].float().numpy()


@torch.no_grad()
def score(net, cfg, item, z, stats, verify=False):
    tic = time.monotonic()
    a, b, mask, error = examples(z, stats)
    t = stats["t"]
    with S.active():
        first = before(net, cfg, a, t)
        other = before(net, cfg, b, t)
        assert all(
            torch.equal(v[:, t - J.P :], w[:, t - J.P :])
            for v, w in zip(first["P"].parts(), other["P"].parts())
        )
        block = slice(t - J.P, t + 1)
        changes = {}
        for k in ("before", "denied", "record"):
            v = first[k][:, block]
            w = other[k][:, block]
            changes[k] = float((w - v).norm() / v.norm().clamp(min=1.0e-8))
        print(
            "exam",
            item,
            t,
            "cells",
            int(mask.sum()),
            "history",
            round(time.monotonic() - tic, 2),
            "rss",
            W.resident(),
            flush=True,
        )
        pred = []
        for i in range(TAPES):
            one = lambda *args, **kw: branch(net, cfg, *args, t=t, replica=i, **kw)
            left = one(first, first, first, first, a)
            right = one(other, other, other, other, b)
            switched = one(first, other, first, first, a)
            empty = one(first, None, first, first, a)
            absent = one(other, None, other, other, b)
            belief = one(first, None, other, first, a)
            record = one(first, None, first, other, a)
            before_a = one(first, None, first, first, a, solo=True)
            before_b = one(first, None, other, first, a, solo=True)
            control = one(first, first, first, first, a, challenge=True)
            assert np.array_equal(control, left)
            pred.append(
                np.stack(
                    [
                        [left, right],
                        [left, switched],
                        [empty, absent],
                        [empty, belief],
                        [before_a, before_b],
                        [empty, record],
                        [left, control],
                    ]
                )
            )
            if verify and i == 0:
                w = dict(c=a, P=first["P"], record=first["record"], before=first["before"])
                literal = WF.shared(net, cfg, w, first["st"], t)[0, 0].numpy()
                gap = np.max(abs(left - literal))
                print("first level of unaltered draw", gap, flush=True)
                assert gap < 0.0001
    p = np.stack(pred)
    assert np.isfinite(p).all() and np.max(abs(p[0] - p[1])) > 0.0
    real = np.stack([target(net, c, t) for c in (a, b)])
    assert np.isfinite(real).all()
    return dict(
        pred=p,
        goal=real,
        sites=SITES,
        mask=mask,
        changes=json.dumps(changes),
        stats=json.dumps(stats),
        camera_match=error,
        item=item,
        elapsed=time.monotonic() - tic,
    )


def run(which):
    check = which == "check"
    net, cfg, meta = N.network(5)
    provenance = {
        **history(),
        "model": meta["model"],
        "source": N.sha(Path(__file__)),
        "library": N.sha(W.OUT / "segment.so"),
        "scene": N.sha(HERE / "door_render.py"),
    }
    n = 0
    for k, item in CONFIG.items():
        if check and k != "10-8":
            continue
        if not check and item["g"] not in (2, 3, 4, 5):
            continue
        src = HOME / f"door-{k}.npz"
        if not src.exists():
            if which == "available":
                continue
            raise FileNotFoundError(src)
        dst = FOLDER / src.name
        if dst.exists():
            with np.load(dst) as x:
                assert json.loads(str(x["source"])) == provenance
            continue
        z = load(k)
        row = choose(z)
        if row is None:
            assert not check
            continue
        values = score(net, cfg, k, z, row, verify=check)
        with dst.with_suffix(".part").open("wb") as f:
            np.savez(f, **values, source=json.dumps(provenance))
        dst.with_suffix(".part").replace(dst)
        n += 1
        print("saved", k, "seconds", round(values["elapsed"], 1), "rss", W.resident(), flush=True)
        D.shard.cache_clear()
        gc.collect()
    print("completed", n, flush=True)


if __name__ == "__main__":
    assert sys.argv[1] in ("check", "available", "dev")
    run(sys.argv[1])
