"""With both sensor histories held fixed, separately cross surface addresses and the rest of the archive."""

from copy import copy
import numpy as np
import torch, time, json, sys, gc
from pathlib import Path
from door_belief import W, N, S, HOME, HERE, TAPES, FOLDER, choose, load, examples, before, branch, target
from same_records import fingerprint

OUT = HOME / "address"
OUT.mkdir(exist_ok=True)


def mix(which, base):
    st = copy(base["st"])
    st.point = which["st"].point
    return dict(st=st)


@torch.no_grad()
def one(net, cfg, name):
    started = time.monotonic()
    src = load(name)
    q = choose(src)
    t = q["t"]
    a, b, mask, _ = examples(src, q)
    with np.load(FOLDER / f"door-{name}.npz") as original:
        assert str(original["item"]) == name and np.array_equal(mask, original["mask"])
        assert json.loads(str(original["source"]))["source"] == N.sha(HERE / "door_belief.py")
        code = original["goal"]
        ref = original["pred"][:, 1]
    with S.active():
        left = before(net, cfg, a, t)
        right = before(net, cfg, b, t)
        data = [left, mix(right, left), mix(left, right), right]
        rows = [left["st"], right["st"]]
        hashes = [fingerprint(s) for s in rows]
        for field in ("eye", "ahead", "world", "life", "quality"):
            assert torch.equal(getattr(rows[0], field), getattr(rows[1], field))
        changed = (rows[0].point != rows[1].point).any(-1).sum().item()
        assert all(np.array_equal(target(net, x, t), code[r]) for r, x in enumerate((a, b)))
        draw = []
        for seed in range(TAPES):
            draw.append(np.stack([branch(net, cfg, left, mem, left, left, a, t, seed) for mem in data]))
        gap = float(abs(ref - np.stack(draw)[:, [0, 3]]).max())
        assert gap < 1.0e-5
        assert hashes == [fingerprint(s) for s in rows]
    print("scene", name, changed, gap, round(time.monotonic() - started, 2), W.resident(), flush=True)
    return dict(draw=np.stack(draw), moved=changed, match=gap, hashes=hashes)


def calculate():
    net, cfg, meta = N.network(5)
    tags = json.loads((HERE / "door_results.json").read_text())["scenes"]
    header = json.dumps(
        dict(
            checkpoint=meta["model"],
            code=N.sha(Path(__file__)),
            identity=N.sha(HERE / "door_belief.py"),
            kernel=N.sha(W.OUT / "segment.so"),
        ),
        sort_keys=True,
    )
    for name in tags:
        dest = OUT / f"{name}.npz"
        if dest.exists():
            assert str(np.load(dest)["header"]) == header
            continue
        out = one(net, cfg, name)
        with dest.with_suffix(".part").open("wb") as f:
            np.savez(f, **out, header=header)
        dest.with_suffix(".part").replace(dest)
        N.D.shard.cache_clear()
        gc.collect()


def assess():
    tags = json.loads((HERE / "door_results.json").read_text())["scenes"]
    cases = []
    header = set()
    for name in tags:
        with np.load(OUT / f"{name}.npz") as r:
            inp = dict(r)
        with np.load(FOLDER / f"door-{name}.npz") as s:
            source = dict(s)
        header.add(str(inp["header"]))
        q = source["mask"][:, None]
        truth = (source["goal"][1].astype(float) - source["goal"][0]) * q
        sample = inp["draw"].mean(0, dtype=float)
        coefs = ((sample - sample[0]) * truth).sum((1, 2))
        cases.append(
            [np.sum(truth**2), coefs[1], coefs[2], coefs[3], float(inp["match"]), float(inp["moved"])]
        )
    assert len(header) == 1
    z, g, c, y, d, n = np.array(cases).T
    labels = dict(
        geometry=g,
        contents=c,
        joint=y,
        interaction=y - g - c,
        geometry_mean=0.5 * (g + y - c),
        contents_mean=0.5 * (c + y - g),
    )
    assert np.max(abs(labels["geometry_mean"] + labels["contents_mean"] - y)) < 1.0e-6
    out = dict(
        walks=len(z),
        zero=int(sum(n == 0)),
        moved=np.percentile(n, [0, 50, 100]).tolist(),
        match=float(d.max()),
    )
    indexes = np.random.default_rng(42600).integers(len(z), size=(10000, len(z)))
    for kind, v in labels.items():
        score = v.sum() / z.sum()
        per = v / z
        influence = (v.sum() - v) / (z.sum() - z)
        interval = np.percentile(v[indexes].sum(1) / z[indexes].sum(1), [2.5, 97.5])
        out[kind] = dict(
            response=[float(score), *interval.tolist()],
            median=float(np.median(per)),
            positive=int((per > 0).sum()),
            jack=[float(influence.min()), float(influence.max())],
        )
        print(kind, np.round(out[kind]["response"], 5), out[kind]["positive"], flush=True)
    r = json.loads((HERE / "door_results.json").read_text())
    assert abs(r["changed"]["archive"]["response"][0] - out["joint"]["response"][0]) < 1.0e-5
    (HERE / "door_geometry.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    calculate()
    assess()
