"""Offline observations and a physically separate scoring sheet for the independent walks."""

import sys, time, json, hashlib, gc
from pathlib import Path
from scipy.spatial import cKDTree
from base29 import SP, D, TR, GPU, torch, np, sha, HERE, RUN, save
import fresh_data as X
import observation29 as O
import physical29 as J
import optics, data_view

assert not GPU


def align(x, p):
    delta = J.turn(-p[:, 2], x[:, :2] - p[:, :2])
    forward, left = delta.T
    depth = J.C * forward - J.S * x[:, 2]
    y = J.S * forward + J.C * x[:, 2]
    k = J.F / depth.clip(0.05)
    return np.floor((32 - k * left) / 7), np.floor((32 - k * y) / 7), depth


def physical(g, j, item):
    # Use the complete set of original ray-visibility questions, not just the 8 chosen frames.
    t, labels, _ = X.sites(g, j, True)
    a, c = np.where(labels == 4)
    when = t[a]
    geo = item["geometry"].float()
    d = SP.point(geo)
    angle = torch.atan2(geo[0, 9], geo[0, 8])
    initial = torch.cat([SP.eye(geo)[0, :2], angle[None]])
    p = optics.integrate(SP.motion(geo).double(), initial.double()).float()
    assert (p[:, :2] - SP.eye(geo)[:, :2]).abs().max() < 0.0005
    x = d[..., :3].numpy().copy()
    x[..., 2] -= x[0, 0, 2] - optics.rays(9, "cpu")[2, 0, 0].item() * d[0, 0, 3].item()
    old = x.reshape(-1, 3)
    hits = cKDTree(old).query_ball_point(x[when, c], r=0.25)
    if len(hits) == 0:
        return np.empty((0, 4), int)
    indexes = np.repeat(np.arange(len(when)), np.array(list(map(len, hits))))
    source = np.concatenate(hits).astype(int)
    u, v, r = align(old[source], p[when[indexes]].numpy())
    ok = (
        (when[indexes] - source // 81 >= 65)
        & (r > 0.05)
        & (u == c[indexes] % 9)
        & (v == c[indexes] // 9)
        & (d[..., 3].flatten().numpy()[source] < 25)
    )
    k, src = indexes[ok], source[ok]
    order = np.lexsort([src, k])
    use = order[np.r_[k[order][1:] != k[order][:-1], True]] if len(k) else order
    k, src = k[use], src[use]
    return np.stack([src // 81, src % 81, when[k], c[k]], 1)


def prep(g):
    test = g == 2
    todo = [0] if test else range(24)
    modes = ("poor",) if test else X.MODES
    seed = 28439 if test else X.DRIFT
    started = time.monotonic()
    records = []
    rays = []
    frames = []
    for j in todo:
        src = X.stamp(g, j)
        _, raw, cell, receipt = X.material(g, j)
        assert sha(raw) == src["raw"] and sha(cell) == src["cells"]
        item = X.episode(g, j)
        with np.load(raw) as r:
            layout = hashlib.sha256(r[f"{j}_layout"].tobytes()).hexdigest()
        geo = item["geometry"]
        mm = SP.motion(geo)
        loc = SP.point(geo)[..., 3]
        rgb = data_view.retina(item["observations"][..., :3].contiguous()).byte()
        coarse = (
            rgb.unfold(2, 3, 3)
            .unfold(3, 3, 3)
            .float()
            .mean((-2, -1))
            .round()
            .byte()
            .reshape(1001, 3, 81)
            .transpose(1, 2)
        )
        service = dict(rgb=coarse.numpy(), motion=mm.numpy(), correct=loc.numpy())
        records.append((service, item["actions_taken"]))
        address = physical(g, j, item)
        t, label, _ = X.sites(g, j)
        rays.append(np.column_stack([np.full(len(address), j), address]))
        frames.append(
            dict(
                g=g,
                j=j,
                size=item["size"],
                id=src["seed"],
                raw=src["raw"],
                grade=src["cells"],
                layout=layout,
                selected=int((label == 4).sum()),
                returns=src["label_count"],
                physical=len(address),
            )
        )
        if test:
            old = X.LEGACY(g, j)
            rebuilt = X.record(g, j)
            assert all(torch.equal(old[k], rebuilt[k]) for k in old)
            assert all(np.array_equal(a, b) for a, b in zip(X.QUESTIONS(g, j), X.sites(g, j)))
            ref = J.rays()
            keep = ref[(ref[:, 0] == g) & (ref[:, 1] == j), 2:]
            assert np.array_equal(keep, address), (len(keep), len(address), keep[:2], address[:2])
            print("Old data check", frames[-1], flush=True)
    data = X.ROOT / f"physical-{g}.npz"
    with data.with_suffix(".part").open("wb") as f:
        np.savez(f, address=np.concatenate(rays), depth=np.stack([x["correct"] for x, y in records]))
    data.with_suffix(".part").replace(data)
    inputs = {}
    for mode in modes:
        columns = [O.build(item, g, j, mode, seed) for j, item in enumerate(records)]
        values = {k: torch.stack([z[k] for z in columns]) for k in columns[0]}
        path = X.path(g, mode)
        with path.with_suffix(".tmp").open("wb") as f:
            torch.save(
                dict(rows=values, source=O.settings(), inputs=sha(X.__file__), g=g, mode=mode, seed=seed),
                f,
            )
        path.with_suffix(".tmp").replace(path)
        inputs[mode] = sha(path)
        if test:
            check = X.read(g, mode, seed)
            actual = X.SOURCE(g, mode, seed)
            assert all(torch.equal(actual[k], check[k]) for k in check)
            batch = [(2, u, mode, seed) for u in [0, 2]]
            one = X.C.block(batch)
            with X.use():
                two = X.C.block(batch)
            assert torch.equal(one[2], two[2])
            assert all(torch.equal(a[k], b[k]) for a, b in zip(one[:2], two[:2]) for k in a)
        print("geometry", g, mode, round(time.monotonic() - started, 1), flush=True)
    note = dict(
        inputs=inputs, addresses=sha(data), worlds=frames, source=sha(__file__), raw=sha(X.__file__)
    )
    save(f"physical-{g}", note, X.ROOT)
    if test:
        save("fresh_check", note)
    X.episode.cache_clear()
    gc.collect()


def finish():
    allx = []
    signatures = {}
    for g in X.GROUPS:
        rec = X.ROOT / f"physical-{g}.json"
        doc = json.loads(rec.read_text())
        assert doc["source"] == sha(__file__) and doc["raw"] == sha(X.__file__)
        signatures[g] = sha(rec)
        allx.extend(doc["worlds"])
    assert [v["id"] for v in allx] == X.expected()
    assert len(allx) == 192 and len(set(v["raw"] for v in allx)) == len(allx)
    counts = {n: sum(v["size"] == n for v in allx) for n in (9, 15)}
    assert counts == {9: 96, 15: 96}
    historical = set()
    raw = Path.home() / ".cache/saccade_runs/20261223_maze_judge/raw"
    for g in (*range(6), *range(10, 142)):
        with np.load(raw / f"raw-{g:05d}.npz") as f:
            for j in range(24):
                historical.add(hashlib.sha256(f[f"{j}_layout"].tobytes()).hexdigest())
    report = dict(
        sizes=counts,
        steps=len(allx) * 1000,
        previous_layouts=len(historical),
        repeated_old=sum(v["layout"] in historical for v in allx),
        unique_layouts=len(set(v["layout"] for v in allx)),
        selected=sum(v["selected"] for v in allx),
        eligible=sum(v["physical"] for v in allx),
        reviews=signatures,
        episodes=allx,
    )
    print({k: v for k, v in report.items() if k not in ("reviews", "episodes")})
    save("fresh_census", report)


if __name__ == "__main__":
    for group in sys.argv[1:]:
        if group == "finish":
            finish()
        else:
            prep(int(group))
