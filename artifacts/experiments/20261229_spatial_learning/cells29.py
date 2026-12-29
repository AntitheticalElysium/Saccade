"""Intersections of the optical and surface-placement tests. The selection procedure is independent of training."""

from pathlib import Path
import sys, json
import numpy as np
import physical29 as J
import score29 as S


def rot(angle):
    x, y = np.cos(angle), np.sin(angle)
    return np.stack([x, -y, y, x], 1).reshape(len(angle), 2, 2)


def matmul(a, b):
    return (a @ b[..., None])[..., 0]


def project(path, xyz, s, t, shift, cells):
    # Independent camera projection. Use the sensor's recorded ray range, including its vertical component.
    cm = matmul(rot(path[s, 2]), xyz[:, :2]) + path[s, :2] - path[t, :2] + shift
    a = np.column_stack((matmul(rot(-path[t, 2]), cm), xyz[:, 2]))
    c, r, f = J.C, J.S, J.F
    K = np.array([[32 * c, -f, -32 * r], [32 * c - f * r, 0, -32 * r - f * c], [7 * c, 0, -7 * r]])
    px = a @ K.T
    hit = px[:, 2] > 0.35
    with np.errstate(divide="ignore", invalid="ignore"):
        dest = np.floor(px[:, :2] / px[:, 2:])
    return hit & (dest[:, 0] == cells % 9) & (dest[:, 1] == cells // 9)


def gather(key, mode, g, j):
    a, b = S.fixed()[g, j]
    x = J.rays()
    s, cell, t, goal = x[(x[:, 0] == g) & (x[:, 1] == j), 2:].T
    pick = {(stamp, i): k for k, (stamp, i) in enumerate(zip(t, goal))}
    assert len(pick) == len(t)
    frames, dest = np.where(b == 4)
    selected = np.array([pick.get((a[ti], di), -1) for ti, di in zip(frames, dest)], dtype=int)
    valid = selected >= 0
    row = selected[valid]
    stamps = a[frames[valid]]
    assert np.array_equal(t[row], stamps)
    assert np.array_equal(goal[row], dest[valid])
    with np.load(S.RUN / "evaluation-dev" / key / f"{mode}-{g}-{j}.npz") as obs:
        assert np.array_equal(obs["t"][:8], a) and np.array_equal(obs["surface"], b)
        path = obs["pose"].astype(float)
        h = obs["field_full"].astype(float)
        maps = {
            name: field[frames, dest].astype(float) for name, field in zip(obs["table"], obs["screen"])
        }
        digest = json.loads(str(obs["header"]))["checkpoint"]
    true, r = J.raw(g)
    xyz = J.RAYS[cell] * r[j, s, cell, None]
    shift = matmul(h[t], J.dates[s] - J.dates[t])
    exact = project(true[j], xyz, s, t, 0, goal)
    orig = project(path, xyz, s, t, 0, goal)
    change = project(path, xyz, s, t, shift, goal)
    with np.load(S.RUN / "prior" / f"{g}-{j}-{mode}.npz") as old:
        assert np.array_equal(old["times"][:8], a) and np.array_equal(old["pose"], path)
        y = old["d"][frames[valid], s[row]].astype(float)
    linked = project(path, xyz[row], s[row], t[row], y, goal[row])
    xy = dict(file=orig, full=change, exact=exact)
    counts = {k: np.array([len(s), int(v.sum())]) for k, v in xy.items()}
    labels = {k: np.zeros(len(valid), bool) for k in (*xy, "earlier")}
    for k, v in xy.items():
        labels[k][valid] = v[row]
    labels["earlier"][valid] = linked
    return maps, counts, labels, valid, digest


def summarize(key, mode):
    records = []
    table = []
    receipts = set()
    for g in range(2, 6):
        for j in range(24):
            forecasts, count, flags, valid, sha = gather(key, mode, g, j)
            group = dict(
                all=valid,
                absent=~valid,
                rescued=valid & (~flags["file"]) & flags["full"],
                lost=valid & flags["file"] & (~flags["full"]),
                retained=valid & flags["file"] & flags["full"],
                missed=valid & (~flags["file"]) & (~flags["full"]),
                right_initial=valid & flags["file"],
                wrong_initial=valid & (~flags["file"]),
            )
            assert np.array_equal(
                sum(v for k, v in group.items() if k in ("rescued", "lost", "retained", "missed")), valid
            )
            receipts.add(sha)
            results = {}
            for k, active in group.items():
                results[k] = {
                    n: np.array([int(active.sum()), arr[active].sum()])
                    for n, arr in forecasts.items()
                    if n in ("full", "weight", "file", "move", "off", "earlier")
                }
                for n, hit in flags.items():
                    results[k][n + "_hit"] = np.array([int(active.sum()), hit[active].sum()])
            records.append(results)
            table.append(count)
    assert len(receipts) == 1
    physical = S.RUN / f"dev-{key}-{mode}.npz"
    with np.load(physical) as baseline:
        for name in table[0]:
            assert np.array_equal(baseline[name + ":hit"], np.stack([r[name] for r in table]))
        n = baseline["full:return"][:, 0].sum()
        for name in ("full", "weight", "file"):
            assert np.allclose(
                baseline[name + ":return"],
                np.stack([v["all"][name] + v["absent"][name] for v in records]),
                rtol=1.0e-6,
                atol=1.0e-9,
            )
        denom = baseline["weight:return"][:, 1].sum()
    out = dict(saved=receipts.pop(), source=S.digest(Path(__file__)), receipt=S.digest(physical))
    for group in records[0]:
        values = {k: np.stack([x[group][k] for x in records]) for k in records[0][group]}
        moves = S.result(values["full"], values["weight"])
        if not moves:
            out[group] = dict(cases=0)
            continue
        full = S.weigh(values)
        # Absolute contribution to the overall change, in points of total mean loss.
        attribution = (values["full"][:, 1] - values["weight"][:, 1]).sum() / denom
        out[group] = dict(
            cases=moves["cases"],
            affected=moves,
            contribution=attribution,
            means=full,
            bare=S.result(values["move"], values["file"]) if "move" in values else None,
            versus_previous=S.result(values["full"], values["earlier"]),
            projected=S.result(values["full_hit"], values["earlier_hit"]),
        )
    assert out["all"]["cases"] == 5921 and out["absent"]["cases"] == 1007 and n == 6928
    print(
        key,
        mode,
        [
            (
                k,
                out[k]["cases"],
                round(100 * out[k].get("affected", {}).get("relative", [0])[0], 2),
                round(100 * out[k].get("contribution", 0), 2),
            )
            for k in ("all", "absent", "lost", "rescued", "retained", "missed")
        ],
        flush=True,
    )
    return out


if __name__ == "__main__":
    for who in sys.argv[1:]:
        S.write("destinations_" + who, {m: summarize(who, m) for m in ("poor", "good", "clean")})
