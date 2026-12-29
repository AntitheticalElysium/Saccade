"""Paired world comparisons. One row per maze per metric, no independence of frames assumed."""

from pathlib import Path
from functools import lru_cache
from collections import defaultdict
import hashlib, json, sys, os, time
import numpy as np
import physical29 as J

HERE = Path(__file__).parent.resolve()
RUN = HERE / "run"
PANEL = Path.home() / ".cache/saccade_runs/20261223_maze_judge/panel/dev.npz"


def selection(domain):
    if domain == "dev":
        return [(g, j) for g in (2, 3, 4, 5) for j in range(24)]
    assert domain == "stop"
    return [(20, j) for j in range(12)]


def write(name, data, dest=HERE):
    file = dest / (name + ".json")
    temp = file.with_suffix(".part")
    temp.write_text(json.dumps(data, indent=1, allow_nan=False, default=lambda x: x.tolist()) + "\n")
    temp.replace(file)


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@lru_cache(maxsize=1)
def fixed():
    with np.load(PANEL) as z:
        index, label, t, groups = [z[k] for k in ("cell_maze", "cell_label", "cell_t", "mazes")]
    panels = {}
    for num, key in enumerate(groups):
        this = label[index == num].reshape(-1, 81)
        times = t[index == num].reshape(-1, 81)
        keep = sorted(range(len(this)), key=lambda i: -int(np.sum(this[i] == 4)))[:8]
        ix = sorted(keep)
        panels[tuple(key)] = (times[ix, 0], this[ix])
    assert len(panels) == 96 and sum((l == 4).sum() for _, l in panels.values()) == 6928
    return panels


def tally(v):
    return np.array([v.size, v.sum(dtype=float)])


def parse(x, g, j, domain, objects, mode):
    labels, site, key = x["surface"], x["t"], list(x["table"])
    image = x["screen"].astype(float)
    main = "full" if "full" in key else "file"
    assert image.shape == (len(key), 16, 81) and np.isfinite(image).all() and image.min() >= 0
    assert labels.shape == (8, 81)
    assert x["likelihood"].shape == (1001,)
    assert x["eye"].shape == (1001, 2) and x["pose"].shape == (1001, 3)
    if domain == "dev":
        s, c = fixed()[g, j]
        assert np.array_equal(site[:8], s) and np.array_equal(c, labels)
    paid = x["reward"]
    assert np.isfinite(x["likelihood"]).all()
    cols = dict(
        reward=tally(-x["likelihood"][1:]), paid=tally(-x["likelihood"][paid > 0]), steps=tally(paid[1:])
    )

    def one(n, y):
        cols[n + ":ordinary"] = tally(y[8:])
        cols[n + ":whole"] = tally(y[:8])
        if domain == "dev":
            for label, code in (("return", 4), ("recent", 2), ("new", 1), ("middle", 3)):
                cols[n + ":" + label] = tally(y[:8][labels == code])
            for kind, label in ((1, "floor"), (2, "wall"), (3, "object")):
                cols[n + ":" + label] = tally(y[:8][(labels == 4) & (x["kind"] == kind)])

    for k, y in zip(key, image, strict=True):
        one(str(k), y)
        if k == main:
            one("default", y)
    for k, v in zip(x["gauges"], x["pose_errors"], strict=True):
        for i, a in enumerate([5, 16, 32, 64, 128, 256, 512, 768]):
            for j1, word in enumerate(["error", "scale", "within"]):
                cols[f"{k}:{word}{a}"] = tally(np.array(v[i, j1]))
    if domain == "dev":
        for k, v in J.address(g, j, x).items():
            cols[k + ":hit"] = v
        if objects and "field_full" in x.files:
            info = selection_times(g, mode)[j].astype(int)
            for scope, values in J.relation(g, j, x, info).items():
                for k, item in values.items():
                    cols[scope + ":" + k] = item
        for n in x.files:
            if n.startswith("delta_h_"):
                cols[n] = tally(x[n])
    return cols


@lru_cache(maxsize=1)
def selection_times(g, mode):
    import torch

    item = torch.load(
        RUN / f"sensor/evidence-{g}-{mode}-28439.pt", map_location="cpu", weights_only=True, mmap=True
    )
    return item["data"]["selected"].numpy()


def table(domain, name, mode, objects=True):
    root = RUN / f"evaluation-{domain}" / name
    paths = []
    source = None
    rows = defaultdict(list)
    trajectory = hashlib.sha256()
    for g, j in selection(domain):
        p = root / f"{mode}-{g}-{j}.npz"
        with np.load(p) as f:
            header = json.loads(str(f["header"]))
            if source is None:
                source = header
            assert source == header and f["g"] == g and f["j"] == j and header["regime"] == mode
            assert header["asked"] == list(f["table"])
            for k in ["t", "surface", "kind", "reward", "eye", "pose"]:
                trajectory.update(f[k].tobytes())
            cols = parse(f, g, j, domain, objects, mode)
            for k, v in cols.items():
                rows[k].append(v)
        paths.append(digest(p))
    out = {k: np.stack(v) for k, v in rows.items()}
    assert all(x.shape == (len(paths), 2) and np.isfinite(x).all() for x in out.values())
    if domain == "dev":
        assert out["default:return"][:, 0].sum() == 6928
        assert out["file:hit"][:, 0].sum() == 9944
        assert int(out["exact:hit"][:, 1].sum()) == 9939
    return out, dict(source=source, paths=paths, trajectory=trajectory.hexdigest())


@lru_cache(maxsize=6)
def boots(n):
    random = np.random.default_rng(78815)
    return random.multinomial(n, np.full(n, 1 / n), size=16000).astype(float)


def ci(x):
    return np.quantile(x[np.isfinite(x)], [0.025, 0.975]).tolist()


def result(x, y):
    assert np.array_equal(x[:, 0], y[:, 0])
    good = x[:, 0] > 0
    if not good.any():
        return {}
    a, b = x[good, 1], y[good, 1]
    n = x[good, 0]
    rep = boots(len(a))
    r, s, c = (rep @ v for v in (a, b, n))
    data = dict(
        walks=len(a),
        cases=int(n.sum()),
        left=a.sum() / n.sum(),
        right=b.sum() / n.sum(),
        difference=[(a - b).sum() / n.sum(), *ci((r - s) / c)],
        smaller=int((a < b).sum()),
        larger=int((a > b).sum()),
    )
    if min(b.sum(), s.min()) > 0:
        data["relative"] = [a.sum() / b.sum() - 1, *ci(r / s - 1)]
        data["equal"] = (a / n).mean() / (b / n).mean() - 1
        if len(a) > 1 and b.sum() > b.max():
            leave = (a.sum() - a) / (b.sum() - b) - 1
            data["leave"] = [leave.min(), leave.max()]
    return data


def weigh(x):
    return {k: [int(v[:, 0].sum()), v[:, 1].sum() / v[:, 0].sum()] for k, v in x.items() if v[:, 0].sum() > 0}


def comparisons(tab, domain):
    screen = (
        ["return", "recent", "new", "middle", "whole", "ordinary", "wall", "object", "floor"]
        if domain == "dev"
        else ["whole", "ordinary"]
    )
    types = [s.split(":")[0] for s in tab if s.endswith(":whole") and not s.startswith("default")]
    out = {}
    for name in types:
        other = "full" if "full" in types else "file"
        if name == other:
            continue
        for group in [*screen, "hit", "error64", "error256", "error768"]:
            a = other + ":" + group
            b = name + ":" + group
            if a in tab and b in tab:
                out[f"{other}-{name}:{group}"] = result(tab[a], tab[b])
    for scope in ["distinct", "all", "isolated", "identified"]:
        for field in ["full_later", "full_ray_later", "full_bearing_later"]:
            f = scope + ":" + field
            if f in tab:
                out[f] = result(tab[f], tab[f.replace("later", "gone")])
        f = scope + ":full_later"
        if f in tab:
            out[scope + ":file"] = result(tab[f], tab[scope + ":file"])
    return out


def summary(domain, name, mode, objects=True):
    t, src = table(domain, name, mode, objects)
    z = dict(header=src, averages=weigh(t), within=comparisons(t, domain))
    if domain == "dev":
        for x, key in enumerate(("small", "large")):
            use = np.array([(g + j) % 2 == x for g, j in selection(domain)])
            part = {n: v[use] for n, v in t.items()}
            z[key] = dict(averages=weigh(part), within=comparisons(part, domain))
    stem = f"{domain}-{name}-{mode}"
    np.savez(RUN / (stem + ".npz"), **t)
    write(stem, z)
    print(
        stem,
        {
            k: np.round(v[1], 6)
            for k, v in z["averages"].items()
            if k
            in (
                "default:return",
                "default:ordinary",
                "default:whole",
                "weight:return",
                "off:return",
                "file:return",
                "full:hit",
                "file:hit",
                "reward",
                "full:error256",
                "raw:error256",
            )
        },
        flush=True,
    )
    return t, src, z


def report(domain, names, modes):
    out = {}
    for m in modes:
        bundle = [summary(domain, o, m) for o in names]
        assert len(set(k["trajectory"] for t, k, z in bundle)) == 1
        setups = {(k["source"]["batch"], k["source"]["draws"]) for t, k, z in bundle}
        assert len(setups) == 1
        for i, (a, _, _) in enumerate(bundle):
            for j, (b, _, _) in enumerate(bundle):
                if i == j:
                    continue
                row = out[f"{m}/{names[i]}/{names[j]}"] = {}
                for k in [
                    "default:" + n for n in ("return", "ordinary", "recent", "whole", "new", "wall", "object")
                ] + [
                    "reward",
                    "paid",
                    "full:hit",
                    "full:error256",
                    "full:error768",
                    "full:within256",
                    "all:full_later",
                ]:
                    if k in a and k in b:
                        row[k] = result(a[k], b[k])
    if out:
        write("versus-" + domain + "-" + names[0], out)


if __name__ == "__main__":
    report(sys.argv[1], sys.argv[2].split(","), sys.argv[3].split(","))
