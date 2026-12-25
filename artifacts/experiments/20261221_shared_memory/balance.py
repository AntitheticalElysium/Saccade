"""A new paired panel plus minimally changed training worlds. All generation is CPU-only."""

from fresh import R, P, modify, variants, inspect, json, np, import_module
from pathlib import Path
import tempfile, hashlib, zlib, os

source = Path.home() / ".cache/saccade_runs/20261220_law_demand/data"


def location():
    link = R / "run" / "balanced_path"
    if not link.exists():
        link.write_text(tempfile.mkdtemp(dir="/tmp", prefix="saccade-linked-"))
    p = Path(link.read_text().strip())
    assert p.parent == Path("/tmp") and p.name.startswith("saccade-linked-")
    return p


def timetable(grid):
    old = {g: json.loads((source / f"batch{g}.json").read_text()) for g in range(28, 37)}
    rules = {g: [row.copy() for row in book["rules"]] for g, book in old.items()}
    rng = np.random.default_rng(45707)
    changes = []
    for eps in sorted(set(old[28]["eps"])):
        ids = [(g, j) for g, x in old.items() for j, val in enumerate(x["eps"]) if val == eps]
        normal = [(g, j) for g, j in ids if not rules[g][j]]
        varied = [(g, j) for g, j in ids if rules[g][j]]
        rng.shuffle(normal)
        for v in (1, 3, 4, 5):
            change = [(g, j) for g, j in varied if rules[g][j].get("zombie_damage", 2) == v]
            rng.shuffle(change)
            n = int(np.floor(len(change) * sum(not old[g]["rules"][j] for g, j in ids) / len(ids) + 0.5))
            for g, j in change[:n]:
                a, b = normal.pop()
                rules[g][j]["zombie_damage"] = 2
                rules[a][b] = {"zombie_damage": v}
                changes.extend([(g, j), (a, b)])
        assert sorted(rules[g][j].get("zombie_damage", 2) for g, j in ids) == sorted(
            old[g]["rules"][j].get("zombie_damage", 2) for g, j in ids
        )
    for g in old:
        for j, v in enumerate(old[g]["rules"]):
            omit = lambda x: {u: s for u, s in x.items() if u != "zombie_damage"}
            assert omit(rules[g][j]) == omit(v)
    v = inspect.getsource(variants)
    v = modify(v, "24381", "74281")
    env = {"np": np}
    exec(v, env)
    extra = env["variants"](grid)
    return old, rules, changes, extra


def freeze(g, path, lanes):
    file = path / f"rgb{g}.npy"
    meta = np.load(path / f"meta{g}.npz")
    if g >= 28:
        old = np.load(source / f"meta{g}.npz")
        for j in set(range(24)) - set(lanes):
            for f in ["reward", "act", "first", "life", "done", "length"]:
                assert np.array_equal(meta[f][j], old[f][j]), (f, g, j)
    mmap = np.load(file, mmap_mode="r")
    dest = path / f"packed{g}"
    dest.mkdir(exist_ok=True)
    for j in lanes:
        buf = mmap[j].tobytes()
        compressed = zlib.compress(buf, level=2)
        assert zlib.decompress(compressed) == buf
        (dest / f"{j}.bin").write_bytes(compressed)
    del mmap
    assert path == location() and file.parent == path and not file.is_symlink()
    file.unlink()
    (dest / "ready").write_text("ok")


def batch(c, keys, rules, steps, seed, lanes):
    path = location()
    src = inspect.getsource(c.main)
    src = modify(src, "range(9)", "groups")
    src = modify(src, "21826010 + g", seed)
    src = modify(src, "seen.update(hashes)", "pass")
    src = modify(src, 'seen.update(json.loads(path.read_text())["hashes"])', "pass")
    src = modify(src, "(np.arange(N) + g) % 2", "np.asarray([bool(x) for x in table[g]],int)")
    src = (
        src[: src.index("        gen = np.random.default_rng")]
        + "        rules=table[g]\n"
        + src[src.index("        params = L.stack(rules)") :]
    )
    src += "\n        freeze(g, RUN, lanes[g])\n"
    for g in keys:
        if (path / f"batch{g}.json").exists() and not (path / f"packed{g}/ready").exists():
            freeze(g, path, lanes[g])
    env = dict(c.__dict__, RUN=path, table=rules, groups=keys, T=steps, freeze=freeze, lanes=lanes)
    exec(compile(src, "<balanced generation>", "exec"), env)
    env["main"](False)


def main():
    c = import_module("artifacts.experiments.20261218_phase2.collect")
    old, rules, changes, extra = timetable(c.old.R.GRID)
    lanes = {g: sorted(j for a, j in changes if a == g) for g in old}
    print("changed", len(changes), lanes, flush=True)
    batch(c, range(4), extra, 2000, "82162222", {g: list(range(24)) for g in range(4)})
    out = location()
    new = [json.loads((out / f"batch{i}.json").read_text()) for i in range(4)]
    assert all(v["hashes"] == new[0]["hashes"] for v in new) and len(set(new[0]["hashes"])) == 24
    for name in ("20261218_request_context", "20261220_law_demand"):
        for q in (source.parent.parent / name / "data").glob("batch*.json"):
            assert not set(new[0]["hashes"]) & set(json.load(open(q))["hashes"])
    assert not set(new[0]["hashes"]) & set(json.load(open(R / "fresh_manifest.json"))[0]["hashes"])
    batch(c, sorted(old), rules, 5000, "21826010 + g", lanes)
    for g in old:
        assert json.loads((out / f"batch{g}.json").read_text())["hashes"] == old[g]["hashes"]
    (R / "balanced_manifest.json").write_text(
        json.dumps(dict(lanes=lanes, test=new, train=rules), indent=1) + "\n"
    )
    print("all maps verified", flush=True)


if __name__ == "__main__":
    main()
