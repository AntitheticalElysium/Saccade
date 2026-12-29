"""Confirmatory paired analysis. Recompute camera geometry from the independently supplied scene and the saved field."""

import json, sys
from pathlib import Path
import numpy as np
from base29 import GPU, RUN, HERE, sha, save
import fresh_data as X
import fresh_eval as B
import physical29 as J
import cells29 as D
from score29 import result
from factor29 import average_ci

assert not GPU


def addresses(p, depth, rays, field):
    count = np.zeros((len(depth), 2))
    for j in range(len(depth)):
        lens = p[j].astype(float)
        s, k, t, cell = rays[rays[:, 0] == j, 1:].T
        after = J.dates[s] - J.dates[t]
        x = 0 if field is None else D.matmul(field[j, t].astype(float), after)
        pts = depth[j, s, k, None] * J.RAYS[k]
        ok = D.project(lens, pts, s, t, x, cell)
        count[j] = len(ok), int(ok.sum())
    return count


def read(name, mode, g):
    source = RUN / "independent" / name / f"{g}-{mode}.npz"
    with np.load(source) as z:
        tag = json.loads(str(z["metadata"]))
        head = tag["base"]
        assert (
            head["agent"] == name and head["group"] == g and head["sensor"] == mode and head["draws"] == 4
        )
        assert head["source"] == B.receipt()
        assert tag["inputs"] == sha(X.ROOT / f"physical-{g}.json") and tag["variants"] == B.conditions(
            name
        )
        for j in range(24):
            t, v, _ = X.sites(g, j)
            assert np.array_equal(z["t"][j], t) and np.array_equal(z["surface"][j], v)
        return dict(z), dict(hash=sha(source), model=head["model"])


def table(x, depth, eligible, known):
    z = x["screen"].astype(float)

    def score(q, mask):
        return np.stack([mask.sum((1, 2)), (q * mask).sum((1, 2))], 1)

    labels = x["surface"]
    names = json.loads(str(x["metadata"]))["variants"]
    out = {}
    for i, tag in enumerate(names):
        hits = z[:, i]
        for name, k in (("return", 4), ("recent", 2)):
            out[tag + ":" + name] = score(hits[:, :8], labels == k)
        out[tag + ":ordinary"] = score(hits[:, 8:], np.ones_like(labels, dtype=bool))
    ll = x["likelihood"][:, 1:].astype(float)
    out["reward"] = np.stack([np.full(len(ll), 1000), -ll.sum(1)], 1)
    out["ceiling"] = addresses(known, depth, eligible, None)
    out["raw"] = addresses(x["pose"], depth, eligible, None)
    out["read"] = addresses(x["pose"], depth, eligible, x.get("field_full"))
    return out


def gather(requested, mode):
    census = json.loads((HERE / "fresh_census.json").read_text())
    banks = {k: [] for k in requested}
    versions = {k: [] for k in requested}
    for g in X.GROUPS:
        with np.load(X.ROOT / f"physical-{g}.npz") as f:
            depth, rays = f["depth"], f["address"]
        correct = X.read(g, "clean", X.DRIFT)["pose"].numpy()
        donor = {}
        for name in requested:
            data, meta = read(name, mode, g)
            if name == B.WORLD:
                donor = {k: data[k] for k in ("surface", "eye", "t", "pose", "reward", "likelihood")}
                if mode == "clean":
                    assert np.array_equal(donor["pose"], correct)
            else:
                for k, v in donor.items():
                    if k == "likelihood" and name.startswith("study-"):
                        continue
                    assert np.array_equal(data[k], v), (name, g, k)
            banks[name].append(table(data, depth, rays, correct))
            versions[name].append(meta)
    merged = {}
    for name, a in banks.items():
        assert len(set(v["model"] for v in versions[name])) == 1
        merged[name] = cols = {k: np.concatenate([x[k] for x in a]) for k in a[0]}
        assert all(w.shape == (192, 2) and np.isfinite(w).all() for w in cols.values())
        assert cols["file:return"][:, 0].sum() == census["selected"]
        assert cols["read"][:, 0].sum() == census["eligible"]
        np.savez(RUN / f"replication-{name}-{mode}.npz", **cols)
    return merged, versions


def pair(x, y, first="full", second="full"):
    return {
        k: result(x[f"{first}:{k}"], y[f"{second}:{k}"]) for k in ("return", "ordinary", "recent")
    } | {"reward": result(x["reward"], y["reward"]), "placement": result(x["read"], y["read"])}


def report(mode, agents, tag):
    rows, versions = gather(agents, mode)
    baseline = rows[B.WORLD]
    out = dict(
        source=sha(__file__),
        weights=versions,
        ceiling=average_ci(baseline["ceiling"]),
        raw=average_ci(baseline["raw"]),
    )
    for name in agents[1:]:
        x = rows[name]
        q = out[name] = dict(parent=pair(x, baseline, second="file"))
        for label in ("weight", "file", "off"):
            q[label] = result(x["full:return"], x[label + ":return"])
        q["smaller"] = {}
        for size, op in (("9", 0), ("15", 1)):
            ix = np.array([(g + j) % 2 == op for g in X.GROUPS for j in range(24)])
            q["smaller"][size] = result(x["full:return"][ix], baseline["file:return"][ix])
        if name.startswith("historical-") and name.replace("historical", "silent") in rows:
            q["vs_short"] = pair(x, rows[name.replace("historical", "silent")])
        if name == "study-joint":
            for k in ("local", "direct"):
                if "study-" + k in rows:
                    q["vs_" + k] = pair(x, rows["study-" + k])
        print(mode, name, np.round(100 * np.asarray(q["parent"]["return"]["relative"]), 2), flush=True)
    save("replicated_" + tag + "_" + mode, out)
    return out


def decide(out, k):
    p = out["poor"][k]
    clean = out["clean"][k]["parent"]["return"]["relative"]
    other = {
        f"{m}-{n}": out[m][k]["parent"][n]["relative"][2]
        for m in X.MODES[:3]
        for n in ("ordinary", "recent", "reward")
    }
    delta = p["parent"]["placement"]["difference"][1] > 0
    real = all(p[q]["relative"][2] < 0 for q in ("weight", "off"))
    keep = clean[2] <= 0.05 and max(other.values()) <= 0.05
    return dict(
        protected=keep,
        location=delta,
        forecast=real,
        passed=keep and delta and real,
        clean=clean,
        other=other,
    )


def summary():
    standard = {}
    for mode in X.MODES[:3]:
        standard[mode] = report(mode, B.FITS, "standard")
    resultset = {k: decide(standard, k) for k in B.FITS[1:]}
    resultset["primary"] = all(resultset[k]["passed"] for k in B.CANDIDATE)
    for mode in X.MODES[3:]:
        report(mode, (B.WORLD, *B.CANDIDATE), "additional")
    save("replication_check", resultset)
    print("agreement of both pre-specified observers", resultset["primary"])


def verify():
    with np.load(X.ROOT / "physical-2.npz") as f:
        depth, rays = f["depth"], f["address"]
    x = X.read(2, "poor", 28439)["pose"].numpy()
    folder = RUN / "evaluation-dev/study-joint"
    with np.load(folder / "poor-2-0.npz") as q:
        old = J.address(2, 0, q)
        a = addresses(x, depth, rays, None)
        b = addresses(x, depth, rays, q["field_full"][None])
    assert np.array_equal(old["file"], a[0]) and np.array_equal(old["full"], b[0])
    save("fresh_address_check", dict(raw=a, placed=b, source=sha(__file__)))
    print(a, b, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        verify()
    else:
        summary()
