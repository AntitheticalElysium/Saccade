"""Effect of withholding only newly observed bridge evidence on a relationship between two hidden, fixed reports."""

from pathlib import Path
import sys, json
import numpy as np
from score29 import HERE, RUN, result, write, digest
import physical29 as J


def dot(x, y):
    return np.einsum("nij,nj->ni", x, y)


def marked(start, end, removed, i):
    return ((start <= i) & (i < end))[:, None] & ~removed[:, i]


def branches(h, k, w, z, g, cut, q, dirs, removed):
    # Input H is in the base clock. Coefficients have already been weighted by w at output.
    a = h[cut].copy()
    for i in range(min(cut), max(q)):
        include = marked(cut, q, removed, i)
        rem = z[i].T[None] - (a @ k[i].T) * g[i][None, None]
        a += (rem * include[:, None]) @ (k[i] * (w * w))
    direct = dot(a, dirs)

    # Reassociate the same affine map onto the final query vector in reverse order.
    back = dirs.copy()
    vec = np.zeros((len(q), 2))
    for i in range(max(q) - 1, min(cut) - 1, -1):
        gates = marked(cut, q, removed, i)
        u = ((back * w**2) @ k[i].T) * gates
        vec += u @ z[i]
        back -= (u * g[i]) @ k[i]
    reverse = vec + dot(h[cut], back)
    return direct, reverse


def verify():
    gen = np.random.default_rng(96)
    n, d = 118, 24
    y = gen.normal(size=(n, d)) * 0.1
    old = (gen.random((n, 2)) * np.arange(n)[:, None]).astype(int)
    diff = y[old] - y[:, None]
    w = gen.uniform(0.1, 1.6, d)
    z = gen.normal(size=(n, 2, 2)) * 0.02
    g = gen.uniform(0.01, 0.42, (n, 2))
    out = [np.zeros((2, d))]
    for i in range(n - 1):
        prior = out[-1]
        out.append(prior + (z[i] - g[i, :, None] * (diff[i] @ prior.T)).T @ (diff[i] * w**2))
    h = np.stack(out)
    q = gen.integers(60, n, 20)
    cut = gen.integers(22, 44, 20)
    v = gen.normal(size=(20, d))
    none = np.zeros((20, n, 2), bool)
    errors = []
    for mask in (none, ~none, gen.random(none.shape) < 0.3):
        a, b = branches(h, diff, w, z, g, cut, q, v, mask)
        errors.append(np.max(abs(a - b)))
        if not mask.any():
            errors.append(np.max(abs(a - dot(h[q], v))))
        if mask.all():
            errors.append(np.max(abs(a - dot(h[cut], v))))
    assert max(errors) < 1.0e-11
    print(errors, flush=True)
    write("revision_check", dict(source=digest(Path(__file__)), gaps=errors))


def episode(j, group, d, stationary, x):
    # d holds only the locked masks. x holds the unchanged original one-step proposals for this walk.
    case = d["case"]
    if not len(case):
        return {}, 0, 0
    q, ids, s, c, cut, real, *_ = J.items(group, j)
    q, ids, s, c, cut, real = (u[case] for u in (q, ids, s, c, cut, real))
    p, h, z, g = (x[k].astype(float) for k in ("pose", "field", "proposal", "strength"))
    calendar, w = stationary
    k = calendar[x["selected"]] - calendar[:, None]
    axes = J.dates[s[:, 0]] - J.dates[s[:, 1]]
    truth, depth = J.raw(group)
    rays = J.RAYS[c] * depth[j, s, c, None]

    def vector(path):
        xy = J.turn(path[s, 2], rays[..., :2]) + path[s, :2]
        return xy[:, 0] - xy[:, 1]

    fixed = vector(p)
    actual = J.norm(vector(truth[j]))
    base = dot(h[q], axes)
    first = d["target"].any(-1).argmax(-1)
    assert np.all((first >= cut) & (first < q))
    zeros = np.zeros_like(d["target"])
    assert not np.logical_and(d["target"], d["other"]).any()
    masks = np.concatenate([zeros, d["target"], d["other"]])
    a, b = branches(h, k, w, z, g, np.tile(cut, 3), np.tile(q, 3), np.tile(axes, (3, 1)), masks)
    diff = np.max(abs(a - b))
    kept, off, other = np.split(a, 3)
    aligned = np.max(abs(kept - base))
    assert diff < 1.0e-8 and aligned < 0.0001, (diff, aligned)
    # Preserve the exact floating-point history as the common baseline.
    shift = dict(
        file=np.zeros_like(fixed),
        gone=dot(h[cut], axes),
        before=dot(h[first], axes),
        after=dot(h[first + 1], axes),
        full=base,
        removed=base + (off - kept),
        control=base + (other - kept),
    )
    items = {}
    for target, length in (("objects", real), ("rays", actual)):
        for option, delta in shift.items():
            items[target + "_" + option] = np.abs(J.norm(fixed + delta) - length)
    return items, diff, aligned


def report(tag, panel):
    mode = panel.split("_")[1]
    source = json.loads((HERE / "separation_selection.json").read_text())
    assert (
        digest(HERE / "spans29.py") == source["script"]
        and digest(HERE / "physical29.py") == source["physical"]
    )
    sample = source["samples"][panel]
    path = RUN / "revisions" / tag / panel
    version = set()
    peak = np.zeros(4)
    rows = []
    for j in range(0, 96, 2):
        with np.load(path / f"{j}.npz") as a:
            special = json.loads(str(a["sig"]))
            assert special["source"] == digest(HERE / "revision_tape.py") and special["panel"] == panel
            checks = special.pop("items")
            version.add(json.dumps(special, sort_keys=True))
            stationary = a["clock"].astype(float), a["weight"].astype(float)
            fields = [k for k in ("pose", "field", "proposal", "strength", "selected")]
            raw = {k: a[k] for k in fields}
            for i, (group, slot) in enumerate(a["rows"]):
                name = f"{group}-{slot}-{mode}.npz"
                fp = RUN / "linked_inputs" / name
                assert checks[name] == sample["files"][name] == digest(fp)
                with np.load(fp) as z:
                    d = dict(z)
                values, error, gap = episode(
                    slot, group, d, stationary, {k: v[i] for k, v in raw.items()}
                )
                peak = np.maximum(peak, np.array([error, gap, float(a["agreement"]), float(a["exact"])]))
                rows.append((d, values))
    assert len(version) == 1 and len(rows) == 96
    info = dict(source=json.loads(version.pop()), max_gap=peak, score=digest(Path(__file__)))
    for group in ("all", "strict", "seen", "has_control"):
        used = [np.ones(len(d["case"]), bool) if group == "all" else d[group] for d, _ in rows]

        def tab(name):
            def one(mask, v):
                return [int(mask.sum()), float(v[name][mask].sum())] if mask.any() else [0, 0.0]

            return np.array([one(mask, v) for mask, (_, v) in zip(used, rows)])

        out = info[group] = {}
        for target in ("objects", "rays"):
            m = {
                k: tab(target + "_" + k)
                for k in ("file", "gone", "before", "after", "full", "removed", "control")
            }
            choices = [("full", "gone"), ("full", "file"), ("full", "removed"), ("after", "before")]
            if group == "has_control":
                choices.extend([("full", "control"), ("control", "removed")])
            out[target] = {a + "_" + b: result(m[a], m[b]) for a, b in choices}
    assert info["all"]["objects"]["full_gone"]["cases"] == sample["counts"][0]
    print(tag, panel, peak, flush=True)
    for kind in ("objects", "rays"):
        print(
            kind,
            [
                (k, np.round(100 * np.asarray(r["difference"]), 3))
                for k, r in info["has_control"][kind].items()
            ],
            flush=True,
        )
    write("revised_" + tag + "_" + panel, info)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        verify()
    else:
        for panel in sys.argv[2].split(","):
            report(sys.argv[1], panel)
