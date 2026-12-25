"""Independent decoding and paired comparison of the original 5b210197 outputs, using the original fit split."""

from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
SRC = ROOT.parent / "20261218_memory_in_belief"
HISTORY = ROOT.parent / "20261218_request_audit"
DATA = Path.home() / ".cache/saccade_runs/20261218_request_context/data"
WORLDS = range(216, 312)
NATIVE = {"drink": 1, "plant": 4, "cow": 6}


def save(name, z):
    (ROOT / (name + ".json")).write_text(
        json.dumps(z, allow_nan=False, indent=1, default=lambda a: a.tolist()) + "\n"
    )


class Boot:
    def __init__(self, world):
        self.world = np.asarray(world)
        self.keys, self.labels = np.unique(world, return_inverse=True)
        n = len(self.keys)
        self.weights = np.random.default_rng(122019).multinomial(n, np.full(n, 1 / n), 10000)

    def estimate(self, num, den=None):
        n = len(self.keys)
        if den is None:
            den = np.ones(len(self.world))
        nt = np.bincount(self.labels, weights=den, minlength=n)
        a = np.bincount(self.labels, weights=num, minlength=n)
        keep = self.weights @ nt > 0
        vals = (self.weights @ a)[keep] / (self.weights @ nt)[keep]
        return dict(
            mean=a.sum() / nt.sum(), ci=np.quantile(vals, [0.025, 0.975]), n=nt.sum(), worlds=(nt > 0).sum()
        )


def decode():
    dec = {}
    for k, key in ((64, "food"), (65, "raw")):
        v = []
        label = []
        for g in range(4):
            lab = np.load(HISTORY / "run" / f"logged{g}.npz")
            tt = lab["time"][:, ::5]
            p = np.load(DATA / f"{g}_p.npy", mmap_mode="r")
            v.append(p[np.arange(24)[:, None], tt, k].reshape(-1, 16))
            label.extend(lab[key][:, ::5].ravel())
        dec[k] = cKDTree(np.concatenate(v).astype(float)), np.asarray(label)
    return dec


def digit(dec, slot, obs):
    out = np.zeros(obs.shape[:-1], int)
    for k, (tree, label) in dec.items():
        rows = slot == k
        if rows.any():
            out[rows] = label[tree.query(obs[rows].reshape(-1, 16))[1]].reshape(out[rows].shape)
    return out


def load():
    files = [dict(np.load(SRC / "run" / f"test_{w}.npz")) for w in WORLDS]

    def gather(prefix):
        use = [f for f in files if prefix + "arms" in f]
        names = use[0][prefix + "arms"]
        assert all(np.array_equal(f[prefix + "arms"], names) for f in use)
        data = {
            k[2:]: np.concatenate([f[k] for f in use], axis=int(k == "c_counter"))
            for k in use[0]
            if k.startswith(prefix) and k not in {prefix + "arms", "c_skipped_early"}
        }
        data["arms"] = names.tolist()
        if prefix == "c_":
            data["world"] = np.concatenate(
                [np.full(len(f["c_t"]), i) for i, f in zip(WORLDS, files) if "c_t" in f]
            )
            assert sum(f["c_skipped_early"] for f in files) == 0
        return data

    return gather("p_"), gather("c_")


def counters(c):
    out = {}
    before = c["before"]
    after = c["after"]
    tag = c["tag"]
    slot = c["slot"]
    default = np.minimum(9, before + np.array([NATIVE[g] for g in tag]))
    conflict = after != default
    take = np.arange(len(slot))
    z = c["counter"].transpose(1, 2, 0, 3, 4)[take, :, :, slot - 64]
    target = c["truth"][take, slot - 64]
    assert z.shape == (752, len(c["arms"]), 4, 16)
    dec = decode()
    p = digit(dec, slot, z)
    assert np.array_equal(digit(dec, slot, target), after)
    assert (after > before).all()
    cdata = {k: c[k] for k in ["world", "t", "source", "slot", "tag", "before", "after", "law", "arms"]}
    np.savez_compressed(
        ROOT / "counters.npz",
        **cdata,
        guess=p,
        native=default,
        error=((target[:, None, None] - z) ** 2).mean(-1),
    )

    def idx(a):
        return c["arms"].index(a)

    on = idx("world_on")
    ref = json.loads((SRC / "results.json").read_text())
    metrics = {
        "right": p == after[:, None, None],
        "default": p == default[:, None, None],
        "unchanged": p == before[:, None, None],
        "wrong_direction": p < before[:, None, None],
        "mse": np.square(z - target[:, None, None]).mean(-1),
        "different": p != p[:, on, None],
        "abs_err": np.abs(p - after[:, None, None]),
    }
    rows = {"all": np.ones(len(slot), bool), "conflict": conflict, "aligned": ~conflict}
    for name in NATIVE:
        rows[name] = tag == name
        rows[name + "_conflict"] = (tag == name) & conflict
    for name, sel in rows.items():
        if not sel.any():
            continue
        boot = Boot(c["world"][sel])
        v = {k: r[sel].mean(2) for k, r in metrics.items()}
        rec = dict(n=int(sel.sum()), worlds=len(boot.keys))
        for j, arm in enumerate(c["arms"]):
            rec[arm] = {k: float(y[:, j].mean()) for k, y in v.items()}
            if name == "all":
                np.testing.assert_allclose(rec[arm]["right"], ref["cross"]["levels"][arm]["value"])
        for a, b in [
            ("world_on", "world_ap1"),
            ("world_on", "world_off"),
            ("world_force", "world_on"),
            ("world_force", "world_off"),
            ("world_on", "blend_ap1"),
        ]:
            rec[a + "-" + b] = {
                k: boot.estimate(y[:, idx(a)] - y[:, idx(b)])
                for k, y in v.items()
                if k in ["right", "mse", "default"]
            }
        out[name] = rec
    print(
        "health",
        [
            (
                k,
                v["n"],
                round(v["world_on"]["right"], 4),
                round(v["world_on"]["default"], 4),
                round(v["world_on"]["unchanged"], 4),
            )
            for k, v in out.items()
        ],
    )
    d = {}
    for a in ["world_ap1", "world_on", "world_force"]:
        d[a] = {}
        for what in NATIVE:
            m = tag == what
            d[a][what] = {}
            for law in sorted(np.unique(c["law"][m])):
                f = m & (c["law"] == law)
                delta = (p[f, idx(a)] - before[f, None]).ravel()
                d[a][what][str(law)] = {str(i): int((delta == i).sum()) for i in np.unique(delta)}
    out["histogram"] = d
    return out


def panels(p):
    c = p["tag"] == "change"
    a = p["arms"]
    m = p["c"] >= 0
    w = p["world"]
    ans = {}
    for name, sel in [
        ("all_rows", np.ones(len(c), bool)),
        ("real_focus", m),
        ("placeholder", ~m),
        ("changes", c),
    ]:
        y = p["hard"][sel].transpose(1, 0, 2)
        ans[name] = dict(
            n=int(sel.sum()),
            **{tag: float((y[j] != y[a.index("world_on")]).mean()) for j, tag in enumerate(a)},
        )
    args = {
        "onset": np.isin(p["tag"], ["sleep_on", "sleep_anchor"]),
        "onset_no_anchor": p["tag"] == "sleep_on",
        "other": np.isin(p["tag"], ["sleep_failed", "sleep_hold", "sleep_awake", "sleep_wake"]),
        "wake": p["tag"] == "sleep_wake",
        "ordinary": p["tag"] == "ordinary",
        "change": c,
        "stable": p["tag"] == "stable",
        "occluded": p["tag"] == "occluded",
    }
    for name, sel in args.items():
        b = Boot(w[sel])
        entry = {}
        for kind, data, den in [
            ("mse", p["allmse"], None),
            ("terrain", p["hits_all"], p["den_all"]),
            ("focus", p["hard"] == p["cls"][:, None, None], None),
        ]:
            if kind == "focus" and not m[sel].all():
                continue
            if kind == "terrain":
                den = den[sel]
            groups = data[sel].mean(-1).T
            f = {arm: v for arm, v in zip(a, groups)}
            f["combined_vs_start"] = f["world_on"] - f["phase2_ap1"]
            f["combined_vs_original"] = f["world_on"] - f["blend_ap1"]
            f["reader_given_original"] = f["world_ap1"] - f["phase2_ap1"]
            f["belief_given_empty"] = f["empty_on"] - f["empty_ap1"]
            f["belief_given_reader"] = f["world_on"] - f["world_ap1"]
            f["relative_to_empty"] = f["world_on"] - f["empty_on"]
            f["readout_interaction"] = f["belief_given_reader"] - f["belief_given_empty"]
            f["on-off"] = f["world_on"] - f["world_off"]
            entry[kind] = {k: b.estimate(v, den) for k, v in f.items()}
        ans[name] = entry
    print(
        "sleep original Mamba and trained Mamba",
        [(k, round(v["mean"], 5)) for k, v in ans["onset"]["mse"].items()],
    )
    return ans


if __name__ == "__main__":
    p, c = load()
    save("saved", dict(counters=counters(c), panels=panels(p)))
