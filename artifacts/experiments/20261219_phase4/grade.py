"""Paired uncertainty at the game or persistent-world level. Avoid resampling draws or treating seeds as games."""

from fresh import ROOT, P
import numpy as np
import json

OLD = P / "20261217_active_recollection/run"
SEEDS = [9123, 9124, 9125]


def estimates(episode, data, alpha=0.05):
    # Resample cluster totals and counts together. Games with zero eligible rows drop out.
    ids, ix, counts = np.unique(episode, return_inverse=True, return_counts=True)
    n = len(ids)
    z = np.stack(list(data.values()), axis=1).astype(float)
    assert np.isfinite(z).all()
    raw = np.zeros((n, z.shape[1]), float)
    np.add.at(raw, ix, z)
    rng = np.random.default_rng(910413)
    w = rng.multinomial(n, np.ones(n) / n, size=10000).astype(float)
    samples = (w @ raw) / (w @ counts)[:, None]
    out = np.vstack([z.mean(0), np.quantile(samples, [alpha / 2, 1 - alpha / 2], 0)])
    return {"rows": len(z), "worlds": n, "interval": 100 * (1 - alpha), **dict(zip(data, out.T.tolist()))}


def query():
    ep, t, reg, _, _, _, done, changed, dark, _ = np.load(OLD / "sites_dev.npz")["rows"].T
    pol = dict(np.load(ROOT / "policies.npz"))

    def a(k):
        return np.load(OLD / f"cached_dev/{k}.npy").astype(float)

    p = {
        k: np.array([pol[k + str(i)] for i in SEEDS], float)
        for k in ("on", "deny", "matched", "wrong", "weight")
    }
    mass = p.pop("weight")
    p.update(published=a("published")[None])
    for v in p.values():
        assert np.isfinite(v).all() and (v >= 0).all()
        np.testing.assert_allclose(v.sum(-1), 1, atol=1e-5)
        v /= v.sum(-1, keepdims=True)
    delta = {k: p["on"] - v for k, v in p.items() if k != "on"}
    delta["matched_published"] = p["matched"] - p["published"]
    a1, a2 = a("visual"), a("second")
    v = (a1 + a2) / 2
    joint = a("multi")[:, :, 0]
    cont = a("continuation")
    reward = a("outcome")
    np.testing.assert_allclose(joint, reward + cont, atol=2e-5)
    ordinary = (reg & 1) != 0
    ret = (reg & 16) != 0
    ev = (changed > 0) & (done == 0)
    d = done > 0
    out = dict(null=(1 - mass.mean((0, 1))).tolist(), tv={}, switch={}, seed={}, per={}, entropy={})
    for k, pv in p.items():
        out["entropy"][k] = float((-(pv * np.log(pv + 1e-50)).sum(2))[:, ordinary].mean())
    for k in ["matched", "deny", "wrong", "published"]:
        out["tv"][k] = float(np.abs(delta[k][:, ordinary]).sum(-1).mean() / 2)
        out["switch"][k] = float((p["on"][:, ordinary].argmax(-1) != p[k][:, ordinary].argmax(-1)).mean())
    for name, y, use in [
        ("visual", v, ordinary),
        ("first", a1, ordinary),
        ("second", a2, ordinary),
        ("joint", joint, ordinary),
        ("revisit", v, ret),
        ("revisit_dark", v, ret & (dark > 0)),
        ("changed_reward", reward, ev),
        ("ordinary_reward", reward, (changed == 0) & ~d),
        ("alive", cont, ~d),
        ("death", cont, d),
        ("death_joint", joint, d),
        ("event_joint", joint, ev),
    ]:
        data = {k: (delta[k][:, use] * y[None, use]).sum(-1) for k in delta}
        out["seed"][name] = {k: u.mean(1).tolist() for k, u in data.items()}
        out["per"][name] = estimates(ep[use], {k: u.mean(0) for k, u in data.items()})
        print(name, *(k + ":" + str(np.round(out["per"][name][k], 7)) for k in ["matched", "deny", "wrong"]))
    print("tv", out["tv"], "switch", out["switch"], "null", out["null"])
    (ROOT / "query.json").write_text(json.dumps(out, indent=1) + "\n")


def paired():
    f = np.load(ROOT / "paired.npz")
    s = f["sites"]
    z = f["score"]
    assert z.shape == (len(s), 2, 12, 8)
    out = {}
    names = f["metrics"]

    def inside(a, i):
        return np.maximum(abs(i // 7 + 1 - a // 9), abs(i % 7 + 1 - a % 9)) <= 1

    print("repeat error", abs(z[:, :, 0] - z[:, :, 9]).max())
    for tag, mask in [
        ("delayed", np.isin(s["tag"], ["32", "64", "128"])),
        ("all_returns", np.isin(s["tag"], ["return", "cross"])),
        ("immediate", np.isin(s["tag"], ["4", "8"])),
        *[(t, s["tag"] == t) for t in np.unique(s["tag"])],
    ]:
        ret = (s["c"][mask] >= 0).all()
        w = s["w"][mask]
        data = {}
        for j, k in enumerate(names[:7]):
            if k in ["hit", "local", "mass"] and not ret:
                continue
            y = z[mask, :, :, j].astype(float)
            a, b, c, d, h, i, ab, ba, keep, _, bh, bi = y.mean(1).T
            k = str(k)
            plus = -1 if k in ("mse", "local") else 1
            data[k + "_base"] = b
            data[k + "_chosen"] = a
            if k == "mass":
                continue
            for key, eff in dict(
                gain=a - b,
                acuity=a - c,
                altacuity=b - d,
                interaction=(a - c) - (b - d),
                archive=a - ab,
                archive_alt=ba - b,
                belief=ab - b,
                transition=keep - b,
                first=y[:, 0, 0] - y[:, 0, 1],
                second=y[:, 1, 0] - y[:, 1, 1],
            ).items():
                data[k + "_" + key] = plus * eff
            if ret:
                data[k + "_target"] = plus * (h - i)
                data[k + "_target_base"] = i
                data[k + "_target_acuity"] = plus * (h - bh)
                data[k + "_target_blur"] = plus * (bh - bi)
        if ret:
            for a in ["i", "b", "h", "j"]:
                data["covers_" + a] = inside(s["a"][mask], s[a][mask]).astype(float)
            data["shifted"] = (s["a"][mask] != s["c"][mask]).astype(float)
        data["delay"] = s["t"][mask] - s["s"][mask]
        data["bpdiff"] = z[mask, :, 1, 7].mean(1)
        data["different"] = np.max(abs(z[mask, :, 0, 0] - z[mask, :, 1, 0]), 1) > 0
        result = estimates(w, data, 0.025)
        out[tag] = result
        k = "local" if ret else "mse"
        print(
            tag,
            len(w),
            np.round(result[k + "_gain"], 9),
            np.round(result.get(k + "_target", result["joint_gain"]), 9),
        )
    (ROOT / "delayed.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    import sys

    for task in sys.argv[1:]:
        globals()[task]()
