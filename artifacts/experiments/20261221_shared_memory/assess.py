"""World-paired analysis on the frozen measurement panels. Distinguish within-fit and refit contrasts."""

from pathlib import Path
import json, numpy as np
import sys

H = Path(__file__).resolve().parent
cache = H / "run"
source = H.parent / "20261221_ap1_decision/run"


def read(k, seed, domain=None):
    name = cache / f"{k}_{seed}.npz" if not domain else cache / f"{domain}_{k}_{seed}.npz"
    return dict(np.load(name))


def meta():
    a = [np.load(source / f"meta{i}.npz") for i in range(37, 41)]
    ok = np.concatenate([z["valid"] & ~z["first"] for z in a])
    get = lambda k: np.concatenate([z[k] for z in a])
    cut = lambda x: x[ok].reshape(96, 5000)
    later = cut(get("first").cumsum(1) > 1)
    episode = np.concatenate(
        [
            np.load(Path.home() / ".cache/saccade_runs/20261220_law_demand/data" / f"meta{i}.npz")["reward"]
            for i in range(37, 41)
        ]
    )
    tiled = lambda x: np.broadcast_to(x[:, None], later.shape)
    return dict(
        all=np.ones_like(later),
        early=~later,
        late=later,
        eligible=cut(get("eligible")),
        changed_hit=cut(get("hit")),
        death=cut(get("dead")),
        standard=tiled(~get("varied")),
        varied=tiled(get("varied")),
        quiet=(cut(episode) == 0) & ~cut(get("dead")),
        clock_default_damage=tiled(get("varied") & (get("values")[:, 4] == 2)),
    )


def oldmeta():
    d = Path.home() / ".cache/saccade_runs/20261218_request_context/data"
    a = [np.load(d / f"meta{i}.npz") for i in range(9, 13)]
    ok = np.concatenate([z["valid"] & ~z["first"] for z in a])
    get = lambda k: np.concatenate([z[k] for z in a])
    cut = lambda x: x[ok].reshape(96, 5000)
    vari = np.concatenate(
        [[bool(k) for k in json.load(open(d / f"batch{i}.json"))["rules"]] for i in range(9, 13)]
    )
    v = np.broadcast_to(vari[:, None], (96, 5000))
    l = cut(get("life")) > 1
    return dict(
        all=np.ones_like(l),
        early=~l,
        late=l,
        yields=v,
        standard=~v,
        death=cut(get("done")),
        quiet=(cut(get("reward")) == 0) & ~cut(get("done")),
    )


def summary(x, w, mask):
    assert x.ndim == 3 and np.isfinite(x).all()
    count = mask.sum(1)
    sums = (x * mask).sum(2, dtype=float)
    num = sums.mean(0)
    den = w @ count
    d = (w @ num) / den.clip(1)
    d = d[den > 0]
    return dict(
        n=int(count.sum()),
        worlds=int((count > 0).sum()),
        mean=float(num.sum() / count.sum()),
        seeds=(sums.sum(1) / count.sum()).tolist(),
        ci=np.quantile(d, [0.0125, 0.9875]).tolist(),
        positive=int((num > 0).sum()),
        worst=float((num / count.clip(1)).min()),
    ), np.c_[num, count]


def grade(name, tags, pairs=(), seeds=[53782], domain=None):
    mask = oldmeta() if domain or name == "old" else meta()
    w = np.random.default_rng(210985).multinomial(96, np.ones(96) / 96, 10000)
    table = {}
    paired = {}
    trace = {}

    def add(tag, kind, x):
        table.setdefault(tag, {})[kind] = {}
        for key, cond in mask.items():
            res, raw = summary(x, w, cond)
            table[tag][kind][key] = res
            paired[tag + "__" + kind + "__" + key] = raw

    for k in tags:
        files = [read(k, i, domain) for i in seeds]
        if "curve" in files[0]:
            trace[k] = [f["curve"].tolist() for f in files]
        z = np.stack([f["intact"] for f in files])
        add(k, "joint", z.sum(-1))
        for tag, l in [("reward", 0), ("cont", 1)]:
            add(k, tag, z[..., l])
        for mode in files[0]:
            if mode in ("intact", "curve", "amp") or files[0][mode].shape != z[0].shape:
                continue
            y = np.stack([f[mode] for f in files])
            add(k, mode, (z - y).sum(-1))
            if mode == "cut":
                assert abs(table[k][mode]["early"]["mean"]) < 0.00005
        q = table[k]
        print(
            k,
            *[round(q[g]["all"]["mean"], 6) if g in q else None for g in ["joint", "cut", "deny"]],
            round(q["joint"]["eligible" if "eligible" in mask else "late"]["mean"], 4),
            flush=True,
        )
    for a, b in pairs:
        x = np.stack([read(a, i, domain)["intact"] - read(b, i, domain)["intact"] for i in seeds])
        for tag, s in [("joint", x.sum(-1)), ("cont", x[..., 1]), ("reward", x[..., 0])]:
            add(a + "-vs-" + b, tag, s)
    (H / f"{name}.json").write_text(
        json.dumps(dict(metrics=table, learning=trace), indent=1, allow_nan=False) + "\n"
    )
    np.savez_compressed(H / f"{name}.npz", **paired)


def auto():
    tags = sorted(
        f.stem.rsplit("_", 1)[0]
        for f in cache.glob("*_53782.npz")
        if "_" not in f.stem.rsplit("_", 1)[0]
        and not f.stem.endswith(("original_53782", "continued_53782", "balanced_53782"))
        and not f.stem.startswith(("gated", "state"))
    )
    pairs = []
    for tag in tags:
        ctl = "percept+none" if "percept" in tag or "legacy" in tag or "code" in tag else "none"
        if ctl in tags and tag != ctl:
            pairs.append((tag, ctl))
    for a, b in [
        ("fact", "percept"),
        ("fact", "scalar"),
        ("fact", "identity"),
        ("percept", "percept+perceptkey"),
        ("percept", "percept+pooled"),
        ("percept", "percept+latent"),
        ("percept", "percept+softmax"),
        ("percept", "viewkey+percept"),
        ("percept", "percept+silent"),
        ("legacy+only", "legacy"),
        ("legacy+bin", "legacy"),
        ("legacy+only", "legacy+bin"),
        ("joint", "fact"),
        ("percept+latent+credit", "percept+latent+fresh"),
        ("percept+latent+credit", "percept+latent"),
        ("viewkey+percept", "viewkey+percept+linear"),
        ("viewkey+percept", "viewkey+percept+nostate"),
        ("percept", "percept+linear"),
        ("percept+linear", "percept+pooled+linear"),
        ("percept+pooled", "percept+pooled+linear"),
        ("percept", "legacy+only"),
        ("percept", "percept+scalar"),
        ("percept", "code+continuous"),
        ("percept", "code+wave"),
        ("percept", "code+coarse"),
        ("viewkey+percept", "legacy"),
        ("viewkey+percept", "legacy+only"),
        ("viewkey+percept+linear", "legacy+only"),
        ("percept", "code+standard"),
        ("percept", "code+table"),
        ("field", "learned"),
    ]:
        if a in tags and b in tags:
            pairs.append((a, b))
    grade("screen", tags, pairs)


if __name__ == "__main__":
    auto()
