"""Controlled confirmation only. These roots are never supplied to any optimizer."""

from pathlib import Path
import sys, inspect, textwrap, json, numpy as np

R = Path(__file__).resolve().parent
C = R / "run"
seeds = [(10000753, 381641), (10000761, 381647)]


def generate():
    import generate as G

    before = set()
    read = lambda f: json.loads(f.read_text())
    for nm in ("20261218_request_context", "20261220_law_demand"):
        for f in (G.B.source.parent.parent / nm / "data").glob("batch*.json"):
            before.update(read(f)["hashes"])
    before.update(read(G.src / "fresh_manifest.json")[0]["hashes"])
    before.update(read(G.src / "balanced_manifest.json")["test"][0]["hashes"])
    for x in read(R / "manifest.json").values():
        before.update(x["hashes"])
    code = inspect.getsource(G.main)
    src = textwrap.dedent(code[code.index("    def emit(") : code.index("    emit(sorted(")])
    c = G.import_module("artifacts.experiments.20261218_phase2.collect")
    manifest = []
    for ix, (a, b) in enumerate(seeds):
        d = C / f"independent{ix}"
        d.mkdir(exist_ok=True)
        env = dict(vars(G), c=c, D=d)
        exec(src, env)
        exec(inspect.getsource(G.B.variants).replace("24381", str(b)), env)
        params = env["variants"](c.old.R.GRID)
        env["emit"](range(4), 2000, str(a), params)
        batch = [read(d / f"batch{j}.json") for j in range(4)]
        base = batch[0]["hashes"]
        assert len(set(base)) == 24 and not set(base) & before
        before.update(base)
        assert all(x["hashes"] == base and x["eps"] == batch[0]["eps"] and x["steps"] == 48000 for x in batch)
        manifest.append(batch)
    (R / "independent_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")


def encode():
    import acquire

    code = inspect.getsource(acquire.run).replace("[*range(28, 37), *range(4)]", "range(4)")
    assert "range(28" not in code
    for ix in range(2):
        env = vars(acquire).copy()
        env["enc"].RUN = C / f"independent{ix}"
        exec(code.replace("591381", str(149123 + ix)), env)
        env["run"]()


def test():
    import binding as B

    B.setup()
    B.fix()
    code = inspect.getsource(B.mapping)
    code = code.replace("range(4)]", "range(6)]").replace(
        "switch[0][b, r] = np.roll(r, 1)",
        "switch[0][b,r]=np.roll(r,1)\n            switch[4][b,r]=np.roll(r,8)\n            switch[5][b,r]=np.roll(r,32)",
    )
    body = inspect.getsource(B.one)
    assert '("permuted", perm)' in body and "sh, perm, dam, clk =" in body
    body = body.replace("sh, perm, dam, clk =", "sh,perm,dam,clk,by8,by32 =").replace(
        '("permuted", perm)', '("permuted",perm),("lag8",by8),("lag32",by32)'
    )
    env = vars(B).copy()
    exec(code + "\n" + body, env)
    times = B.time.monotonic()
    for arm in ["steady"] if "retention" in sys.argv else ["joint", "belief", "space", "scaffold"]:
        mdl = B.getarm(arm)
        for ix in range(2):
            for i in range(24):
                trial = C / f"held_{arm}{i + 24 * ix}.npz"
                if trial.exists():
                    continue
                xs = [B.lane(g, i, d=C / f"independent{ix}") for g in range(4)]
                if arm == "joint":
                    z = env["one"](mdl, xs)
                else:
                    out = B.history(mdl, xs)
                    z = {"on": out.forecast.sum(-1)[out.valid].view(4, 2000).cpu().numpy()}
                z["first"] = np.stack([x.z["life"][~x.z["first"]] == 1 for x in xs])
                tmp = trial.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, **z)
                tmp.replace(trial)
                if i % 5 == 0:
                    print(arm, ix, i, round(B.time.monotonic() - times, 2), flush=True)
        del mdl
    if "retention" not in sys.argv:
        grade()


def retention():
    test()


def grade():
    from analyse import bootstrap, entry, N

    weights = bootstrap(48)
    res = {}
    a = {}
    for arm in ["joint", "belief", "space", "scaffold"]:
        data = [dict(np.load(C / f"held_{arm}{i}.npz")) for i in range(48)]
        for k in data[0]:
            v = np.stack([d[k] for d in data], 1)
            assert v.shape == (4, 48, 2000) and np.isfinite(v).all()
            if k == "first":
                if "first" in a:
                    np.testing.assert_array_equal(a[k], v)
                a[k] = v
            else:
                a[arm if k == "on" else k] = v.astype(float)
    mask = a.pop("first")
    assert all(
        np.array_equal(a["joint"][mask], a[k][mask])
        for k in ["cut", "wrong", "lag8", "lag32", "permuted", "damage", "clocks", "uniform_old"]
    )
    raw = {"first": mask.sum(2)}
    for k in [*a, "permuted_minus_shift"]:
        diff = (
            -a[k]
            if k == "joint"
            else (a["wrong"] - a["permuted"] if k == "permuted_minus_shift" else a["joint"] - a[k])
        )
        scores = diff.mean(2)
        raw[k] = scores
        res[k] = {}
        for key, v in zip([*N, "overall"], [*scores, scores.mean(0)]):
            res[k][key] = entry(v.mean(), weights @ v / 48)
        for name, sel in [("first", mask), ("later", ~mask)]:
            num = (diff * sel).sum((0, 2))
            den = sel.sum((0, 2))
            raw[k + "_" + name] = num
            res[k][name] = entry(num.sum() / den.sum(), (weights @ num) / (weights @ den))
        print(k, res[k]["overall"])
    np.savez_compressed(R / "replication.npz", **raw)
    (R / "replication.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    for cmd in sys.argv[1:]:
        globals()[cmd]()
