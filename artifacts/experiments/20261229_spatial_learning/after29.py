"""Previous disjoint hidden pairs. No teacher access during the two forward histories."""

from pathlib import Path
import sys, time, json, hashlib, gc
from base29 import torch, TR
from base29 import np, GPU, RUN, HERE, sha, save
import read29 as R
import physical29 as J
import core29 as C
from evaluate29 import opened
from sharing29 import check


def boundary(g, j):
    return 500 if g in (136, 137) else (350, 650)[(j // 2 + g) % 2]


def cohort(g, j):
    t, idx, s, cell, hidden, y, correct, pixels, egocentric = J.items(g, j)
    k = boundary(g, j)
    take = (hidden <= k + 1) & (t >= k + 65)
    result = dict(
        t=t[take],
        s=s[take],
        cell=cell[take],
        name=idx[take],
        hidden=hidden[take],
        distance=y[take],
        correct=correct[take],
        goal=egocentric[take],
    )
    for date, names in zip(result["t"], result["name"]):
        assert not pixels[k + 1 : date + 1, names].any()
    return result, pixels


def list_cases():
    total = 0
    cases = []
    for g in (136, 137, 138, 139):
        for j in range(24):
            z = cohort(g, j)[0]
            if len(z["t"]):
                cases.append((g, j))
            total += len(z["t"])
    assert total == 988 and len(cases) == 48, (len(cases), total)
    return cases


def interpret(g, j, p, sensor, codes, masked):
    meta, pixels = cohort(g, j)
    a = boundary(g, j) + 1
    t, s, k = meta["t"], meta["s"], meta["cell"]
    fresh = meta["name"]
    assert (s < a).all()
    identity = ~np.array([pixels[sensor[a:u]][:, :, q].any() for u, q in zip(t, fresh)], dtype=bool)
    determined, d = J.raw(g)
    loc = J.RAYS[k] * d[j, s, k, None]
    fixed = J.turn(determined[j, s, 2], loc[..., :2]) + determined[j, s, :2]
    stored = J.turn(p[s, 2], loc[..., :2]) + p[s, :2]
    dist = lambda x: J.norm(x[:, 0] - x[:, 1])
    ray = dist(fixed)
    kin = {}
    for tag, h in (
        ("current", codes[t]),
        ("held", codes[np.full_like(t, a)]),
        ("filed", np.zeros_like(codes[t])),
        ("without", masked[t]),
    ):
        delta = np.einsum("ncd,nkd->nkc", h.astype(float), J.dates[s] - J.dates[t, None])
        separation = dist(stored + delta)
        rel = J.turn(-p[t, None, 2], stored + delta - p[t, None, :2])
        kin[tag + "_objects"] = np.abs(separation - meta["distance"])
        kin[tag + "_rays"] = np.abs(separation - ray)
        kin[tag + "_observer"] = J.norm(rel - meta["goal"]).mean(1)
        if tag == "held":
            kin["held_length"] = separation
    last = {}
    for i, which in enumerate(fresh):
        last[tuple(which)] = i
    unique = np.zeros(len(t), bool)
    unique[list(last.values())] = True
    return dict(questions=t, chosen=s, independent=identity, unique=unique, **kin)


@torch.no_grad()
def walk(model, head, arm, g, j, mode):
    d = C.block([(g, j, mode, 28439)])
    h = R.replay(model, head, arm, d, torch.tensor([[161, 391, 665, 982]]), seed=16321 + g * 24 + j)[2]
    no = R.recovered(head, arm, d, h, "deny")[0][0].cpu().numpy()
    field = h["field"][0].cpu().numpy()
    prefix = {
        k: v[0, : boundary(g, j) + 1].cpu().clone()
        for k, v in h.items()
        if k in ("posterior", "record", "estimate", "noise")
    }
    out = interpret(
        g, j, d[1]["pose"][0].cpu().numpy().astype(float), d[1]["selected"][0].cpu().numpy(), field, no
    )
    return out, prefix


def run(config, which):
    if GPU:
        TR.pin_kernels()
    model, head, arm, digest = opened(config, which)
    todo = list_cases()
    src = json.loads((HERE / "shared_paths.json").read_text())
    assert src["code"] == sha(HERE / "recovery_data.py")
    for g, row in src["cases"].items():
        for mode, ref in row["digests"].items():
            assert sha(C.RECORDS / f"evidence-{g}-{mode}-28439.pt") == ref
    folder = RUN / ("restoration-" + Path(config).stem + "-" + which)
    folder.mkdir(exist_ok=True)
    sig = json.dumps(
        dict(
            model=digest,
            program=sha(__file__),
            sensor=sha(HERE / "shared_paths.json"),
            replay=sha(HERE / "read29.py"),
        )
    )
    stamp = time.monotonic()
    for i, (g, j) in enumerate(todo):
        check()
        dest = folder / f"{g}-{j}.npz"
        if dest.exists():
            with np.load(dest) as x:
                assert str(x["source"]) == sig
            continue
        base, p = walk(model, head, arm, g, j, "poor")
        check()
        later, q = walk(model, head, arm, g, j, "regain")
        match = {k: float((p[k].float() - q[k].float()).abs().max()) for k in p}
        assert max(match.values()) < 1.0e-5, match
        assert np.array_equal(base["questions"], later["questions"])
        assert np.array_equal(base["chosen"], later["chosen"])
        assert np.allclose(base["held_length"], later["held_length"], rtol=1e-5, atol=1e-5)
        with dest.with_suffix(".partial").open("wb") as f:
            np.savez(
                f,
                source=sig,
                prior=json.dumps(match),
                g=g,
                j=j,
                **{"old_" + k: v for k, v in base.items()},
                **later,
            )
        dest.with_suffix(".partial").replace(dest)
        print(
            i,
            g,
            j,
            len(base["questions"]),
            max(match.values()),
            round(time.monotonic() - stamp, 2),
            flush=True,
        )
        if i % 6 == 5:
            gc.collect()


def combine(config, which):
    from score29 import result

    folder = RUN / ("restoration-" + Path(config).stem + "-" + which)
    groups = list_cases()
    signals = []
    sources = set()
    prior = []
    for g, j in groups:
        with np.load(folder / f"{g}-{j}.npz") as f:
            assert int(f["g"]) == g and int(f["j"]) == j
            sources.add(str(f["source"]))
            prior.append(max(json.loads(str(f["prior"])).values()))
            signals.append(dict(f))
    assert len(sources) == 1
    out = dict(source=json.loads(sources.pop()), maximum_prior_gap=max(prior), counts=len(groups))
    for name in ("all", "distinct", "independent", "both"):

        def per(x, key):
            use = np.ones_like(x["unique"], dtype=bool)
            if name in ("distinct", "both"):
                use &= x["unique"]
            if name in ("independent", "both"):
                use &= x["independent"] & x["old_independent"]
            y = x[key][use]
            return np.array([len(y), y.sum()])

        def take(key):
            return np.stack([per(x, key) for x in signals])

        out[name] = {}
        for metric in ("objects", "rays", "observer"):
            out[name][metric] = {
                k: result(take("current_" + metric), take(k + "_" + metric))
                for k in ("held", "old_current", "filed", "without")
            }
    assert out["all"]["objects"]["held"]["cases"] == 988
    assert out["distinct"]["objects"]["held"]["cases"] == 130
    save("later_" + Path(config).stem + "_" + which, out)
    print({k: z["difference"] for k, z in out["all"]["objects"].items()})


if __name__ == "__main__":
    if sys.argv[1] == "list":
        print(list_cases())
    elif sys.argv[1] == "score":
        combine(*sys.argv[2:])
    else:
        run(*sys.argv[1:])
