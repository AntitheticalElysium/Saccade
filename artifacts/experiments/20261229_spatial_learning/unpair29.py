"""Separate jitter from other faults by exchanging an error term between copies of a real walk."""

import gc, json, sys, time
from functools import lru_cache
from unittest.mock import patch
from base29 import HERE, RUN, GPU, save, sha, np, torch
import core29 as C
import local_delay as Z
import positive29 as A
import metric29 as M
import observation29 as O

assert not GPU
DEST = RUN / "separated"
HERE0 = sha(__file__)


def schedule():
    schedule_rng = np.random.default_rng(76413)
    swap = {}
    for g in range(10, 20):
        for parity in range(2):
            order = schedule_rng.permutation(np.arange(parity, 24, 2))
            for label, items in (("good", order[:3]), ("poor", order[3:6])):
                for j in items:
                    swap[(g, int(j))] = label
    assert len(swap) == 120
    return swap


def variants(item, g, j, label):
    a, b, c = O.CFG[label]
    step = item[0]["motion"]
    true = O.motion(step, g, j, "clean")
    orig = O.motion(step, g, j, label)
    assert np.array_equal(true, C.load(g, "clean", 28439)["step"][j].numpy())
    assert np.array_equal(orig, C.load(g, label, 28439)["step"][j].numpy())
    with patch.dict(O.CFG, dict(only=(0.0, b, 0.0), others=(a, 0.0, c))):
        left = O.build(item, g, j, "only")
        right = O.build(item, g, j, "others")
    jitter = left["step"].numpy()
    both = right["step"].numpy()
    assert np.array_equal(jitter[:, 2], true[:, 2]) and np.array_equal(both[:, 2], orig[:, 2])
    # The sum of the two streams is preserved up to the single rounding of their measurements.
    err = np.abs(
        jitter.astype(float) + both.astype(float) - true.astype(float) - orig.astype(float)
    ).max()
    assert err < 2.0e-6
    assert not np.array_equal(jitter, true) and not np.array_equal(orig, both)
    return {"clean": left, label: right}, float(err)


def prepare():
    DEST.mkdir(exist_ok=True)
    groups = schedule()
    summary = dict(source=HERE0, observer=O.settings(), groups={})
    tic = time.monotonic()
    for g in range(10, 20):
        target = DEST / f"{g}.pt"
        raw = O.senses(g)
        changes = {}
        for j, sensor in enumerate(groups.get((g, j)) for j in range(24)):
            if sensor is None:
                continue
            data, error = variants(raw[j], g, j, sensor)
            changes[j] = dict(paired=sensor, worlds=data, gap=error)
        assert len(changes) == 12
        with target.with_suffix(".tmp").open("wb") as f:
            torch.save(dict(source=HERE0, changes=changes), f)
        target.with_suffix(".tmp").replace(target)
        summary["groups"][g] = dict(
            file=sha(target),
            slots={k: x["paired"] for k, x in changes.items()},
            maximum=max(x["gap"] for x in changes.values()),
        )
        print(g, summary["groups"][g]["maximum"], round(time.monotonic() - tic, 1), flush=True)
        del changes, raw
        C.D.shard.cache_clear()
        gc.collect()
    save("exposure", summary)


@lru_cache(maxsize=10)
def load(g):
    table = json.loads((HERE / "exposure.json").read_text())
    file = DEST / f"{g}.pt"
    assert table["groups"][str(g)]["file"] == sha(file) and table["observer"] == O.settings()
    r = torch.load(file, weights_only=True, map_location="cpu", mmap=True)
    assert r["source"] == table["source"] == HERE0
    return r["changes"]


def new_data(rows, flavor):
    obs, reference = A.data(rows, flavor)
    assert flavor == "all"
    for i, (g, j, m, seed) in enumerate(rows):
        assert seed == 28439
        v = load(g).get(j)
        if v is not None and m in v["worlds"]:
            for k in obs:
                obs[k][i] = v["worlds"][m][k][:960]
        assert torch.equal(reference[i], C.load(g, "clean", seed)["pose"][j, :960])
    return obs, reference


def init(seed):
    torch.manual_seed(seed)
    h = M.build("period")("local")
    opt = torch.optim.AdamW(h.parameters(), lr=0.001, weight_decay=0.001)
    return h, opt


def match():
    groups = A.ordering(A.SPEC)
    ans = {}
    for seed in (1381, 2227):
        prev = json.loads((HERE / f"period_owed_{seed}.json").read_text())
        assert prev["spec"] == A.SPEC and prev["credit"] == [
            sha(Z.__file__),
            sha(Z.E.__file__),
            sha(M.__file__),
        ]
        with patch.object(M.B, "clock", M.ORG):
            h, opt = init(seed)
            replay = np.stack([Z.steps(h, r, "all", opt).mean(0) for r in groups[:3]])
        err = np.abs(replay - np.array(prev["fit"][:3])).max()
        assert err < 1.0e-6, err
        ans[seed] = err
    if not (HERE / "exposure.json").exists():
        print("preparation outstanding", ans, flush=True)
        return
    visited = 0
    for block in groups:
        a, c = A.data(block, "all")
        b, d = new_data(block, "all")
        assert torch.equal(c, d)
        for i, (g, j, m, seed) in enumerate(block):
            value = schedule().get((g, j))
            changed = value and m in ("clean", value)
            if changed:
                visited += 1
            for k in ("step", "pose", "body", "pairs"):
                assert torch.equal(a[k][i], b[k][i]) == (not changed)
    assert visited == 240
    print("reproduced", ans, "exchanged", visited, flush=True)
    save(
        "exposure_check", dict(source=HERE0, trial=sha(HERE / "exposure.json"), gap=ans, altered=visited)
    )


def fit(seed):
    check = json.loads((HERE / "exposure_check.json").read_text())
    assert check["source"] == HERE0 and check["trial"] == sha(HERE / "exposure.json")
    assert seed in (1381, 2227)
    groups = A.ordering(A.SPEC)
    name = "unpaired_" + str(seed)
    doc = dict(
        source=HERE0, teacher=sha(Z.__file__), trial=check["trial"], spec=A.SPEC, seed=seed, fit=[]
    )
    tic = time.monotonic()
    with patch.object(M.B, "clock", M.ORG):
        h, opt = init(seed)
        with patch.dict(Z.steps.__globals__, {"data": new_data}):
            for i, r in enumerate(groups, 1):
                log = Z.steps(h, r, "all", opt)
                assert np.isfinite(log).all()
                doc["fit"].append(log.mean(0))
                if i % 20 == 0:
                    print(seed, i, log.mean(0), round(time.monotonic() - tic, 1), flush=True)
        doc["train20"] = A.assess(h, "all")
        torch.save(h.state_dict(), RUN / (name + ".pt"))
    doc["state"] = sha(RUN / (name + ".pt"))
    print({k: v["all"]["mean"][-1].round(4) for k, v in doc["train20"].items()}, flush=True)
    save(name, doc)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg == "data":
            prepare()
        elif arg == "test":
            match()
        else:
            fit(int(arg))
