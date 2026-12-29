"""Original recovery judge on a separate set of recorded ordinary probe walks."""

import json, sys, time
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
from base30 import D, E, B, C, TR, GPU, torch, np, sha, save, HERE, RUN, OLD, check
import after29 as A
import curve29 as Q
from score29 import result

GROUPS = (134, 135, 140, 141)
HOME = RUN / "recheck"


def edge(g, j):
    return 500 if g in (134, 135, 136, 137) else (350, 650)[(j // 2 + g) % 2]


def candidates(groups):
    return [(g, j) for g in groups for j in range(24) if len(A.cohort(g, j)[0]["t"])]


def setup():
    assert not GPU
    import observation29 as O

    HOME.mkdir(exist_ok=True)
    base = O.motion

    def change(d, g, j, mode, seed=28439):
        assert mode == "regain"
        bad = base(d, g, j, "poor", seed)
        bad[edge(g, j) + 1 :] = d[edge(g, j) + 1 :]
        return bad

    tested = []
    with patch.object(O, "OUT", HOME), patch.object(A, "boundary", edge):
        for g in GROUPS:
            O.cache(g, "poor")
            with patch.object(O, "motion", change):
                O.cache(g, "regain")
            data = [
                torch.load(O.dest(g, m), weights_only=True, map_location="cpu", mmap=True)["data"]
                for m in ("poor", "regain")
            ]
            src = O.senses(g)
            for j in range(24):
                a = edge(g, j) + 1
                assert all(torch.equal(data[0][k][j, :a], data[1][k][j, :a]) for k in data[0])
                assert np.array_equal(data[1]["step"][j, a:].numpy(), src[j][0]["motion"][a:])
            tested.append([sha(O.dest(g, m)) for m in ("poor", "regain")])
            C.D.shard.cache_clear()
        chosen = candidates(GROUPS)
    print(len(chosen))
    save("repair_set", dict(identity=tested, groups=GROUPS, walks=chosen, source=sha(__file__)))


@torch.no_grad()
def run(config, key, reference=False):
    if GPU:
        TR.pin_kernels()
    doc = json.loads((HERE / "repair_set.json").read_text())
    assert doc["source"] == sha(__file__)
    if config == "study":
        model, h, arm, digest = E.opened(config + ".json", key)
    else:
        import develop30 as learner

        model, h, arm, digest = learner.model(config + ".json", key)
    tag = config + "-" + key + ("-first" if reference else "")
    folder = RUN / ("sensor-" + tag)
    folder.mkdir(exist_ok=True)
    sig = dict(
        model=digest,
        program=sha(__file__),
        cohort=sha(OLD / "after29.py"),
        census=sha(HERE / "repair_set.json"),
    )
    clock = time.monotonic()
    grouped = (136, 137, 138, 139) if reference else GROUPS
    loc = C.RECORDS if reference else HOME
    C.load.cache_clear()
    if not reference:
        for g, signs in zip(GROUPS, doc["identity"]):
            assert signs == [sha(loc / f"evidence-{g}-{m}-28439.pt") for m in ("poor", "regain")]
    with patch.object(A, "boundary", edge), patch.object(C, "RECORDS", loc):
        pairs = candidates(grouped)
        if not reference:
            assert [list(p) for p in pairs] == doc["walks"]
        for n, (g, j) in enumerate(pairs):
            check()
            out = folder / f"{g}-{j}.npz"
            if out.exists():
                with np.load(out) as f:
                    assert json.loads(str(f["sig"])) == sig
                continue
            first, one = A.walk(model, h, arm, g, j, "poor")
            check()
            last, two = A.walk(model, h, arm, g, j, "regain")
            gap = max(float((one[k].float() - two[k].float()).abs().max()) for k in one)
            assert gap < 1.0e-5
            assert np.array_equal(first["chosen"], last["chosen"])
            assert np.array_equal(first["held_length"], last["held_length"])
            with out.with_suffix(".writing").open("wb") as f:
                np.savez(
                    f, sig=json.dumps(sig), gap=gap, **last, **{"old_" + k: v for k, v in first.items()}
                )
            out.with_suffix(".writing").replace(out)
            if n % 8 == 0:
                print(tag, n, round(time.monotonic() - clock, 1), flush=True)
        combine(tag, folder, pairs, sig)


def combine(tag, folder, pairs, sig):
    items = []
    for g, j in pairs:
        with np.load(folder / f"{g}-{j}.npz") as f:
            assert json.loads(str(f["sig"])) == sig
            items.append(dict(f))
    out = dict(sig=sig, prior=max(float(x["gap"]) for x in items))
    for name in ("all", "distinct", "independent", "both"):

        def per(x, k):
            use = np.ones_like(x["unique"], bool)
            if name in ("distinct", "both"):
                use &= x["unique"]
            if name in ("independent", "both"):
                use &= x["independent"] & x["old_independent"]
            return [int(use.sum()), x[k][use].sum()]

        def take(k):
            return np.array([per(v, k) for v in items])

        out[name] = {}
        for label in ("objects", "rays", "observer"):
            out[name][label] = {
                k: result(take("current_" + label), take(k + "_" + label))
                for k in ("held", "old_current", "filed")
            }
        print(
            name,
            out[name]["objects"]["held"].get("cases"),
            out[name]["objects"]["held"].get("difference"),
            flush=True,
        )
    save("repair_" + tag, out)


if __name__ == "__main__":
    if sys.argv[1] == "data":
        setup()
    else:
        for k in sys.argv[2:]:
            run(sys.argv[1], k)
            if sys.argv[1] != "study":
                run(sys.argv[1], k, True)
