"""Use the parent judge directly. Match all decisions, and verify the original reference rows."""

from pathlib import Path
from importlib import import_module
import sys, json
import numpy as np

P = import_module("artifacts.experiments.20261214_spatial_motion.stats")
OUT = Path(__file__).resolve().parent / "run"
ORDER = ("native", "spatial", "correction", "learned", "rope")


def triplets(x, h, policy, extra=True, **where):
    own = policy == "own"
    select = x["policy"] == ("sample" if own else policy)
    for k, v in where.items():
        select &= np.isin(x[k], v)
    if not select.any():
        return {}
    ix = [P.trajectories(x, select & (x["driver"] == arm) if own else select) for arm in ORDER]
    root = ix[0]
    assert all(
        np.array_equal(x[k][i], x[k][root]) for k in ("episode", "seed", "action", "actual") for i in ix
    )
    if policy == "engine":
        ok = x["valid"][root[:, 0]]
        ix = [i[ok] for i in ix]
    if not len(ix[0]):
        return {}
    ep = x["episode"][ix[0][:, 0]]
    raw = []
    for key, j in zip(ORDER, ix):
        score = P.metrics(x, j, key, h, extra and not own)
        if key == "rope":
            for field in ("real_both", "real_both_end"):
                if field in score:
                    score[field] = raw[1][field]
        raw.append(score)
    result = {}
    for key in raw[0]:
        terms = [stats[key] for stats in raw]
        compare = lambda indices: P.compare(
            ep, [terms[i] for i in indices], relative="rgb" in key or key in ("fine", "reward_nll")
        )
        native = compare([0, 3, 2])
        if native is None:
            continue
        spatial = compare([1, 4, 2])
        cross = compare([3, 4, 0])
        result[key] = dict(
            means=native["means"][:1]
            + spatial["means"][:1]
            + [native["means"][2], native["means"][1], spatial["means"][1]],
            n=native["counts"][0],
            episodes=native["episodes"],
            learned_native=native["spatial_native"],
            rope_spatial=spatial["spatial_native"],
            rope_learned=cross["spatial_native"],
            rope_native=cross["spatial_correction"],
            learned_correction=native["spatial_correction"],
            rope_correction=spatial["spatial_correction"],
        )
    return result


def validate(files):
    out = {}
    for f in files:
        a = dict(np.load(f))
        b = dict(np.load(P.ROOT / f.name))
        sel = np.isin(a["driver"], P.ARMS)
        assert all(
            np.array_equal(a[k][sel], b[k])
            for k in (
                "episode",
                "driver",
                "action",
                "policy",
                "step",
                "actual",
                "h",
                "fix",
                "valid",
                "ended",
                "pose",
                "path",
            )
        )
        err = {}
        for key, u in b.items():
            v = a[key][sel]
            if not np.array_equal(v, u):
                assert u.dtype.kind == "f", key
                err[key] = float(np.abs(v - u).max())
        out[f.stem] = dict(rows=len(sel), old=int(sel.sum()), max_errors=err)
    return out


def main():
    files = sorted(OUT.glob("dream_*.npz"))
    if not files:
        return
    if "--partial" not in sys.argv:
        assert len(files) == 6
    check = validate(files)
    results = {"order": ORDER, "original_replay": check}
    x = P.stack(files)
    for h in (15, 32):
        d = {"original": triplets(x, h, "sample", driver=P.ARMS)}
        for tag in ("sample", "own", "record", "engine"):
            d[tag] = triplets(x, h, tag)
        for k, values in [("panel", P.PANELS), ("seed", P.SEEDS), ("driver", ORDER)]:
            for v in values:
                d[str(v)] = triplets(x, h, "sample", extra=False, **{k: v})
        d["DEV"] = triplets(x, h, "sample", panel=["ordinary", "load"])
        d["old_DEV"] = triplets(x, h, "sample", panel=["ordinary", "load"], driver=P.ARMS)
        d["fair_two"] = triplets(x, h, "sample", driver=["native", "learned"])
        d["fair_rope"] = triplets(x, h, "sample", driver=["spatial", "rope"])
        for tag in ("original", "sample", "own", "record", "engine"):
            if not d[tag]:
                continue
            item = d[tag].get("both_end")
            if item:
                print(
                    h,
                    tag,
                    np.round(item["means"], 4),
                    np.round(item["learned_native"], 2),
                    np.round(item["rope_native"], 2),
                    item["n"],
                )
        results[h] = d
    P.dump(OUT / ("progress.json" if "--partial" in sys.argv else "results.json"), results)


if __name__ == "__main__":
    main()
