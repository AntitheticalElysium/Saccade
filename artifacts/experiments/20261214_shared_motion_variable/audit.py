"""Recount endpoints independently, verify all visible archive fields and trace the first departure from the recorded path."""

from importlib import import_module
import numpy as np
import json, hashlib
from .stats import P, OUT, ORDER


def resolve(f):
    override = OUT / "pinned" / f.name
    return override if override.exists() else f


def load_files(pinned):
    return [(resolve(f) if pinned else f) for f in sorted(OUT.glob("dream_*.npz"))]


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify():
    report = {"checkpoints": {}, "arms": ORDER}
    original = json.load(open(P.ROOT / "verified.json"))["sha256"]
    for s in P.SEEDS:
        for a in P.ARMS[:2]:
            root = f"{s}_{a}"
            assert all(sha(P.ROOT / root / k) == v for k, v in original[root].items())
            report["checkpoints"][root] = dict(
                world=original[root]["world_280.pt"], adapter=sha(OUT / f"{a}_{s}_anchor.pt")
            )
        assert (
            json.load(open(OUT / f"context_{s}_native.json"))["samples"]
            == json.load(open(OUT / "context_73034_spatial.json"))["samples"]
        )
    files = load_files(True)
    assert len(files) == 6
    report["panels"] = {str(f.relative_to(OUT)): sha(f) for f in files}
    summary = json.load(open(OUT / "results.json"))
    d = P.stack(files)
    assert len(d["h"]) == 26624
    train = set(r[0] for r in json.load(open(OUT / "context_73034_spatial.json"))["samples"])
    games = set(d["episode"])
    screen = set(np.load(OUT / "screen_73034_spatial_anchor.npz")["ep"])
    assert not train & games and not train & screen and not games & screen
    assert len(games) == 64 and len(screen) == 48 and len(train) == 176
    meta = import_module(
        "artifacts.experiments.20261212_shared_dream_motion.trajectory_audit"
    ).load_metadata()
    from collections import defaultdict

    paths = defaultdict(list)
    for i in range(len(d["h"])):
        paths[tuple(d[k][i] for k in ("seed", "episode", "driver", "policy"))].append(i)
    assert len(paths) == 832
    first = {}
    coherent = {}
    counts = {}
    for h in (15, 32):
        step_counts = defaultdict(lambda: np.zeros(6, int))
        errors = defaultdict(lambda: np.zeros(6, int))
        detail = defaultdict(lambda: np.zeros(5, int))
        for (seed, ep, driver, policy), idx in paths.items():
            assert np.array_equal(d["h"][idx], np.arange(1, 33))
            take = idx[:h]
            if not d["valid"][take].all():
                continue
            target = d["step"][take].sum(0)
            success = np.array(
                [
                    all(
                        np.array_equal(P.DELTA[d[key + "_" + k][take]].sum(0), target) for k in ("tok", "cls")
                    )
                    for key in ORDER
                ]
            )
            step_counts[policy] += np.r_[1, success]
            if policy == "sample":
                if driver in P.ARMS:
                    step_counts["original"] += np.r_[1, success]
                arm = ORDER.index(driver)
                step_counts["own"][arm + 1] += int(success[arm])
                step_counts["own"][0] += int(arm == 0)
                action, delta, causes = meta[ep]
                assert np.array_equal(action, d["action"][idx]) and np.array_equal(delta, d["actual"][idx])
                mismatch = np.flatnonzero((d["step"][take] != delta[:h]).any(1))
                last = int(mismatch[0]) if len(mismatch) else h
                if last < h:
                    camera = np.stack([P.DELTA[d[driver + "_" + field][take]] for field in ("tok", "cls")])
                    agrees = (camera == d["step"][take]).all((0, 2))
                    detail[driver] += np.array(
                        [
                            1,
                            agrees[:last].all(),
                            agrees[last],
                            not d["step"][take[last]].any(),
                            causes[last] == "moved" and not d["step"][take[last]].any(),
                        ],
                        int,
                    )
                for j, key in enumerate(("moved", "terrain", "creature", "asleep", "non_move")):
                    errors[driver][j] += int(last < h and causes[last] == key)
                errors[driver][5] += int(not len(mismatch))
        for policy, vals in step_counts.items():
            result = summary[str(h)][policy]["both_end"]
            assert np.allclose(np.array(result["means"]) * vals[0], vals[1:]) and vals[0] == result["n"]
            counts[f"{h}_{policy}"] = vals.tolist()
        coherent[h] = {key: value.tolist() for key, value in detail.items()}
        first[h] = {key: value.tolist() for key, value in errors.items()}
    report.update(
        order_for_counts=["paths", *ORDER],
        first_miss=coherent,
        miss_order=[
            "total",
            "both_agreed_every_prior_step",
            "both_follow_sample_on_miss",
            "stay",
            "stay_when_moved",
        ],
        counts=counts,
        first_motion_error=first,
        error_order=["move", "terrain", "creature", "asleep", "other", "never"],
    )
    P.dump(OUT / "verified.json", report)
    print(counts)
    print(first)


if __name__ == "__main__":
    verify()
