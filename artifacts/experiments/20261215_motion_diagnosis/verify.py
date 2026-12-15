"""Validate disjoint games, checkpoint and archive provenance, replay exactness and sensor interventions."""

import hashlib
import json
from .metrics import read, dump, load, ROOT, SEEDS, eq
from .trajectory import select
import numpy as np


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    checked = {}
    old = ROOT.parents[1] / "20261214_spatial_motion" / "run"
    meta = json.load(open(old / "verified.json"))["sha256"]
    files = {}
    for seed in SEEDS:
        case = f"{seed}_native"
        files[case] = {}
        for name in ("world_280.pt", "prior_280.pt"):
            value = sha(old / case / name)
            assert value == meta[case][name]
            files[case][name] = value
    checked["sha256"] = files
    engine = load("facts")
    assert np.all(engine["actions"][:, :, 1:] == engine["actions"][:, 0:1, 1:])
    assert (engine["actions"][:, :, 0] == np.arange(6)).all()
    names = {q["ep"] for q in read("roots")["roots"]}
    fresh = {q["key"] for q in read("extra_games")}
    panel = read("../../20261211_orthogonal_place/run/panels")["panels"]
    oldroots = {r["key"] for p in panel.values() for r in p["items"]}
    screen = {r["ep"] for r in read("../../20261212_shared_dream_motion/run/screen_roots")}
    train = set(read("probe_73034")["episodes"])
    assert read("probe_73034")["episodes"] == read("probe_94673")["episodes"]
    assert len(names) == len(fresh) == 192 and len(train) == 544
    assert names.isdisjoint(fresh) and (fresh | names).isdisjoint(screen | oldroots | train)
    assert oldroots.isdisjoint(train)
    checked["games"] = {
        "real": len(names),
        "independent": len(fresh),
        "training": len(train),
        "screen": len(screen),
        "disjoint_real_and_extra": True,
    }
    archives = {}
    for seed in SEEDS:
        for panel in ("ordinary", "load", "replicate"):
            base = f"{seed}_{panel}"
            d = load("roll_" + base)
            with np.load(old / ("dream_" + base + ".npz")) as a:
                idx = (a["driver"] == "native") & (a["policy"] == "sample")
                for key, k in [
                    ("native_step", "step"),
                    ("native_fix", "fix"),
                    ("native_stop", "ended"),
                    ("native_tok", "native_tok"),
                    ("native_cls", "native_cls"),
                    ("native_nll", "native_reward"),
                    ("native_actual_correct", "native_correct"),
                    ("native_conf", "native_conf"),
                    ("episode", "episode"),
                    ("h", "h"),
                    ("action", "action"),
                    ("actual", "actual"),
                ]:
                    np.testing.assert_array_equal(d[key], a[k][idx])
                dif = float(np.max(abs(d["native_rgb"] - a["native_rgb"][idx])))
                np.testing.assert_allclose(d["native_rgb"], a["native_rgb"][idx], atol=1e-7, rtol=1e-6)
                archives[base] = dict(steps=len(d["h"]), max_mean_pixel_score_drift=dif)
    checked["exact"] = archives
    for extra in (False, True):
        x = select(False, extra)
        for k in ("episode", "real_pos", "r", "archive", "action", "actual", "end"):
            np.testing.assert_array_equal(x[k][::2], x[k][1::2])
        truth = x["actual"]
        origin = x["real_pos"] - truth.cumsum(1)
        assert (origin == origin[:, 0:1]).all()
        for m in ["inside", "mode", "delay", "native", "address", "visual", "error"]:
            np.testing.assert_array_equal(x[m + "_pose"], origin + x[m + "_step"].cumsum(1))
            assert np.array_equal(x[m + "_mean"][:, 0], x["native_mean"][:, 0])
            assert np.isfinite(x[m + "_nll"]).all()
            assert np.all(x[m + "_archive_correct"] <= x["archive"])
        if extra:
            assert np.array_equal(x["sub_source_hit"][:, :, 0], eq(x["native_step"], truth))
            assert fresh == set(x["episode"][:, 0])
            assert np.array_equal(x["sub_source_hit"][:, 0, 1], x["sub_source_hit"][:, 0, 0])
        checked["confirmation" if extra else "replication"] = dict(
            paths=len(x["h"]), steps=x["h"].size, common_first_reward=True
        )
    checked["files"] = {s.name: sha(s) for s in sorted(ROOT.glob("*.npz")) if "engine" not in s.name}
    dump("verified", checked)
    print(checked["exact"], checked["confirmation"])


if __name__ == "__main__":
    main()
