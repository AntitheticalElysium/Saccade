"""Independent checks using small per-world tables. No model, simulator or GPU."""

from pathlib import Path
import json
import numpy as np

BASE = Path(__file__).resolve().parent


def get(tag):
    return json.loads((BASE / "run" / (tag + ".json")).read_text())


def check_ci(x, ref, seed, n):
    assert np.allclose(x.mean(0), ref["change"] if "change" in ref else ref["diff"])
    sel = np.random.default_rng(seed).integers(0, len(x), size=(n, len(x)))
    np.testing.assert_allclose(
        np.percentile(x[sel].mean(1), [2.5, 97.5], axis=0), ref["ci95"], rtol=0, atol=1.0e-10
    )


def check():
    c = np.load(BASE / "counts.npz")
    a = np.load(BASE / "summary.npz")
    joint = get("joint")
    comp = get("comparison")
    weights = get("budget")
    assert sum(x["transitions"] for x in weights.values()) == 2558440
    for ix, eps in enumerate(weights):
        for b in (0, 1):
            diff = []
            for name in ("mask", "fresh", "spawn"):
                k = f"{eps}_{b}_{name}"
                d = c[k + "_deaths"]
                assert d.shape == (128,)
                assert joint["results"][k]["lives"] == int(d.sum() + 128)
                diff.append(d)
            check_ci(diff[1] - diff[0], joint["comparisons"][f"{eps}_{b}_fresh_vs_mask"], 2381, 4000)
            np.testing.assert_array_equal(a[("all" if b else "standard") + eps][:, 0], diff[2] + 1)
        for arm in ("standard", "all", "yields"):
            data = comp["groups"][eps][arm]
            u = a[arm + eps]
            ref = a["standard" + eps]
            for j, metric in enumerate(
                ["lives", "first_steps", "unlocks", "unlocks_256", "wood_increases"]
            ):
                w = data[metric + "_by_world"]
                np.testing.assert_allclose(w["mean"], u[:, j].mean())
                check_ci(u[:, j] - ref[:, j], w["paired"], 2381, 4000)
            geo = a[f"enter_{ix}"] if arm == "yields" else c[f"{eps}_{int(arm == 'all')}_spawn_enter"]
            for r, panel in enumerate(("first", "later", "later_no_jump")):
                q = data["coverage"][panel]
                np.testing.assert_array_equal(
                    geo[r].sum(0),
                    [q[s] for s in ("enter", "never", "prior_life", "long", "long_prior_life")],
                )
            if arm == "standard":
                continue
            for cue in ("drink", "cow", "plant"):
                x = c[eps + "_1_spawn_" + cue] if arm == "all" else a["yield_" + eps + "_" + cue]
                w = data[cue]
                np.testing.assert_allclose(
                    x.sum(0), [w[tag] for tag in ("events", "visible", "helped", "strict", "bits")]
                )
                assert (x[:, 3] > 0).sum() == w["strict_worlds"]
    land = np.load(BASE / "run" / "land.npz")
    for k, x in get("land").items():
        sel = land[k + "ok"]
        scores = land[k + "scores"][sel].astype(float)
        assert len(scores) == x["n"]
        for j, key in enumerate(["edited", "trees", "map"]):
            check_ci(scores[:, j] - scores[:, 0], x["arms"][key], 137, 5000)
    for k in ["64", "256"]:
        result = get("schedule")[k]
        assert result["five_detach"]["gradient_norm_first_write"] == 0
        assert max(result["five"]["relative_l2_by_key_value_query_weight"]) < 1.0e-4
    for k in ("8x64", "2x256"):
        result = get("timing_quiet")[k]
        for q in result.values():
            for v in q.values():
                np.testing.assert_allclose(v["median"], np.median(v["s"]))
    print("OK: joint census, matched totals and intervals, coverage, restart branches, gradients and times")


if __name__ == "__main__":
    check()
