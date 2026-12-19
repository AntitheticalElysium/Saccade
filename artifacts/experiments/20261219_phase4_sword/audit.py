"""Recompute all preregistered counts, speed and evidence checks. No trained modules touched."""

import json, sys
from pathlib import Path
import numpy as np

d = Path(__file__).resolve().parent


def get(k):
    return json.loads((d / (k + ".json")).read_text())


def training():
    stat = {}
    logs = {}
    for key in ["sword", "real"]:
        a = get(key)["updates"]
        logs[key] = a
        assert len(a) == 256 and all(i["k"] == j + 1 for j, i in enumerate(a))
        use = a[4:]
        measure = {k: np.mean([q[k] for q in use]) for k in ["base", "added", "time", "g1", "extra", "grad"]}
        measure.update(
            actual=sum(r["time"] for r in a),
            targets=sum(r["scored"] for r in a),
            replaced=sum(r["updated"] for r in a),
            peak=max(r["peak"] for r in a),
            by_width=[sum(r["updated"] for r in f) for f in (a[:64], a[64:])],
        )
        measure["fraction_added"] = measure["added"] / (measure["time"] - measure["added"])
        measure["affected_targets"] = measure["by_width"][0] + measure["by_width"][1] // 4
        print(key, measure)
        stat[key] = measure
    for a, b in zip(logs["real"], logs["sword"]):
        for name in ["first", "scored", "eligible"]:
            assert a[name] == b[name]
        assert b["eligible"] == b["updated"] and a["updated"] == 0
    stat["initial_g1_difference"] = logs["sword"][0]["g1"] - logs["real"][0]["g1"]
    (d / "training.json").write_text(json.dumps(stat, indent=1) + "\n")


def verify():
    assert len({h for a in get("acquisition") for h in a["hashes"]}) == 96
    f = np.load(d / "paired.npz")
    s = f["sites"]
    assert np.array_equal(s, np.load(d / "sites.npz")["sites"])
    assert np.array_equal(np.unique(s["w"]), np.arange(408, 504))
    assert np.all(s["t"] > s["s"]) and np.all(s["i"] != s["b"])
    score = f["score"]
    assert score.shape == (845, 2, 12, 8) and np.isfinite(score).all()
    assert abs(score[:, :, 0] - score[:, :, 9]).max() <= 2.0e-5
    for group, idx in [
        ("ordinary", np.isin(s["tag"], ["32", "64", "128"])),
        ("return", np.isin(s["tag"], ["return", "cross"])),
    ]:
        k = 1 if group == "return" else 0
        base = get("delayed")["all_returns" if k else "delayed"]
        a = score[idx, :, :, k].astype(float)
        assert np.isclose(
            (a[:, :, 1] - a[:, :, 0]).mean(), base["local_gain" if k else "mse_gain"][0], atol=1.0e-10
        )
    req = np.load(d / "routing.npz")
    assert np.array_equal(req["w"], np.arange(408, 504))
    assert np.nanmax(abs(req["p3return"][:, 0, 0] - req["p3return"][:, 2, 0])) == 0
    a = get("dreams")
    for name in ["start", "real", "sword"]:
        z = np.load(d / ("roll_" + name + ".npz"))
        assert np.array_equal(z["ids"], get("panel")["index"])
        assert z["err"].shape == (384, 2, 32) and np.count_nonzero(z["exo"]) == 256
        assert z["valid"][:, :, 0].all()
        assert np.all(z["end"][:, :, 1:] >= z["end"][:, :, :-1])
        assert (z["reward"][~z["alive"]] == 0).all()
        assert np.all((z["looks"] >= 1) & (z["looks"] <= 7))
        for g, sel in [("exogenous", z["exo"]), ("policy", ~z["exo"])]:
            for h in (1, 4, 8, 15, 32):
                value = (
                    np.sqrt(z["err"][sel, :, :h].mean(-1)).mean()
                    - 0.5 * np.sqrt(z["spread"][sel, :, :h].mean(-1)).mean()
                )
                assert abs(value - a[g][str(h)]["mean"][name]["energy"]) < 1.0e-6
    print("All world, repeat, masking, outcome, panel and rollout checks passed.")


if __name__ == "__main__":
    for task in sys.argv[1:]:
        globals()[task]()
