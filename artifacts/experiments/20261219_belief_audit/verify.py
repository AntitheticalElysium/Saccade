"""Cross-check the archived forecasts and all derived panels. No model loading."""

from archive import ROOT, SRC, save, NATIVE, decode, digit
import numpy as np
import json


def read(n):
    return json.loads((ROOT / (n + ".json")).read_text())


def arr(n):
    return dict(np.load(ROOT / (n + ".npz")))


def main():
    c = arr("counters")
    read("saved")
    h = arr("binding")
    official = json.loads((SRC / "results.json").read_text())
    pred = c["guess"]
    arms = list(c["arms"])
    n = len(c["t"])
    assert n == 752 and len(np.unique(c["world"])) == 48
    assert np.all(c["source"] < c["t"])
    old = c["native"]
    actual = c["after"]
    assert np.array_equal(np.minimum(9, c["before"] + np.array([NATIVE[k] for k in c["tag"]])), old)
    no = actual != old
    con = {}
    for key in arms:
        i = arms.index(key)
        good = pred[:, i] == actual[:, None]
        np.testing.assert_allclose(good.mean(), official["cross"]["levels"][key]["value"])
        con[key] = dict(
            aligned=int(good[~no].sum()),
            conflict=int(good[no].sum()),
            changed_from_on=int((pred[:, i] != pred[:, 0]).sum()),
        )
    assert no.sum() == 508 and con["world_on"]["conflict"] == 11
    Q = arr("replay")
    assert len(Q["world"]) == 96
    assert Q["den"][:, 0].sum() == 480000 and Q["nfocus"].sum() == 752
    np.testing.assert_allclose(Q["ages"].sum(-1), np.tile(Q["n"][:, None], (1, 4)), rtol=1e-5)
    assert np.array_equal(Q["source_world"], c["world"])
    for k in [600, 1200, 1800]:

        def cols(s):
            return h[str(k) + "_" + s]

        pos = np.lexsort((cols("i"), cols("w")))
        assert np.array_equal(cols("w")[pos], c["world"]) and np.array_equal(cols("t")[pos], c["t"])
        assert np.all(cols("designated") <= cols("any_match") + 1.0e-6)
        assert (cols("choices") >= 1).all()
    stats = read("readings")
    assert np.allclose(stats["outcomes"]["same_life_joint"]["on-prior_off"]["mean"], 0.0)
    d = arr("delivery")
    assert len(d["t"]) == 128
    assert (d["baseline_maxerr"] == 0).all()
    assert (d["source_after"] != d["source_alt"]).all()
    match = np.array(
        [np.flatnonzero((c["world"] == w) & (c["t"] == t))[0] for w, t in zip(d["world"], d["t"])]
    )
    dec = decode()
    predicted = digit(dec, d["slot"], d["pred"])
    assert np.array_equal(predicted[:, 0], c["guess"][match, 0])
    local = arr("local")
    ix = local["index"]
    assert (d["tag"][ix] == "drink").all() and len(ix) == 71
    np.testing.assert_array_equal(local["pred"][:, 0], d["pred"][ix, 0])
    y = digit(dec, d["slot"][ix], local["pred"])
    goal = d["after"][ix]
    p = d["before"][ix]
    assert (p + 1 != goal).all()
    rate = {}
    for j, k in enumerate(local["arms"]):
        rate[k] = {
            "goal": float((y[:, j] == goal[:, None]).mean()),
            "follows_vanilla": float((y[:, j] == p[:, None] + 1).mean()),
            "one_below": float((y[:, j] == goal[:, None] - 1).mean()),
            "held_n": int((y[:, j, 2:] == goal[:, None]).sum()),
        }
        np.testing.assert_allclose(rate[k]["goal"], read("local")["all"][k]["total"])
    out = dict(
        accuracy=con,
        conflict_n=int(no.sum()),
        local=rate,
        force_vs_saved_changed=int((predicted[:, 1] != c["guess"][match, arms.index("world_force")]).sum()),
        exact_source_effect=float((predicted[:, 1] != predicted[:, 2]).mean()),
        correct_forced_vs_wrong=float((predicted[:, 1] != predicted[:, 3]).mean()),
    )
    if (ROOT / "specific.npz").exists():
        z = arr("specific")
        np.testing.assert_array_equal(z["t"], c["t"])
        np.testing.assert_array_equal(z["world"], c["world"])
        out["mass_replication_mean_abs"] = np.abs(z["mass"][:, 0] - h["1800_without_blank"][pos]).mean(0)
    if (ROOT / "causal.npz").exists():
        z = arr("causal")
        assert np.array_equal(z["t"], c["t"]) and np.array_equal(z["w"], c["world"])
        assert np.isfinite(z["pred"]).all()
        out["legal_simulated_n"] = len(z["t"])
    save("verified", out)
    print(out)


if __name__ == "__main__":
    main()
