"""Check the saved paired predictions and the prespecified intervals without CUDA."""

from pathlib import Path
import numpy as np
import json
import sys

root = Path(__file__).resolve().parent


packed = dict(np.load(root / "paired.npz")) if "--full" not in sys.argv else {}


def read(name):
    subset = {k.split("__", 1)[1]: v for k, v in packed.items() if k.startswith(name + "__")}
    if subset:
        return subset
    return dict(np.load(root / (name + ".npz"), allow_pickle=False))


s = read("membership")
x = read("predictions")
r = read("physical")
a = read("actual_draws")
c = read("real_cases")
t = read("timing")
d = json.loads((root / "results.json").read_text())
arms = ["I1", "I2", "K1", "K2"]
seeds = [1801, 1802, 1803]
rng = np.random.default_rng(121812)
g = s["sets"]
world = s["world"]
h = world[g]
assert h.shape == (128, 32, 4) and (h == h[:, 0:1]).all() and np.unique(h).size == 512
assert (h >= 384).all()
assert (r["ix"] == g[:, 0]).all()
rows = s["rows"]
assert (
    (rows[:, 2] - rows[:, 1] >= 5).all()
    and (rows[:, 4] - rows[:, 3] >= 9).all()
    and (rows[:, 5] > rows[:, 4]).all()
)
assert np.all((rows[:, 3] == rows[:, 2]) | (rows[:, 3] - rows[:, 2] >= 5))
for seed in seeds:
    info = [json.loads((root / f"{arm}_{seed}.json").read_text()) for arm in arms]
    assert len(set(k["batch_hash"] for k in info)) == 1
    assert all(
        k["nparams"] == 93117
        and k["stats"][-1]["step"] == 2000
        and all(np.isfinite(e["grad"]) for e in k["stats"])
        for k in info
    )
np.testing.assert_array_equal(a["ix"], np.flatnonzero(s["narrow"]))
np.testing.assert_array_equal(a["ix"], c["ix"][:, 0])
assert (np.diff(np.sort(world[c["ix"]], 1), axis=1) > 0).all()
np.testing.assert_array_equal(a["mask"], s["change"][a["ix"]])
np.testing.assert_array_equal(world[a["ix"]], c["world"])
assert ((a["new"] != a["old"]) | ~a["mask"]).all()
for key in ("hit", "mse", "advantage"):
    np.testing.assert_array_equal(r["repeat_" + key], r["empty_" + key])
np.testing.assert_array_equal(x["post"], t["orig_after"])
np.testing.assert_allclose(x["real_post_mse"], t["orig_changed_loss"])
for k in ("both", "pre_post_retro", "balanced_both", "direct_both", "all_required"):
    assert (x[k] >= 0).all() and (x[k] <= 1).all()
for k in ["pre", "post"]:
    assert np.all(x["both"] <= x[k])
for k in ["both", "retro"]:
    assert np.all(x["pre_post_retro"] <= x[k])
assert np.all(x["all_required"] <= x["pre_post_retro"])
for i in [0, 1]:
    np.testing.assert_array_equal(x["key_related"][i], x["path_intact"][i])
for i in [0, 2]:
    np.testing.assert_array_equal(x["refine_related"][i], x["path_intact"][i])

unique, inv = np.unique(c["world"], return_inverse=True)
boot1 = rng.multinomial(128, np.ones(128) / 128, 10000)
boot2 = rng.multinomial(len(unique), np.ones(len(unique)) / len(unique), 10000)


def check(tag, y, real=False):
    means = y.reshape(4, 3, -1).mean(2, dtype=float)
    report = d[tag]
    np.testing.assert_allclose(report["seeds"], means, atol=1e-7)
    np.testing.assert_allclose(report["mean"], means.mean(1), atol=1e-7)
    if real:
        per_row = y.reshape(4, 3, len(inv), -1).astype(float).mean((1, 3))
        kernel = np.stack([np.bincount(inv.ravel(), weights=l0) for l0 in per_row])
        samples = (kernel @ boot2.T) / (np.bincount(inv.ravel()) @ boot2.T)
    else:
        kernel = y.reshape(4, 3, 128, -1).astype(float).mean((1, 3))
        samples = kernel @ boot1.T / 128
    np.testing.assert_allclose(np.quantile(samples, [0.025, 0.975], axis=1).T, report["ci"], atol=1e-7)
    for label, rpt in report["contrasts"].items():
        i, j = [arms.index(k) for k in label.split("-")]
        pair = samples[i] - samples[j]
        np.testing.assert_allclose(
            np.quantile(pair, [0.025, 0.975, 0.05 / 12, 1 - 0.05 / 12]),
            rpt["bounds"] + rpt["adjusted"],
            atol=1e-7,
        )
        np.testing.assert_allclose(means[i].mean() - means[j].mean(), rpt["d"], atol=1e-7)
    return 1


n = 0
for k, v in x.items():
    n += check(k, v, k.startswith("real_"))
    for tag, sub in [("treat", v[..., :2]), ("guard", v[..., 2:])]:
        if k + "_" + tag in d:
            n += check(k + "_" + tag, sub)
for k, v in t.items():
    if v.ndim == 3:
        n += check("timing_" + k, v, True)
    elif "timing_" + k + "_guard" in d:
        n += check("timing_" + k, v[..., :2])
        n += check("timing_" + k + "_guard", v[..., 2:])
    else:
        n += check("timing_" + k, v)


def collect(table, suffix):
    return np.array([[table[str(arm) + "_" + str(seed) + "_" + suffix] for seed in seeds] for arm in arms])


n += check("through_mse", collect(r, "natural_mse"))
np.testing.assert_allclose(
    collect(r, "natural_hit").sum((2, 3, 4)) / (2 * r["den"].sum()), d["through_hit"]["seeds"]
)
pre = collect(r, "pre_advantage") < 0
post = collect(r, "new_advantage") > 0
n += check("through_joint", pre & post)


def av(v):
    return (v * a["mask"][:, None]).sum(-1).mean(-1) / a["mask"].sum(-1)


pre = collect(a, "before_pred") == a["old"][:, None]
post = collect(a, "now_pred") == a["new"][:, None]
then = collect(a, "past_pred") == a["old"][:, None]
n += check("draw_joint", av(pre & post), True)
n += check("draw_complete", av(pre & post & then), True)
n += check("draw_now_new", av(post), True)
n += check(
    "draw_time_change", av((collect(a, "direct_bias_pred") == a["new"][:, None]).astype(float) - post), True
)
print(
    "Verified",
    n,
    "paired metrics with pointwise and adjusted intervals, membership, interventions, fits and native controls.",
)
