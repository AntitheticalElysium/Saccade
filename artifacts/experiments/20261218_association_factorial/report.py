"""Episode-level resampling. Test model means and within-world paired contrasts."""

from pathlib import Path
import numpy as np
import json

ROOT = Path(__file__).resolve().parent
ARMS = ["I1", "I2", "K1", "K2"]
SEEDS = [1801, 1802, 1803]
meta = dict(np.load(ROOT / "membership.npz"))
sets = meta["sets"]
pred = dict(np.load(ROOT / "predictions.npz"))
phys = dict(np.load(ROOT / "physical.npz"))
cases = dict(np.load(ROOT / "real_cases.npz"))
world = cases["world"]
groups, rep = np.unique(world, return_inverse=True)
rng = np.random.default_rng(121812)
boot = {n: rng.multinomial(n, np.full(n, 1 / n), size=10000) for n in [len(sets), len(groups)]}


def pack(y, subset=None, real=False, weighted=False):
    # 4 models, 3 seeds, clusters, observations, slots.
    y = y.astype(float)
    assert y.shape[:2] == (4, 3)
    if real:
        y = y.reshape(4, 3, len(rep), -1).mean(-1)
        # Each occurrence has equal weight but is resampled as a block with its world.
        x = np.stack([np.bincount(rep.ravel(), weights=val) for val in y.reshape(-1, len(rep))]).reshape(
            4, 3, -1
        )
        den = np.bincount(rep.ravel())
    elif weighted:
        x = y.reshape(4, 3, len(sets), -1).sum(-1)
        den = subset.reshape(len(sets), -1).sum(-1)
    elif subset is None:
        x = y.reshape(4, 3, len(sets), -1).mean(-1)
        den = np.ones(len(sets))
    else:
        x = (y * subset).reshape(4, 3, len(sets), -1).sum(-1)
        den = subset.reshape(len(sets), -1).sum(-1)
    means = x.sum(-1) / den.sum()
    m = means.mean(1)
    n = len(den)
    samples = (boot[n] @ x.mean(1).T) / (boot[n] @ den)[:, None]
    conf = np.quantile(samples, [0.025, 0.975], axis=0).T
    diffs = {}
    for i, j in [(1, 0), (2, 0), (3, 0), (2, 1), (3, 1), (3, 2)]:
        dx = samples[:, i] - samples[:, j]
        diffs[ARMS[i] + "-" + ARMS[j]] = dict(
            d=m[i] - m[j],
            bounds=np.quantile(dx, [0.025, 0.975]),
            adjusted=np.quantile(dx, [0.05 / 12, 1 - 0.05 / 12]),
            relative=np.quantile(dx / np.maximum(samples[:, j], 1e-12), [0.025, 0.975])
            if m[j] > 0.00001
            else None,
        )
    return dict(mean=m, ci=conf, seeds=means, contrasts=diffs)


def main():
    out = {}
    assert np.array_equal(phys["ix"], sets[:, 0])
    meta0 = meta["rows"][sets]
    # Cross-life here refers to the original BC encounter and subsequent cue.
    later = meta0[:, :, :, 7] != meta0[:, :, :, 8]
    for key, x in pred.items():
        if key.startswith("real_"):
            out[key] = pack(x, real=True)
            continue
        out[key] = pack(x)
        if key in ("nat_mse", "nat_old_mse", "nat_near", "nat_removed", "direct_a", "direct_b", "old_b"):
            out[key + "_life"] = pack(x, later)
            out[key + "_same"] = pack(x, ~later)
        if key in (
            "pre",
            "post",
            "both",
            "retro",
            "pre_post_retro",
            "balanced_both",
            "direct_new",
            "direct_old",
            "direct_both",
            "all_required",
            "pre_four",
            "post_four",
            "old_four",
            "retain_A",
            "key_related",
            "key_irrelevant",
            "refine_related",
            "refine_irrelevant",
            "intact_choice",
            "path_intact",
        ):
            out[key + "_treat"] = pack(x[..., :2])
            out[key + "_guard"] = pack(x[..., 2:])
    out["_info"] = dict(
        groups=len(sets),
        worlds=len(np.unique(meta["world"][sets])),
        draws=sets.size,
        unique=len(np.unique(sets)),
        cross_life=later.sum(),
        changed=len(world),
        changed_worlds=len(groups),
        all=len(meta["rows"]),
    )

    def matrix(key):
        return np.stack([[phys[f"{a}_{s}_{key}"] for s in SEEDS] for a in ARMS])

    out["through_mse"] = pack(matrix("natural_mse"))
    out["through_hit"] = pack(
        matrix("natural_hit"),
        np.broadcast_to(phys["den"][:, :, None], phys["empty_hit"].shape),
        weighted=True,
    )
    early = matrix("pre_advantage") < 0
    new = matrix("new_advantage") > 0
    for k, v in dict(pre=early, post=new, joint=early & new).items():
        out["through_" + k] = pack(v)
    out["_anchors"] = {}
    for k in ("early", "empty", "wrong", "supplied"):
        out["_anchors"][k] = {
            "mse": phys[k + "_mse"].mean(),
            "rate": phys[k + "_hit"].sum() / phys["den"].sum() / phys[k + "_hit"].shape[-1],
        }
    if (ROOT / "timing.npz").exists():
        t = dict(np.load(ROOT / "timing.npz"))
        np.testing.assert_allclose(t["orig_after"], pred["post"])
        np.testing.assert_allclose(t["orig_real"], pred["nat_mse"])
        np.testing.assert_allclose(t["orig_changed_loss"], pred["real_post_mse"])
        for k, v in t.items():
            if "_changed_" in k:
                out["timing_" + k] = pack(v, real=True)
            elif k.endswith(("_real", "_empty_history")):
                out["timing_" + k] = pack(v)
            else:
                out["timing_" + k] = pack(v[..., :2])
                out["timing_" + k + "_guard"] = pack(v[..., 2:])
        out["_conditional"] = {
            q: (
                t[q + "_direct_and_indirect"][..., :2].mean((1, 2, 3, 4))
                / t["direct_available"][..., :2].mean((1, 2, 3, 4))
            )
            for q in ("orig", "swap", "direct", "delete")
        }
        for q in ("swap", "direct", "delete"):
            for e in ("before", "after", "retro", "joint", "triple"):
                out[q + "_effect_" + e] = pack(t[q + "_" + e][..., :2] - t["orig_" + e][..., :2])
        for q in ("swap", "direct"):
            for e in ("real", "empty_history"):
                out[q + "_effect_" + e] = pack(t[q + "_" + e] - t["orig_" + e])
            for e in ("post", "loss", "historical", "both"):
                out[q + "_effect_changed_" + e] = pack(
                    t[q + "_changed_" + e] - t["orig_changed_" + e], real=True
                )
    if (ROOT / "actual_draws.npz").exists():
        y = dict(np.load(ROOT / "actual_draws.npz"))
        assert np.array_equal(y["ix"], cases["ix"][:, 0])

        def mean(x):
            return (x * y["mask"][:, None]).sum(-1).mean(-1) / y["mask"].sum(-1)

        def collect(tag):
            p = y[tag + "_pred"]
            return [mean(p == y["new"][:, None]), mean(p == y["old"][:, None]), mean(y[tag + "_loss"])]

        out["_real_anchors"] = {
            k: np.array(collect(k)).mean(1) for k in ["empty", "supplied_old", "supplied_new"]
        }
        for j in ("before", "now", "past", "direct_bias"):
            z = np.array([[collect(f"{a}_{s}_{j}") for s in SEEDS] for a in ARMS])
            for k, d in enumerate(["new", "old", "loss"]):
                out["draw_" + j + "_" + d] = pack(z[:, :, k], real=True)

        def hard(j):
            return np.stack([[y[f"{a}_{s}_{j}_pred"] for s in SEEDS] for a in ARMS])

        before = hard("before")
        now = hard("now")
        hist = hard("past")
        out["draw_joint"] = pack(mean((before == y["old"][:, None]) & (now == y["new"][:, None])), real=True)
        out["draw_complete"] = pack(
            mean((before == y["old"][:, None]) & (now == y["new"][:, None]) & (hist == y["old"][:, None])),
            real=True,
        )
        out["draw_gain"] = pack(
            mean((now == y["new"][:, None]).astype(float) - (before == y["new"][:, None])), real=True
        )
        out["draw_time_change"] = pack(
            mean((hard("direct_bias") == y["new"][:, None]).astype(float) - (now == y["new"][:, None])),
            real=True,
        )
    (ROOT / "results.json").write_text(
        json.dumps(out, default=lambda v: v.tolist(), allow_nan=False, indent=1) + "\n"
    )
    print(out["_info"])
    for k in ("nat_mse", "both_treat", "through_mse", "real_both", "draw_joint", "timing_direct_joint"):
        if k in out:
            print(k, out[k]["mean"])


if __name__ == "__main__":
    main()
