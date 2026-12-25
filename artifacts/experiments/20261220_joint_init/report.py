"""Paired whole-world evaluation. Positive means copy improved for rows under advantage."""

from pathlib import Path
import json, numpy as np

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
W = 96
A = ("copy", "independent", "absent")
BOOT = np.random.default_rng(911218).multinomial(W, np.full(W, 1 / W), 10000)


def load(name):
    z = [dict(np.load(RUN / f"{name}_test{j}.npz")) for j in range(12)]
    x = {k: np.concatenate([r[k] for r in z]) for k in z[0]}
    assert (x["worlds"] == np.arange(576, 672)).all()
    for k, v in x.items():
        if k != "credit":
            assert np.isfinite(v).all(), k
    assert np.allclose(x["prob"].sum(-1), 1, atol=2e-5)
    return x


def totals(x, mask=None):
    x = np.asarray(x, float)
    if mask is None:
        mask = np.isfinite(x)
    good = np.broadcast_to(mask, x.shape)
    assert np.isfinite(x[good]).all()
    total = lambda z: z.reshape(W, -1).sum(1, dtype=float)
    return np.stack([total(np.where(good, x, 0)), total(good)], 1)


def roll(r):
    n, y = r[:, 1], r[:, 0]
    den = np.r_[n.sum(), BOOT @ n]
    assert den[0] > 0
    # Rare descriptive subgroups may be absent in a whole-world resample.
    return np.divide(np.r_[y.sum(), BOOT @ y], den, out=np.full(len(den), np.nan), where=den > 0)


def ci(y, alpha=0.05):
    return [float(y[0]), *np.nanquantile(y[1:], [alpha / 2, 1 - alpha / 2]).tolist()]


def main_metrics(x):
    c = x["coarse"]
    dose = np.load(ROOT / "opportunities.npz")
    assert np.array_equal(dose["worlds"][72:], x["worlds"])
    assert np.array_equal(dose["first"][72:], x["first"])
    assert np.array_equal(dose["onset"][72:], x["onset"])
    d = dict(
        periphery=totals(c),
        fine=totals(x["fine"]),
        flow=totals(x["flow"]),
        returns=totals(c, x["returns"]),
        witness=totals(c, x["changes"]),
        sleep_onset=totals(c, x["onset"][..., None]),
        joint=totals(x["joint"], ~x["first"]),
        joint_changed=totals(x["joint"], (x["reward"] != 0) & ~x["first"]),
        joint_died=totals(x["joint"], x["done"] & ~x["first"]),
        gaze_visual=totals(x["credit"][:, :, 0, 1]),
        gaze_outcome=totals(x["credit"][:, :, 0, 0]),
    )
    for k in ["drink", "cow"]:
        d[k + "_strict"] = totals(c[..., 65 if k == "drink" else 64], dose[k][72:] > 0)
    return d


def local(x):
    first = x["first"]
    allowed = ~first.reshape(W, 16, 32)[:, :, 1:].reshape(W, -1)
    v = x["belief"]
    y = x["physical"]
    probe = np.arange(512) % 128 >= 96
    ret = x["returns"][:, probe]
    assert np.array_equal(y[:, :, 0], x["coarse"][:, probe])
    cr = x["credit"]
    d = {}
    for j, k in enumerate(["drop", "rotate", "empty"], 1):
        diff = v[:, :, 0] - v[:, :, j]
        d[k + "_outcome_gain"] = totals(diff, allowed)
        d[k + "_belief_mse"] = totals(x["belief_drift"][:, :, j - 1])
        d[k + "_eye_tv"] = totals(x["eye_tv"][:, :, j - 1], x["eye_valid"] > 0)
        d[k + "_eye_top_changed"] = totals(x["eye_top"][:, :, j - 1], x["eye_valid"] > 0)
        if j <= 2:
            d[k + "_return_gain"] = totals(y[:, :, j] - y[:, :, 0], ret)
            d[k + "_return_mse"] = totals(y[:, :, j], ret)
            d[k + "_periphery_gain"] = totals(y[:, :, j] - y[:, :, 0])
        label = k if j < 3 else "uniform"
        d[label + "_gaze_visual"] = totals(cr[:, :, 0, 1] - cr[:, :, j, 1])
        d[label + "_gaze_outcome"] = totals(cr[:, :, 0, 0] - cr[:, :, j, 0])
        d[label + "_gaze_switch"] = totals(
            x["options"][:, :, 0] != x["options"][:, :, j], np.isfinite(cr[:, :, 0, 1])
        )
    d["probe_return"] = totals(y[:, :, 0], ret)
    d["probe_periphery"] = totals(y[:, :, 0])
    for who in ["belief", "eye"]:
        weights = x[who + "_att"].sum(1)
        cases = x[who + "_valid"].sum(1)
        for j, k in enumerate(["on", "drop", "rotate"]):
            for i, name in enumerate(["nonempty", "same_action", "old", "previous_life", "uniform_action"]):
                d[who + "_" + k + "_" + name] = np.stack([weights[:, j, :, i].mean(1), cases], 1)
    return d


def summary(m):
    return {
        k: dict(n=int(r[:, 1].sum()), worlds=int((r[:, 1] > 0).sum()), est=ci(roll(r))) for k, r in m.items()
    }


def score():
    out = {}
    pack = {}
    metrics = {}
    prev = None
    for arm in A:
        x = load(arm)
        if prev is None:
            prev = x
        else:
            for k in ["first", "worlds", "onset", "changes", "returns", "done", "life", "reward"]:
                assert np.array_equal(prev[k], x[k]), k
            assert np.array_equal(np.isfinite(prev["credit"]), np.isfinite(x["credit"]))
        # All primaries and every sampled live target stay exactly as first observed.
        main = main_metrics(x)
        exact = [dict(np.load(RUN / f"{arm}_paired{j}.npz")) for j in range(12)]
        paired = {k: np.concatenate([v[k] for v in exact]) for k in exact[0]}
        np.testing.assert_array_equal(x["options"][:, :, [0, 3]], paired["options"][:, :, [0, 3]])
        np.testing.assert_allclose(
            x["credit"][:, :, [0, 3]], paired["credit"][:, :, [0, 3]], atol=1e-5, rtol=1e-5
        )
        replay_audit = dict(
            original_error_max=float(x["eye_error"].max()),
            replayed_error_max=float(paired["eye_error"].max()),
            revised_options=int(((paired["options"] != x["options"]) & np.isfinite(x["credit"][..., 0])).sum()),
            max_score_delta=float(np.nanmax(abs(x["credit"][:, :, [0, 3]] - paired["credit"][:, :, [0, 3]]))),
        )
        x.update(paired)
        assert x["eye_error"].max() == 0
        for k, v in main_metrics(x).items():
            np.testing.assert_allclose(v, main[k], atol=1e-5, rtol=1e-5)
        d = local(x)
        d["changed_look_vs_copy"] = totals(prev["choice"] != x["choice"], ~x["first"])
        d["tv_vs_copy"] = totals(0.5 * np.abs(prev["prob"] - x["prob"]).sum(2), ~x["first"])
        out[arm] = dict(
            replay_audit=replay_audit,
            outcomes=summary(main),
            interventions=summary(d),
            replay_max=float(x["drift"].max()),
            eye_max=float(x["eye_error"].max()),
        )
        pack.update({f"{arm}_{k}": v for k, v in dict(**main, **d).items()})
        metrics[arm] = main
        if arm == "absent":
            for k in ("drop", "rotate"):
                for field in ("outcome_gain", "return_gain", "eye_tv", "gaze_switch"):
                    assert (d[k + "_" + field][:, 0] == 0).all()
        if arm != "copy":
            paired = {}
            for k, v in main.items():
                alpha = 0.025 if k in ["returns", "joint"] else 0.05
                a = roll(metrics["copy"][k])
                value = roll(v)
                higher = k.startswith(("joint", "gaze"))
                paired[k] = dict(
                    advantage=ci((a - value) * (1 if higher else -1), alpha), confidence=100 * (1 - alpha)
                )
                if not higher:
                    paired[k]["pct_error_change"] = ci(100 * (a / value - 1), alpha)
            out[arm]["comparison_to_copy"] = paired
        del x
    out["fit"] = {}
    for arm in A:
        f = json.loads((ROOT / f"fit_{arm}.json").read_text())
        rec = f["updates"]
        assert len(rec) == 144
        out["fit"][arm] = dict(
            updates=len(rec),
            drift=f["drift"],
            overlap=f["overlap"],
            sites=sum(d.get("sites", 0) for d in rec),
            mean={k: float(np.mean([q[k] for q in rec if k in q])) for k in rec[-1]},
            peak=max(q["peak"] for q in rec),
            nonzero_steps={k: sum(abs(d.get(k, 0)) > 0 for d in rec) for k in rec[-1] if k.startswith("grad_")},
        )
    np.savez_compressed(ROOT / "world_pairs.npz", **pack)
    (ROOT / "integrated.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    for a in A[1:]:
        print(
            a,
            {
                k: v["advantage"]
                for k, v in out[a]["comparison_to_copy"].items()
                if k in ("returns", "flow", "joint", "joint_died")
            },
        )


if __name__ == "__main__":
    score()
