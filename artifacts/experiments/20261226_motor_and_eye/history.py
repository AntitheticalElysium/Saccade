"""Recount the old controls from their own trials, preserving the paired simulation tapes."""

from pathlib import Path
import numpy as np, json
from scipy.special import softmax

D = Path(__file__).resolve().parent
small = D.parent / "20261220_layer_look" / "run"
AW = D.parent / "20261220_aw1_campaign"
old = D.parent / "20261217_active_recollection" / "run"


def ci(x):
    return [x[0], *np.quantile(x[1:], [0.025, 0.975])]


def draw(a, b=None):
    rng = np.random.default_rng(45536)
    n = len(a)
    w = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), 5000)])

    def value(d):
        tt = w @ d.astype(float)
        return tt[:, 0] / tt[:, 1]

    return ci(value(a) if b is None else value(a) - value(b))


def original():
    rows = np.load(old / "sites_dev.npz")["rows"]
    ep, t, role, visit, expert, act, done, changed, dark, length = rows.T
    valid = ((role & 1) > 0) & (expert > 0)
    pay = (role & 1) > 0
    z = np.load(small / "decisions.npz")
    p = z["prior"].astype(float)
    f = z["branch"].astype(float)
    true = np.load(old / "action.npz")["y"].mean(-1)
    acc = lambda z: (z.argmax(-1) == act[None, :, None]).astype(float)
    log = lambda z: np.log(np.take_along_axis(z, act[None, :, None, None], axis=-1)[..., 0].clip(1e-30))
    got = lambda z: np.einsum("swta,wa->swt", z, true)
    out = {}
    for k, g in [("matched", "on"), ("wrong", "wrong"), ("constant", "mean"), ("trained_constant", "on")]:
        name = "control" if k == "trained_constant" else "intent"
        q = np.stack(
            [
                softmax(np.load(small / f"{name}{seed}_scores.npz")[g].astype(float).sum(-1) / 0.125, axis=-1)
                for seed in (9217, 9218, 9219)
            ]
        )
        if k == "matched":
            master = q
        for label, fn, on in [("acc", acc, valid), ("logp", log, valid), ("reward", got, pay)]:
            delta = (
                np.sum((fn(f) - fn(p[:, :, None])) * q, 2)[:, on] if k == "matched" else np.sum(fn(f) * (master - q), 2)[:, on]
            )
            out[label + "_" + k] = dict(
                n=delta.shape[1], fits=delta.mean(1), effect=draw(np.column_stack([delta.mean(0), np.ones(delta.shape[1])]))
            )
        if k == "matched":
            reg = log(z["recorded"][:, :, None])[:, :, 0] - log(p[:, :, None])[:, :, 0]
            out["recorded"] = draw(np.column_stack([reg[:, valid].mean(0), np.ones(valid.sum())]))
    return out


def big():
    out = {}
    a, b, c = [np.load(AW / (k + ".npz")) for k in ("motor_games", "second_games", "pooled_games")]
    for tag in ["post", "prior", "revise"]:
        k = tag + "__discounted"
        np.testing.assert_allclose(a[k] + b[k], c[k], atol=1e-6)
        out[tag] = draw(c[k])
    out["return_difference"] = draw(c["revise__discounted"], c["post__discounted"])
    for report, metric, arms in [
        ("motor_samples", "imitate_1", ["revise", "post", "prior"]),
        ("ramp_games", "discounted", ["00", "10", "01", "11"]),
        ("ramp_samples", "imitate_1", ["00", "10", "01", "11"]),
        ("cross_games", "discounted", ["00", "10", "01", "11"]),
    ]:
        y = np.load(AW / (report + ".npz"))
        out[report] = {}
        for tag in arms:
            z = y[f"{tag}__{metric}"]
            out[report][tag] = dict(value=draw(z), n=z[:, 1].sum(), gap=draw(z, y[f"{arms[0]}__{metric}"]))
    q = np.load(AW / "full_choices.npz")
    for tag in ("10", "11"):
        out["pre_" + tag] = {n: draw(q[f"{tag}__{n}"]) for n in ["value_swap", "tv_swap", "swapped_modal_change"]}
    return out


if __name__ == "__main__":
    result = dict(live=big(), small=original())
    print(result["live"]["return_difference"], result["small"]["logp_matched"])
    (D / "history.json").write_text(json.dumps(result, indent=1, allow_nan=False, default=lambda a: a.tolist()) + "\n")
