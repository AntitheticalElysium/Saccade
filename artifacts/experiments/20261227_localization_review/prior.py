"""One causal feature for judging whether the present estimate needs correction.
Offline diagnostic on the stored measurements only. No policy is trained.
"""

import numpy as np
import json
from pathlib import Path

H = Path(__file__).resolve().parent
S = H / "run"
A = set([*range(26, 48, 2), 48, *range(50, 95, 4)])
B = set([*range(25, 48, 2), *range(49, 94, 4)])
assert not A & B and len(A) == len(B) == 24


def read(index):
    samples = []
    for i in sorted(index):
        with np.load(S / f"comp-{i:02d}.npz") as z:
            ix = np.lexsort((z["kind"], z["scale"]))
            samples.append({k: z[k][ix] for k in ("kind", "scale", "hints", "loss", "travel", "error")})
    v = {k: np.stack([z[k] for z in samples]) for k in samples[0]}
    assert np.all(v["scale"] == v["scale"][0]) and np.all(v["kind"] == v["kind"][0])
    assert np.all(v["loss"] > 0)
    return v


def signals(data, active, corruption=None):
    x = data["hints"]
    if not active:
        return x
    y = data["loss"][:, :, 0, 0].astype(float)
    if corruption == "any":
        # Pair maps separated by twelve. Shuffle the cue types with no
        # map returning its own message.
        y = y.copy()
        rnd = np.random.default_rng(8014)
        for i in range(12):
            for j in range(3):
                ix = slice(j * 4, j * 4 + 4)
                order = rnd.permutation(4)
                y[i, ix], y[i + 12, ix] = y[i + 12, ix][order], y[i, ix][np.argsort(order)]
    elif corruption == "same":
        y = y.copy()
        for i in range(12):
            y[i], y[i + 12] = y[i + 12].copy(), y[i].copy()
    return np.concatenate([x, np.repeat(np.log(y)[:, :, None, None], 2, axis=2)], axis=-1)


def decide(train, test, active, how=None):
    prior = train["loss"][:, :, 0, 1:32].mean(-1)
    y = (prior[:, :, None] - train["loss"][:, :, [4, 8], 1:32].mean(-1)).ravel()
    Z = signals(train, active)
    x = Z.reshape(-1, Z.shape[-1])
    mu = x.mean(0)
    sd = x.std(0).clip(min=1.0e-6)
    r = (x - mu) / sd
    coef = np.linalg.solve(r.T @ r + np.eye(len(mu)), r.T @ (y - y.mean()))
    control = y.mean() + (signals(test, active, how) - mu) / sd @ coef
    return np.concatenate([np.zeros_like(control[:, :, :1]), control], axis=-1).argmax(-1) * 4, coef


def main():
    t = read(A)
    e = read(B)
    base, _ = decide(t, e, False)
    actual, coef = decide(t, e, True)
    scrambled, _ = decide(t, e, True, "any")
    matched, _ = decide(t, e, True, "same")
    temp = {**e, "loss": e["loss"].copy()}
    temp["loss"][:, :, :, 1:] = 33
    temp["loss"][:, :, 1:, 0] = 88
    np.testing.assert_array_equal(actual, decide(t, temp, True)[0])
    arms = dict(stay=np.zeros_like(actual), whole=base, observed=actual, swapped=scrambled, same_type=matched)
    grades = json.loads((H / "components.json").read_text())
    loss = e["loss"][:, :, :, 32:].astype(float).mean(-1)
    path = e["travel"]
    err = e["error"]
    good = (np.linalg.norm(err[..., :2], axis=3) < 0.25 - 1.0e-8) & (np.abs(err[..., 2]) * 20 < 5 - 1.0e-8)
    out = {"coefficient": coef}
    for ele, kind in enumerate(["clean", "xy", "turn", "both", "drift", "pooled"]):
        sl = (e["kind"][0] == ele) if ele < 4 else ((e["kind"][0] > 0) if ele == 4 else np.ones(12, bool))

        def take(source, n):
            return np.take_along_axis(source, arms[n][..., None], 2)[..., 0][:, sl]

        out[kind] = r = {}
        for arm in arms:

            def ci(q, ref=None):
                vals = q.mean(1)
                if arm in ("swapped", "same_type") or ref in ("swapped", "same_type"):
                    vals = vals.reshape(2, 12).mean(0)
                bs = np.random.default_rng(2712).integers(len(vals), size=(6000, len(vals)))
                return [vals.mean(), *np.quantile(vals[bs].mean(1), [0.025, 0.975])]

            v = r[arm] = dict(
                n=int(sl.sum() * len(B)),
                stay=ci(arms[arm][:, sl] == 0),
                path=ci(take(path, arm)),
                loss=ci(take(loss, arm)),
                pose=ci(take(good, arm)),
            )
            for ref in ["whole", "stay", "swapped", "same_type"] if arm == "observed" else []:
                for nm, x in [("path", path), ("loss", loss)]:
                    v[nm + "_saved_over_" + ref] = ci(take(x, ref) - take(x, arm), ref)
            if arm == "whole":
                for k in ("path", "loss"):
                    np.testing.assert_allclose(v[k][0], grades[kind][arm][k][0], atol=1.0e-8)
        print(
            kind,
            "mean path by arm",
            np.round([q["path"][0] for q in r.values()], 4),
            "saved",
            np.round(r["observed"]["path_saved_over_whole"], 4),
            "stayed",
            round(r["observed"]["stay"][0], 4),
        )
    (H / "prior.json").write_text(
        json.dumps(out, indent=1, allow_nan=False, default=lambda a: a.tolist()) + "\n"
    )


if __name__ == "__main__":
    main()
