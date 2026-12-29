"""Sensitivity checks after the response of the eye to recall alone was small.

Reuse the 49 counterfactual outcomes on the intact predictor. Only vary the
distribution used to select one. A blank input is an intervention, not a
different trained architecture.
"""

from eye_route import sample, observe, make_eye, history
from forecast import R, D, REVIEW, setup
import json, sys, gc
import numpy as np


def measure(age, n):
    p, _ = setup("new", age)
    from paired import estimate

    torch = p.torch
    m, cfg = p.load()
    e = torch.load(p.snap, weights_only=False, map_location="cpu", mmap=True)["fixation_controller"]
    assert e["served_version"]
    where = make_eye(p, m, e)
    info = dict(np.load(REVIEW / "craftax_metadata.npz"))
    fields = ("recall", "prior", "stale8", "record", "both", "candidate")
    alt = make_eye(p, m, dict(e, published=e["candidate"], served_version=e["version"]))
    by = []
    with torch.no_grad():
        for i in np.linspace(0, 143, n, dtype=int):
            raw = dict(np.load(R / f"route_{age}_{n}" / f"{i:03d}.npz"))
            np.testing.assert_array_equal(raw["t"], sample(info, i)[0])
            streams = observe(p, m, cfg, int(i))
            actual = history(p, m, cfg, streams, False)[0]
            stale = actual.roll(8, dims=1)
            no_mem = torch.zeros_like(actual)
            clear = streams | {"after_record": torch.zeros_like(streams["after_record"])}
            pp = []
            for u, t0 in enumerate(raw["t"]):
                t = int(t0)
                assert not streams["c"]["first"][0, t - 7 : t + 1].any()
                seed = 1742 * int(i) + t
                factual = where(streams, t, [actual], seed).numpy()
                np.testing.assert_allclose(factual, raw["prob"][u, 0], rtol=0, atol=1.0e-7)
                a = [
                    raw["prob"][u, 1],
                    where(streams, t, [no_mem], seed).numpy(),
                    where(streams, t, [stale], seed).numpy(),
                    where(clear, t, [actual], seed).numpy(),
                    where(clear, t, [no_mem], seed).numpy(),
                    alt(streams, t, [actual], seed).numpy(),
                ]
                pp.append(a)
            by.append(
                dict(
                    world=np.full(len(pp), i),
                    arm=np.stack(pp),
                    base=raw["prob"][:, 0],
                    mask=raw["mask"],
                    utility=raw["score"][:, 0, 0].sum(-1),
                )
            )
            del streams, actual, clear, stale, no_mem
            gc.collect()
            p.note("context", age, i)
    v = {k: np.concatenate([z[k] for z in by]) for k in by[0]}
    arm = v["arm"].astype(float)
    base = v["base"][:, None].astype(float)
    arm /= arm.sum(-1, keepdims=True)
    base /= base.sum(-1, keepdims=True)
    scores = dict(
        tv=np.abs(base - arm).sum(-1) / 2,
        change=(base.argmax(-1) != arm.argmax(-1)).astype(float),
        value=((base - arm) * v["utility"][:, None]).sum(-1),
    )
    results = {"age": age, "serving": e["served_version"], "candidate": e["version"]}
    for j, key in enumerate(("uniform", "changed", "hit", "end", "any")):
        on = v["mask"][:, j] if j < 4 else v["world"] >= 0
        d = results[key] = {"n": int(on.sum())}
        for k, z in enumerate(fields):
            d[z] = dict(zip(scores, estimate([y[on, k] for y in scores.values()], v["world"][on])))
            if key == "uniform":
                print(z, d[z])
    (D / f"context_{age}_{n}.json").write_text(json.dumps(results, indent=1, default=lambda a: a.tolist()) + "\n")


if __name__ == "__main__":
    measure(*map(int, sys.argv[1:]))
