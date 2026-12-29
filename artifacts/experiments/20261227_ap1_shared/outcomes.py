"""World-paired held-out forecast effects on Craftax.

All contrasts are at matched observations. The sampling unit contains both
worlds whose prior memories can be exchanged. Values are nats, with
positive contrasts indicating predictive benefit. This does not resample
training seeds or initial worlds.
"""

import json
import sys

import numpy as np

from forecast import D, REVIEW, R

sys.path.insert(0, str(REVIEW))
from paired import estimate
from forecast_metrics import groupset, native, ids, late


def gather(role, checkpoint, subset=None):
    suffix = f"{role}_{checkpoint}"
    directory = R / f"forecast_{suffix}"
    names = ["own", "other", "none", "life"]
    if not directory.exists() or (role in ("pilot", "old") and checkpoint in (1, 2) and subset is None):
        assert role in ("pilot", "old") and checkpoint in (1, 2)
        src = REVIEW / f"forecast_{'old' if role == 'old' else 'new'}_{checkpoint}.npz"
        with np.load(src) as hist:
            np.testing.assert_array_equal(hist["ids"], np.arange(144))
            assert hist["names"][:4].tolist() == names
            val = hist["values"][:, :4].astype(float)
        return np.arange(len(val)), val, dict(source=src.name)
    pairs = np.arange(72) if subset is None else np.asarray(subset)
    pieces, errors, ix = [], [], []
    for i in pairs:
        with np.load(directory / f"{i:02d}.npz") as f:
            np.testing.assert_array_equal(f["ids"], [i, i + 72])
            assert f["names"].tolist() == names
            ix.extend(f["ids"].tolist())
            pieces.extend(f["score"])
            errors.extend(f["checks"])
    ix = np.array(ix)
    past = np.array(errors, dtype=float)
    assert len(ix) == len(set(ix)) == 2 * len(pairs)
    assert np.isfinite(past).all() and past[:, 0].max() < 1e-4
    v = np.array(pieces, dtype=float)
    assert v.shape == (len(ix), 4, 2520, 2)
    assert np.isfinite(v).all()
    return (
        np.sort(ix),
        v[np.argsort(ix)],
        dict(
            source=directory.name,
            largest_world_mean_rebuild=past[:, 0].max(),
            mean_rebuild=past[:, 0].mean(),
            maximum_rebuild=past[:, 1].max(),
        ),
    )


def save(name, out):
    path = D / (name + ".json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, allow_nan=False, indent=1, default=lambda x: x.tolist()) + "\n")
    tmp.replace(path)


def verify():
    out = {}
    for role in ("old", "pilot"):
        i, v, info = gather(role, 2, np.linspace(0, 71, 4, dtype=int))
        j, old, _ = gather(role, 2)
        gpu, names, inds = native(2, role == "old")
        assert np.array_equal(j, inds) and np.array_equal(j, np.arange(144))
        record = out[role] = dict(info=info, ids=i, comparison={})
        for source, x in (("historical_cpu", old[i]), ("historical_cuda", gpu[i])):
            comp = record["comparison"][source] = {}
            for a in range(x.shape[1]):
                raw = v[:, a, :, :] - x[:, a, :, :]
                if a:
                    raw = v[:, 0, :, :] - x[:, 0, :, :] - raw
                comp[["own", "own_minus_other", "own_minus_none", "own_minus_life"][a]] = {
                    h: dict(
                        bias=raw[:, :, e].mean(),
                        late_bias=raw[:, :, e][late[i]].mean(),
                        mean_abs=np.abs(raw[:, :, e]).mean(),
                        corr=np.corrcoef(v[:, a, :, e].flatten(), x[:, a, :, e].flatten())[0, 1],
                    )
                    for e, h in enumerate(("reward", "continuation"))
                }
            print(role, source, {name: round(q["reward"]["late_bias"] * 1000, 5) for name, q in comp.items()})
    save("calibration", out)


def show(x):
    return "%.3f [%.3f, %.3f]" % tuple(1000 * np.array(x))


def compare(checkpoint, other, other_ck, subset=None):
    i, a, src = gather("new", checkpoint, subset)
    j, b, base = gather(other, other_ck)
    np.testing.assert_array_equal(j, np.arange(144))
    b = b[i]
    assert a.shape == b.shape
    out = dict(checkpoint=checkpoint, reference=other, reference_age=other_ck, ids=i, new=src, baseline=base)
    for h, metric in enumerate(("reward", "continuation")):
        own, wrong, none, current = a[..., h].transpose(1, 0, 2)
        old, swap0, off0, life0 = b[..., h].transpose(1, 0, 2)
        values = dict(
            nll=-own,
            reference_nll=-old,
            better=own - old,
            foreign_cost=own - wrong,
            off_cost=own - none,
            single_life_cost=own - current,
            wrong_over_empty=wrong - none,
            baseline_foreign_cost=old - swap0,
            baseline_off_cost=old - off0,
            baseline_single_life_cost=old - life0,
            extra_foreign=(own - wrong) - (old - swap0),
            extra_off=(own - none) - (old - off0),
            extra_single_life=(own - current) - (old - life0),
        )
        results = out[metric] = {}
        for key, mask in groupset.items():
            on = mask[i]
            m = ids[i][on]
            if not m.size:
                continue
            stats = estimate([x[on] for x in values.values()], m)
            results[key] = dict(
                n=int(on.sum()),
                worlds=int(on.any(1).sum()),
                pairs=int(len(np.unique(m))),
                **dict(zip(values, stats)),
            )
        for key in ("all", "late", "late_awake", "late_asleep", "woken_unpaid"):
            if key in results:
                print(
                    metric,
                    key,
                    *(
                        show(results[key][k])
                        for k in ("nll", "better", "foreign_cost", "off_cost", "single_life_cost")
                    ),
                )
    name = f"outcomes_{checkpoint}_{other}_{other_ck}"
    save(name + ("" if len(i) == 144 else f"_{len(i)}"), out)


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        verify()
    else:
        ck = int(sys.argv[1])
        pair = None if len(sys.argv) < 5 else np.linspace(0, 71, int(sys.argv[4]), dtype=int)
        compare(ck, sys.argv[2], int(sys.argv[3]), pair)
