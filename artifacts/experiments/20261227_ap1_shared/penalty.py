"""Diagnostic field edits in the recipient's own past, retaining every other row and belief."""

import gc, sys
from unittest.mock import patch
import numpy as np
from forecast import R, REVIEW, setup
from outcomes import save
from design import meta
from paired import estimate

BINS = (1, 3, 4, 5)
KINDS = ("joint", "keys_only", "values_only")


def events():
    z = np.load(REVIEW / "contacts.npz")["attacks"]
    c = dict(np.load(REVIEW / "craftax_metadata.npz"))
    mag = meta()["zombie_damage"].astype(int)
    t = c["clock"].astype(int)
    clean = (
        (z == 1)
        & ~c["sleep"]
        & (c["health"] > 5)
        & (c["new_ach"] == 0)
        & (np.abs(c["reward"] + 0.1 * mag[:, None]) < 1.0e-5)
    )
    assert not c["death"][clean].any()
    active = np.isin(mag, BINS)[:, None] & clean
    count = np.array([np.searchsorted(v[m], v // 64 * 64) for v, m in zip(t, active)])
    older = np.array([np.searchsorted(v[m], v) for v, m in zip(c["life"], active)])
    scored = active & (count > 0) & (t + 1 >= 1265)
    masks = dict(
        late=scored,
        earlier_life=scored & (older >= count),
        same_life_available=scored & (older < count),
        no_exposure=active & (count == 0),
        # Only worlds with at least one intervention were run. The rest
        # cannot provide a negative control by having a default zero.
        none_readable=(count == 0) & active.any(1, keepdims=True),
        early=active & (count > 0) & (t + 1 < 1265),
        later_control=(t + 1 >= 1265) & (count > 0) & (z == 0) & ~c["sleep"],
        sleep=(t + 1 >= 1265) & (count > 0) & c["sleep"],
    )
    assert [m.sum() for m in list(masks.values())[:4]] == [463, 274, 189, 88]
    return c, mag, active, masks


def compute(age, n=71):
    p, x = setup("new", age)
    from amount import forecast

    w, cfg = p.load()
    torch = p.torch
    a = w.belief.recollection
    f = w.denoiser.place.fields
    c, mag, active, masks = events()
    assert all(f.on[list(f.moments).index(name)] for name in ("came", "surprised", "executed"))
    base = R / f"penalty_{age}"
    base.mkdir(exist_ok=True)
    bins = w.outcome.bin_of(-0.1 * torch.arange(6))
    assert bins.unique().numel() == 6
    with torch.no_grad():
        for i in np.flatnonzero(active.any(1))[:n]:
            path = base / f"{i:03d}.npz"
            if path.exists():
                continue
            original = p.TRAIN.live
            saved = []

            def capture(*args, **kw):
                result = original(*args, **kw)
                saved.append(result)
                return result

            with patch.object(p.TRAIN, "live", capture):
                ev = x.prep(w, cfg, int(i))
            assert len(saved) == 1
            before, _, st = saved.pop()
            codes, valid = st.split(f, slice(0, st.t))
            basepred, raw = forecast(w, ev, ev, bins)
            refgap = np.abs(raw - ev["base"][:, 0])
            assert refgap.mean() < 0.0001
            physical = c["clock"][i, active[i]].astype(int)
            at = physical + cfg["data"]["context_prefix"]
            index = physical + 1
            truth = ev["c"]["reward"][:, index]
            term = ev["c"]["terminated"][:, index]
            assert len(at) > 0 and not term.any() and (abs(truth + 0.1 * float(mag[i])) < 1.0e-5).all()
            for k in ("came", "surprised", "executed"):
                assert valid[k][0, at].all()
            torch.testing.assert_close(codes["came"][:, at, 0], p.M.SYMLOG(truth).half(), atol=0, rtol=0)
            nominal = w.outcome.surprise(before[:, index], truth, term)
            torch.testing.assert_close(codes["surprised"][:, at].float(), nominal.float(), atol=0.001, rtol=0.001)
            key = ev["theta"]["key"]
            val = ev["theta"]["values"]
            whole = f.whole(codes, valid)
            torch.testing.assert_close(f.moment(codes, valid, whole), key, atol=0, rtol=0)
            torch.testing.assert_close(a.view(whole), val, atol=0, rtol=0)
            scores = []
            rivals = []
            for candidate in BINS:
                if candidate == mag[i]:
                    continue
                rivals.append(candidate)
                reward = torch.full_like(truth, -0.1 * candidate)
                others = dict(codes, came=codes["came"].clone(), surprised=codes["surprised"].clone())
                others["came"][:, at, 0] = p.M.SYMLOG(reward).half()
                others["surprised"][:, at] = w.outcome.surprise(before[:, index], reward, term).half()
                z = f.whole(others, valid)
                newkey = f.moment(others, valid, z)
                newval = a.view(z)
                unchanged = torch.ones(st.t, dtype=torch.bool)
                unchanged[at] = False
                assert torch.equal(newkey[:, unchanged], key[:, unchanged])
                assert torch.equal(newval[:, unchanged], val[:, unchanged])
                measured = []
                for mode in KINDS:
                    changed = dict(
                        key=key if mode == "values_only" else newkey,
                        values=val if mode == "keys_only" else newval,
                    )
                    alt, s = forecast(w, ev, {"theta": changed}, bins)
                    np.testing.assert_array_equal(
                        alt[masks["none_readable"][i]], basepred[masks["none_readable"][i]]
                    )
                    np.testing.assert_array_equal(s[masks["none_readable"][i]], raw[masks["none_readable"][i]])
                    dif = (basepred - alt).astype(float)
                    shift = dif[:, mag[i]] - dif[:, candidate]
                    measured.append(np.column_stack([shift, raw - s]))
                scores.append(np.stack(measured))
            results = np.stack(scores)
            assert np.isfinite(results).all() and len(rivals) == 3
            with path.with_suffix(".tmp").open("wb") as fd:
                np.savez_compressed(
                    fd, mean=results.mean(0), rivals=rivals, sub=results[:, :, active[i]], rows=at
                )
            path.with_suffix(".tmp").replace(path)
            p.note("edit", int(i), len(at), np.mean(results[:, 0, :, 0]))
            del others, z, newkey, newval, changed, before, st, codes, whole, ev, valid
            gc.collect()
    assert not torch.cuda.is_initialized()


def report(age):
    c, mag, active, masks = events()
    ids = np.broadcast_to(np.arange(144)[:, None], active.shape)
    valid = np.flatnonzero(active.any(1))
    d = np.zeros((len(KINDS), 144, 2520, 2))
    combos = {n: [] for n in ("lower", "higher")}
    for i in valid:
        with np.load(R / f"penalty_{age}/{i:03d}.npz") as r:
            assert sorted(r["rivals"]) == [j for j in BINS if j != mag[i]]
            d[:, i] = r["mean"]
            on = masks["late"][i, active[i]]
            if not on.any():
                continue
            for name, keep in [("lower", r["rivals"] < mag[i]), ("higher", r["rivals"] > mag[i])]:
                if keep.any():
                    combos[name].append((i, r["sub"][keep, 0][:, on].mean(0)))
    assert not np.any(d[:, masks["none_readable"]])
    out = dict(
        age=age,
        worlds=len(valid),
        edits=active.sum(),
        cohorts={},
        controls=dict(
            omitted_worlds=len(c["reward"]) - len(valid),
            untested_rows=(len(c["reward"]) - len(valid)) * active.shape[1],
            checked_rows=masks["none_readable"].sum(),
            checked_early_attacks=masks["no_exposure"].sum(),
            readable_effects_before_publication=0,
        ),
    )
    for cohort, on in masks.items():
        v = out["cohorts"][cohort] = dict(n=int(on.sum()), maps=len(np.unique(ids[on])))
        for j, mode in enumerate(KINDS):
            q = d[j][on]
            v[mode] = dict(zip(("odds_log_shift", "cost"), estimate(q.T, ids[on])))
        print(
            cohort, v["n"], np.round(v["joint"]["odds_log_shift"], 4), np.round(v["joint"]["cost"], 4), flush=True
        )
    for k, pairs in combos.items():
        v = np.concatenate([m for _, m in pairs])
        ix = np.concatenate([np.full(len(m), i) for i, m in pairs])
        out[k] = dict(n=len(ix), worlds=len(pairs), **dict(zip(("odds_log_shift", "cost"), estimate(v.T, ix))))
    save(f"penalty_{age}", out)


if __name__ == "__main__":
    (compute if sys.argv[1] == "run" else report)(*map(int, sys.argv[2:]))
