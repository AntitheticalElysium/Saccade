"""Repeat two specific donor tests without using the common setting of the focal rule."""

from cpu_mamba import D, R, E, NEW, NAME, note, load
from forecast_metrics import c, late, tired, wake, target, signed
from cross import prep
from amount import forecast
from paired import dump
from design import meta
import torch
import numpy as np
import gc

assert NEW and E == 2


def choose(m, key, default, seed):
    g = []
    rng = np.random.default_rng(seed)
    for e in np.unique(m["eps"]):
        a, b = m["eps"], m[key]
        bins = {
            n: list(rng.permutation(np.flatnonzero((a == e) & (b == n)))) for n in np.unique(b) if n != default
        }
        while True:
            use = sorted([k for k in rng.permutation(list(bins)) if len(bins[k]) > 1], key=lambda k: -len(bins[k]))
            if len(use) < 2:
                break
            g.append([bins[k].pop() for k in use[:2] for _ in range(2)])
    g = np.array(g)
    x = m[key][g]
    assert len(np.unique(g)) == g.size and np.all(x != default)
    assert (x[:, 0] == x[:, 1]).all() and (x[:, 2] == x[:, 3]).all() and (x[:, 1] != x[:, 2]).all()
    assert (np.ptp(m["eps"][g], axis=1) == 0).all()
    return g


def assess(v, m, ties):
    report = signed(v, "", m, ties)
    if not report:
        return {}
    values = v[ties]
    sel = m[ties]
    d = np.where(sel, values, 0.0).sum((1, 2))
    n = sel.sum((1, 2))
    q = (d.sum() - d) / (n.sum() - n)
    report["without_each_range"] = [float(q.min()), float(q.max())]
    report["sums"] = d
    report["counts"] = n
    return report


def report(tables, m):
    all_ = {}
    for name, (g, v) in tables.items():
        x = all_[name] = dict(groups=g, settings=m[name][g])
        full = np.full((len(target), 2, 2520, 7), np.nan)
        full[g] = v
        y = m[name].astype(int)
        q = {"late": late, "first64": c["clock"] < 64, "late_awake": late & ~tired, "late_asleep": late & tired}
        vals = dict(actual=full[:, 0, :, 6] - full[:, 1, :, 6])
        if name == "zombie_damage":
            z = np.load(D / "contacts.npz")["attacks"]
            rival = y.copy()
            rival[g] = y[g[:, [2, 3, 0, 1]]]
            q["late_clean"] = (
                (z == 1) & ~tired & late & (c["health"] > np.maximum(y, rival)[:, None]) & (c["new_ach"] == 0)
            )
            q["attack"] = late & (z > 0) & ~tired
            q["late_ordinary"] = late & ~tired & (z == 0)
            lp = full[:, :, :, :6]
            ratio = lambda h: np.take_along_axis(lp, h[:, None, None, None], axis=-1)[:, :, :, 0]
            rel = ratio(y) - ratio(rival)
            off = np.exp(lp[:, :, :, 1:])
            amt = (off @ np.arange(1.0, 6.0)) / off.sum(-1)
            vals["nominal_odds"] = rel[:, 0] - rel[:, 1]
            vals["signed_amount"] = np.sign(y - rival)[:, None] * (amt[:, 0] - amt[:, 1])
        else:
            q["first_sleep"] = tired & ~wake["had"]
            q["later_sleep"] = tired & wake["had"]
            q["first_late"] = q["first_sleep"] & late
            q["first_waking"] = wake["first"]
        for tag, mask in q.items():
            x[tag] = {a: assess(ar, mask, g) for a, ar in vals.items()}
            print(
                name,
                tag,
                *[
                    n + " " + str(s.get("n")) + " %.5f [%.5f,%.5f]" % tuple(s["delta"])
                    for n, s in x[tag].items()
                    if s
                ],
                flush=True,
            )
    dump("nonstandard", all_)


@torch.no_grad()
def main():
    m = meta()
    orders = {k: choose(m, k, n, seed) for k, n, seed in (("zombie_damage", 2, 484), ("fatigue_period", 30, 485))}
    np.savez_compressed(D / "rare_settings.npz", **orders)
    model, cfg = load()
    bins = model.outcome.bin_of(-0.1 * torch.arange(6))
    assert len(bins.unique()) == 6
    tables = {}
    for name, order in orders.items():
        scores = []
        for j, ids in enumerate(order):
            dest = R / f"variant_{name}_{j}.npz"
            if not dest.is_file():
                states = [prep(model, cfg, int(i)) for i in ids]
                rows = []
                for i, e in enumerate(states):
                    out = []
                    for swap in (1, 2):
                        pred, y = forecast(model, e, states[i ^ swap], bins)
                        out.append(np.column_stack((pred, y)))
                    rows.append(np.stack(out))
                arr = np.stack(rows)
                assert np.isfinite(arr).all()
                for ix, who in enumerate(ids):
                    mark = c["clock"][who] < 64
                    np.testing.assert_array_equal(arr[ix, 0, mark], arr[ix, 1, mark])
                with dest.with_suffix(".part").open("wb") as f:
                    np.savez_compressed(f, ids=ids, arr=arr)
                dest.with_suffix(".part").replace(dest)
                note(name, j + 1, "of", len(order))
                del states
                gc.collect()
            a = np.load(dest)
            np.testing.assert_array_equal(a["ids"], ids)
            scores.append(a["arr"])
        tables[name] = (order, np.stack(scores))
    report(tables, m)
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    main()
