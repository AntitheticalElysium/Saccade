"""Summarize coverage by real budget and the recorded 950 return interventions."""

from .audit import EPS, ROOT, save
import numpy as np


def delayed():
    src = ROOT.parent / "20261217_active_recollection/run/returned.npz"
    d = np.load(src)
    rows = d["rows"]
    age = rows[:, 2] - rows[:, 1]
    overlay = d["hit_store_only_hit"] - d["miss_hit"]
    delta = d["hit_hit"] - d["miss_hit"]
    np.testing.assert_equal(delta, overlay)
    cont = d["miss_mse"] - d["hit_mse"]
    assert len(np.unique(rows[:, 0])) == 950
    view = d["hit_visual"] - d["miss_visual"]
    table = {}
    for low, high in [(9, 16), (17, 32), (33, 64), (65, 128), (129, 256), (9, 64), (65, 256)]:
        m = (age >= low) & (age <= high)
        ind = np.flatnonzero(m)
        draws = np.random.default_rng(14235).choice(ind, size=(4000, len(ind)))
        table[f"{low}-{high}"] = dict(
            count=len(ind),
            changed=rows[m, 6].sum(),
            correct_gained=(delta[m] > 0).sum(),
            correct_lost=(delta[m] < 0).sum(),
            terrain_gain=delta[m].mean(),
            mse_gain=cont[m].mean(),
            mse_ci=np.percentile(cont[draws].mean(1), [2.5, 97.5]),
            visual_gain=view[m].mean(),
            visual_ci=np.percentile(view[draws].mean(1), [2.5, 97.5]),
        )
    print(table["9-64"], table["65-256"])
    save("delay", table)


def corpus():
    src = np.load(ROOT.parents[1] / "eda/s0/s0_train_labels.npz")
    t = src["ep_T"].astype(int)
    rows = {}
    for eps in EPS:
        use = np.isclose(src["ep_eps"], eps)
        frac = t[use].sum() / t.sum()
        rows[str(eps)] = dict(
            lives=use.sum(), transitions=t[use].sum(), time_share=frac, delta_points=100 * (0.25 - frac)
        )
    print(t.sum(), rows)
    save("budget", rows)


if __name__ == "__main__":
    delayed()
    corpus()
