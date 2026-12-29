"""Recount Claude's exact-camera terminal checks from the recorded rows. No inference."""

from pathlib import Path
from functools import lru_cache
import numpy as np, json, hashlib

REF = Path.home() / ".cache/saccade_runs/20261227_ap16_mazes"
SCENE = REF.parent / "20261223_maze_judge"
ROOT = Path(__file__).resolve().parent


def ratio(a, b, maze):
    i = maze.astype("int64")
    x = np.bincount(i, a.astype(float))
    y = np.bincount(i, b.astype(float))
    enough = np.flatnonzero((x != 0) | (y != 0))
    rand = np.random.default_rng(0).choice(enough, (4000, len(enough)))
    return [float(x.sum() / y.sum()), *np.quantile(x[rand].sum(1) / y[rand].sum(1), [0.025, 0.975]).tolist()]


def mean(a, m):
    return ratio(a, np.ones(len(m)), m)


def pictures():
    a, b = [np.load(REF / f"pictures{name}.npz")["rows"] for name in ("", "-december")]
    assert np.array_equal(a[:, :3], b[:, :3])
    report = {}
    for group, indices in [("recent", [0]), ("under_30", [1]), ("at_least_30", [4]), ("all_returns", [1, 4])]:
        select = np.isin(a[:, 2], indices)
        m = a[select, 0]
        report[group] = dict(
            cells=int(select.sum()),
            walks=len(np.unique(m)),
            ratio=ratio(a[select, 3], b[select, 3], m),
            first_draw=ratio(a[select, 5], b[select, 5], m),
            cost_when_withheld=ratio(a[select, 4], a[select, 3], m),
            old_cost_when_withheld=ratio(b[select, 4], b[select, 3], m),
        )
    with np.load(SCENE / "panel/dev.npz") as f:
        t = f["cell_label"] == 4
        assert t.sum() == report["all_returns"]["cells"]
        assert (f["cell_angle"][t] < 30).sum() == report["under_30"]["cells"]
    return report


def reward():
    new, old = [np.load(REF / f"rewards{name}.npz") for name in ("", "-december")]
    a, b = new["rows"], old["rows"]
    order = lambda x: np.lexsort((x[:, 1], x[:, 0]))
    assert len(np.unique(a[:, :2], axis=0)) == len(a) == len(b) == 96000
    old_order = np.array_equal(a[:, :3], b[:, :3])
    i = order(a)
    a = a[i].astype("float64")
    b = b[order(b)].astype("float64")
    assert np.array_equal(a[:, :4], b[:, :4])
    m = a[:, 0].astype(int)
    pay = new["paid"][i]
    with np.load(SCENE / "panel/dev.npz") as f:
        fact = {k: f[k] for k in f.files if k.startswith("count_") or k == "mazes"}

    @lru_cache(None)
    def recorded(g, j):
        with np.load(SCENE / "raw" / f"raw-{g:05d}.npz") as z:
            return z[f"{j}_action"], z[f"{j}_touched"].astype(int)

    hits = []
    for j in np.flatnonzero(fact["count_touched"] >= 0):
        ix, t, obj = (int(fact[key][j]) for key in ("count_maze", "count_t", "count_touched"))
        action, touched = recorded(*fact["mazes"][ix])
        if action[t] != fact["count_action"][j] or (t and (touched[t - 1] >> obj) & 1):
            continue
        ye = ix * 1000 + t
        assert (
            a[ye, 0] == ix and a[ye, 1] == t + 1 and bool(a[ye, 2]) == (obj == int(fact["count_prompt"][j]))
        )
        hits.append(ye)
    assert len(hits) == len(set(hits)) == 1218
    h = np.asarray(hits)
    report = dict(
        rows=len(a),
        same_order=bool(old_order),
        same_after_join=True,
        ap16_millinat=mean(-1000 * a[:, 4], m),
        previous_millinat=mean(-1000 * b[:, 4], m),
        change_millinat=mean(1000 * (b[:, 4] - a[:, 4]), m),
    )
    for name, mask in [("asked", a[h, 2] > 0), ("other", a[h, 2] == 0)]:
        j = h[mask]
        report[name] = dict(
            count=len(j),
            measured=mean(pay[j], m[j]),
            complement=mean(np.where(a[j, 2] > 0, np.exp(a[j, 4]), 1.0 - np.exp(a[j, 4])), m[j]),
        )
    return report


def rounds():
    v = np.load(REF / "rounds.npz")
    gift, cam = v["gifts"].astype(float), v["pictures"].astype(float)
    ret = np.isin(cam[:, 2], [1, 4])
    assert int(ret.sum()) == 6928
    test = cam[ret]
    return {
        name: dict(
            reward_millinat_cost=mean(1000 * (gift[:, 3] - gift[:, 3 + k]), gift[:, 0]),
            all_return_color_ratio=ratio(test[:, 3 + k], test[:, 3], test[:, 0]),
        )
        for k, name in enumerate(v["names"])
    }


if __name__ == "__main__":
    stats = dict(pictures=pictures(), reward=reward(), rounds=rounds())
    for k, entry in stats.items():
        print(k, str(entry)[:639])
    stats["source"] = {
        name: hashlib.sha256((REF / f"{name}.npz").read_bytes()).hexdigest()
        for name in ("pictures", "pictures-december", "rewards", "rewards-december", "rounds")
    }
    (ROOT / "reference_audit.json").write_text(json.dumps(stats, indent=1) + "\n")
