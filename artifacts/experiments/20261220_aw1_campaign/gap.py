"""Locate the absolute shortfall versus the old movement-guided action controller at matched DEV keys."""

from analysis import gather, trajectories, judge, ROOT, np, save
from scipy.special import log_softmax
from scipy.optimize import minimize_scalar
from pathlib import Path

cache = ROOT.parent / "20261217_memory_in_action/run"


def get(k):
    return np.load(cache / f"dev_actor_{k}.npy", mmap_mode="r")


def calibration():
    tr = gather("samples_curve_625", 32)
    dev = gather("samples_motors")

    def info(z, i, temp):
        use = z["mask"][:, :, 0]
        a = z["label"][:, :, 0][use]
        x = z["score"][:, :, i][use].astype(float)
        lp = log_softmax(np.log(x.clip(min=1e-32)) / temp, axis=1)
        q = lp[np.arange(len(a)), a]
        return [float(-q.mean()), float(np.exp(q).mean()), float(np.exp(lp.max(1)).mean())]

    d = {}
    for i, k in enumerate(tr["names"]):
        temp = minimize_scalar(lambda p: info(tr, i, p)[0], bounds=(0.25, 2.5), method="bounded").x
        d[k] = dict(
            temperature=temp, train=info(tr, i, 1), dev=info(dev, i, 1), rescaled_dev=info(dev, i, temp)
        )
    save("temperature", d)


def run():
    calibration()
    y = gather("games_motors_revise")
    old = np.load(cache / "policy.npz")
    assert np.array_equal(old["ep"], y["rows"])
    base = dict(
        rows=old["ep"],
        action=old["reference_act"],
        done=old["reference_death"],
        reward=old["reference_reward"],
        ach=old["reference_ach"],
        move=old["reference_step"],
    )
    base["choice"] = (old["reference_fix"][:, :, 0] - 1) * 7 + old["reference_fix"][:, :, 1] - 1
    table = {}
    for label, v in [("older", base), ("current", y)]:
        s = trajectories(v)
        live = np.arange(256)[None] < s["length"][:, 0, None]
        for i in range(17):
            used = (v["action"] == i) & live
            col = lambda x: np.c_[x, np.ones(len(x))]
            s[f"action{i}"] = col(used.sum(1))
            s[f"rate{i}"] = np.c_[used.sum(1), live.sum(1)]
            s[f"earn{i}"] = col(np.sum(np.where(used, v["reward"], 0), 1))
        table[label] = s
    judge(table, [("current", "older")], "archive_games", y["rows"])
    z = gather("samples_motors")
    prev = np.load(cache / "motor_test_sight:goal.npz")
    ids = {k: i for i, k in enumerate(z["rows"])}
    r = np.asarray([ids.get(k, -1) for k in get("ep")])
    t = get("t")
    use = (r >= 0) & (t < 256) & get("expert")[:, 0]
    a = get("act")[use, 0]
    idx = r[use], t[use]
    assert np.all(z["mask"][idx][:, 0]) and np.array_equal(a, z["label"][idx][:, 0])
    before = prev["p_full"][:, use].astype(float)
    now = z["score"][idx][:, z["names"].tolist().index("revise")].astype(float)

    def panel(p):
        p = p / p.sum(-1, keepdims=True)
        sums = {}
        for j in range(-1, 17):
            sel = (a == j) if j >= 0 else (a >= 0)
            rows = idx[0][sel]
            tgt = p[np.arange(len(a)), a]
            for name, value in [
                ("log", np.log(tgt.clip(min=1.0e-35))),
                ("mode", a == p.argmax(1)),
                ("mass", tgt),
            ]:
                sums[name + str(j)] = np.c_[
                    np.bincount(rows, weights=value[sel], minlength=320), np.bincount(rows, minlength=320)
                ]
        return sums

    judge(
        {"ensemble": panel(before.mean(0)), "first": panel(before[0]), "current": panel(now)},
        [("current", "first"), ("current", "ensemble")],
        "archive_demo",
        z["rows"],
    )


if __name__ == "__main__":
    run()
