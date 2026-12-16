"""Separate imminent-death tradeoffs in look histories and re-read current frames with HUD or threat exposure.
Subgroup membership is derived after predictions, never used by the policy."""

from .common import C, Data, OUT, np, dump, measure
from .release import roots


def main():
    d = Data()
    r = np.load(OUT / "grade.npz")
    ep, ts, end = np.array(roots(d)).T
    np.testing.assert_array_equal(ep, r["ep"])
    tt = d.starts[ep, None] + ts[:, None] + np.arange(32, 64)
    risk = d.l["s_body"][tt, 0]
    die = r["death"].astype(bool)
    np.testing.assert_array_equal(die[:, -1], end)
    np.testing.assert_array_equal(d.l["t_terminated"][tt - ep[:, None]], die)
    result = {}
    survive = ~die
    for k in ("published", "candidate", "uniform"):
        loss = r[k + "_cont"].mean(1)
        base = r["uniform_cont"].mean(1)
        resp = {}
        for label, cond in [
            ("low", risk <= 3),
            ("one", risk == 1),
            ("normal", risk > 3),
            ("ordinary", end[:, None] == 0),
            ("ending", end[:, None] == 1),
            ("hurt", r["reward"] < 0),
            ("other", r["reward"] >= 0),
        ]:
            sel = cond & survive
            resp[label] = dict(per_obs=measure(ep, loss, sel, base), total=float((loss - base)[sel].sum()))
        result[k] = resp
        print(
            k,
            [
                (label, r0["per_obs"]["n"], round(r0["total"], 3))
                for label, r0 in resp.items()
                if r0["per_obs"]
            ],
        )
    a = np.load(OUT / "decision.npz")
    ids = a["ep"]
    cur = d.starts[ids] + a["time"]
    health = d.l["s_body"][cur, 0]
    score = a["actual"][:, :, 1]
    death = a["d"].astype(bool)
    low = health <= 3
    xy = d.l["s_zombies_p"][cur].astype(int) - d.l["s_pos"][cur, None] + [3, 4]
    cover = (np.abs(xy[:, :, None] - C.CENTRES.numpy()[None, None]).max(-1) <= 1) & d.l["s_zombies_m"][
        cur, :, None
    ]
    seen = cover.any(1)
    available = seen.any(1)
    win = np.max(np.abs(C.CENTRES.numpy() - [7, 0]), 1) <= 1
    options = {
        "health": np.broadcast_to(win, seen.shape),
        "zombie": seen,
        "both": seen & win,
        "neither": (~seen) & (~win),
    }
    for group, sel in [("terminal", death), ("near", low & ~death), ("other", ~low & ~death)]:
        entry = {}
        for target, mask in options.items():
            active = mask.any(1) & sel & available
            pred = (score * mask).sum(1) / mask.sum(1).clip(min=1)
            entry[target] = measure(ids, pred, active, score.mean(-1))
        result[group] = entry
        print(
            group,
            [
                (k, v["n"], round(v["difference"], 4), np.round(v["ci95"], 4))
                for k, v in entry.items()
                if v and v["ci95"]
            ],
        )
    dump("risk", result)


if __name__ == "__main__":
    main()
