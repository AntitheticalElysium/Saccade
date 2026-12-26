"""Is the first new observation's *predicted* light code sensitive to earlier evidence in useful ways?"""

from paired import np, D, dump, estimate, bootstrap, ci


def study(name):
    z = dict(np.load(D / f"illumination_{name}.npz"))
    tr = z["truth"]
    levels = z["target"]
    ids = z["i"]
    assert len(tr) == 35 and len(np.unique(ids)) == 35
    assert (levels >= 0.5).sum() == 8

    def level(a):
        return a @ z["beta"][:-1] + z["beta"][-1]

    ordinary = level(tr)
    read = level(z["on"]).mean(1)
    blank = level(z["off"]).mean(1)
    altered = level(z["early"]).mean(1)

    def mse(a):
        return ((a - tr[:, None, :]) ** 2).mean((1, 2))

    on = mse(z["on"])
    off = mse(z["off"])
    changed = mse(z["early"])
    summary = dict(
        real_r2=1 - ((ordinary - levels) ** 2).sum() / np.square(levels - levels.mean()).sum(),
        real_corr=np.corrcoef(ordinary, levels)[0, 1],
        real_range=[ordinary.min(), ordinary.max()],
        predicted_range=[read.min(), read.max()],
        blank_range=[blank.min(), blank.max()],
        lag=np.quantile(z["t"], [0, 0.5, 1]),
        max_control=float(z["control"].max()),
        max_empty=float(abs(z["off"] - z["off"][0]).max()),
        monitor_slope=z["beta"],
        eligible=ids,
    )

    def corr(x, y):
        n = bootstrap(len(x))
        m1 = (n @ x) / len(x)
        m2 = (n @ y) / len(x)
        s = (n @ (x * y)) / len(x) - m1 * m2
        norm = np.sqrt(np.maximum(1.0e-24, (n @ x**2 / len(x) - m1**2) * (n @ y**2 / len(y) - m2**2)))
        return ci(s / norm)

    summary["corr"] = corr(read.astype(float), levels.astype(float))
    summary["corr_duration"] = corr(read.astype(float), z["t"].astype(float))
    results = dict(
        own_error=on,
        masked_error=off,
        initial_error=changed,
        advantage=off - on,
        shift=changed - on,
        real=ordinary,
        tod=levels,
        pred=read,
        blank=blank,
        early=altered,
        scalar_gain=(blank - levels) ** 2 - (read - levels) ** 2,
        earlier_key_scalar=(altered - levels) ** 2 - (read - levels) ** 2,
        abs_key_change=abs(altered - read),
        delta=read - blank,
        abs_effect=abs(z["on"] - z["off"]).mean((1, 2)),
        abs_effect_early=abs(z["early"] - z["on"]).mean((1, 2)),
        last_scalar=level(z["prior"]),
        within_last=((z["prior"] - tr) ** 2).mean(1),
    )
    for tag, m in [("all", levels >= 0), ("bright", levels >= 0.5), ("dim", levels < 0.5)]:
        h = summary[tag] = dict(
            n=int(m.sum()), **dict(zip(results, estimate([s[m] for s in results.values()], ids[m])))
        )
        b = bootstrap(int(m.sum()))
        h["relative"] = ci((b @ on[m]) / (b @ off[m]))
        h["raw_win"] = int((on[m] < off[m]).sum())
        print(
            name,
            tag,
            *[
                k + " " + str(np.round(h[k], 5))
                for k in ("relative", "real", "pred", "blank", "scalar_gain", "shift", "abs_key_change")
            ],
        )
    print(
        name,
        summary["real_r2"],
        summary["real_corr"],
        summary["corr"],
        summary["max_control"],
        summary["max_empty"],
    )
    return summary


if __name__ == "__main__":
    res = {name: study(name) for name in ("old", "new") if (D / f"illumination_{name}.npz").exists()}
    if len(res) == 2:
        np.testing.assert_array_equal(res["old"]["eligible"], res["new"]["eligible"])
    if res:
        dump("illumination", res)
