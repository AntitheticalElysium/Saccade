"""Which part of improving prediction can affect a decision?"""

from .core import load, write, log, se, np, save


def parts(values, ref):
    y = values["y"]
    y.argmax(-1)
    n = len(y)
    root = np.arange(n)
    a = values[ref].argmax(2)
    p = y[root, a]
    dif = np.ptp(y, axis=1)
    rows = {"alternatives": (dif > 0.01).astype(float)}
    for k, u in values.items():
        if k in ["y", "e"]:
            continue
        z = u - y
        shared = z.mean(2, keepdims=True)
        common = (shared**2).mean((0, 2))
        contrast = ((z - shared) ** 2).mean((0, 2))
        total = (z**2).mean((0, 2))
        np.testing.assert_allclose(common + contrast, total, atol=1e-6, rtol=1e-5)
        b = u.argmax(2)
        earned = y[root, b]
        rows[k] = dict(
            total=total,
            common=common,
            contrast=contrast,
            regret=y.max(1) - earned.mean(0),
            changed=(a != b).mean(0),
            improved=(earned > p + 0.0001).mean(0),
            lost=(earned < p - 0.0001).mean(0),
            correct=(earned >= y.max(1) - 0.0001).mean(0),
        )
    return rows


def run():
    stats = {}
    archive = {}
    for task in ["p", "natural"]:
        for tag in ["q", "autoregressive", "p", "7"]:
            name = task + "_" + tag
            x = load("event_scores_" + task + "_dev_" + tag)
            e = x["e"]
            w = parts(x, "self")
            q = {"options": se(e, w["alternatives"])}
            archive[name + "_e"] = e
            for k in ["self", "recent", "eight", "no_reward", "empty", "frozen", "recall"]:
                q[k] = {v: se(e, b, reference=w[k][v]) for v, b in w["recall"].items()}
                for j, v in w[k].items():
                    archive[name + "_" + k + "_" + j] = v
            stats[name] = q
            log(name, [(k, round(a["difference"], 5)) for k, a in q["self"].items()])
    save("separate", **archive)
    write("separate", stats)


if __name__ == "__main__":
    run()
