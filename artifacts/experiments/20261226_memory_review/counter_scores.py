"""How often does an agent recognize that the same touch should pay in one instruction history only?"""

from paired import np, D, dump, estimate, load, json


def main():
    frames = {}
    tasks = {}
    reports = {}
    for name in ("new", "old"):
        p = D / f"pay_{name}.npz"
        if not p.exists():
            continue
        f = np.load(p)
        ids = f["i"]
        assert np.array_equal(ids, np.arange(96))
        pred = f["pred"].astype(float)
        y = f["y"].astype(int)
        x = f["touch"]
        req = f["req"]
        if frames:
            for col in ("y", "touch", "req", "n"):
                np.testing.assert_array_equal(frames["source"][col], f[col])
        else:
            frames["source"] = f
        actual = np.take_along_axis(pred, y[..., None], axis=-1)[..., 0]
        pay = pred[..., 1]
        rel = pay - pred[..., 0]
        raw = load("maze", 2, "rewards", name == "old")
        q = raw["rows"]
        truth = q[np.lexsort((q[:, 1], q[:, 0]))].reshape(96, 1000, -1)
        np.testing.assert_array_equal(truth[:, :, 2], y[:, 0])
        good = (((x >> req[:, 0]) & 1) == y[:, 0]).all(1)
        assert good.sum() == 94
        original = good.copy()
        if (D / "reset_eligibility.json").exists():
            v = json.loads((D / "reset_eligibility.json").read_text())
            for a in v["summary"]["dev"]["conflicting"]:
                idx = a["id"]
                np.testing.assert_array_equal(req[idx, 1:, 0], a["redrawn"])
                good[idx] = False

        u = reports[name] = dict(
            games=int(good.sum()),
            native_diff=float((actual[:, 0] - truth[:, :, 4]).mean()),
            native_abs=float(abs(actual[:, 0] - truth[:, :, 4]).mean()),
            native_corr=np.corrcoef(actual[:, 0].ravel(), truth[:, :, 4].ravel())[0, 1],
        )
        assert abs(u["native_diff"]) < 0.0003
        print(name, u)
        tasks[name] = {}
        for keys, sl in (("original", slice(0, 1)), ("alternative", slice(1, 3))):
            p0 = actual[:, sl]
            mask = y[:, sl] > 0
            signs = (np.argmax(pred[:, sl], -1) == y[:, sl]).astype(float)
            base = good[:, None, None]
            tag = u[keys] = {}
            allmask = base & (mask | ~mask)
            line = allmask.astype(int) * ids[:, None, None]
            for n, keep in (
                ("all", allmask),
                ("paid", base & mask),
                ("zero", base & ~mask),
                ("wrong", base & ~mask & (x[:, None] > 0)),
                ("touch", allmask & (x[:, None] > 0)),
            ):
                w = tag[n] = dict(n=int(keep.sum()), worlds=len(np.unique(line[keep])))
                tasks[name][keys + "_" + n] = (line[keep], p0[keep], signs[keep])
                w["loss"], w["accuracy"] = estimate([-p0[keep], signs[keep]], line[keep])
                print(name, keys, n, w["n"], round(w["loss"][0], 5), round(w["accuracy"][0], 4))
        # y[j,t] arrives after action t. Same past excludes only differences through t-1.
        assert np.all((np.sum(y[:, 1:], axis=1) > 0) <= (x > 0))
        split = y[:, 1] != y[:, 2]
        past = np.column_stack([np.zeros(96, int), split.astype(int).cumsum(1)[:, :-1]])
        same = past == 0
        recent = (past - np.hstack([np.zeros((96, 64), int), past[:, :-64]])) == 0
        timed = good[:, None] & split
        assert np.all(x[timed] > 0)
        plus = np.where(y[:, 1] > 0, 1, 2)
        minus = 3 - plus
        pick = lambda a, k: np.take_along_axis(a, k[:, None], axis=1)[:, 0, :]
        a, b = pick(rel, plus), pick(rel, minus)
        hi, lo = pick(pay, plus), pick(pay, minus)
        stats = dict(
            log_odds=a - b,
            prob_difference=np.exp(hi) - np.exp(lo),
            rank=(a > b).astype(float) + 0.5 * (a == b),
            both=(a > 0) & (b < 0),
            paid=a > 0,
            refused=b < 0,
            assigned=-0.5 * (hi + pick(pred[..., 0], minus)),
        )
        frames[name] = stats
    if not reports:
        return
    arms = {n: v for n, v in frames.items() if n != "source"}
    if len(arms) == 2:
        arms["difference"] = {n: v * 1.0 - arms["old"][n] for n, v in arms["new"].items()}
        reports["difference"] = {}
        d = reports["difference"]["by_policy"] = {}
        for k, (idx, x, b) in tasks["new"].items():
            ids, u, r = tasks["old"][k]
            np.testing.assert_array_equal(ids, idx)
            d[k] = dict(zip(["loss_reduction", "accuracy_gain"], estimate([x - u, b - r], idx)))
        assert len(d) > 0
    for label, data in arms.items():
        z = reports[label]["pair"] = {}
        for k, on in (
            ("original_selection", original[:, None] & split),
            ("original_same_history", original[:, None] & split & same),
            ("all", timed),
            ("same_history", timed & same),
            ("recent", timed & recent),
            ("off", timed & ~recent),
            ("large", timed & (f["n"][:, None] == 6)),
            ("large_matched", timed & same & (f["n"][:, None] == 6)),
        ):
            if not on.any():
                continue
            group = np.where(on)[0]
            s = z[k] = dict(
                n=len(group),
                worlds=len(np.unique(group)),
                **dict(zip(data, estimate([v[on] for v in data.values()], group))),
            )
            print(
                label,
                k,
                len(group),
                s["worlds"],
                *[n + " %.4f [%.4f,%.4f]" % tuple(s[n]) for n in ("both", "log_odds", "prob_difference", "rank")],
            )
    dump("goal_rewards", reports)


if __name__ == "__main__":
    main()
