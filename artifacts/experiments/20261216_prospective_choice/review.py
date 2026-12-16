"""Recheck AP1 world diagnostics with paired rows, independent game counts, and clustered uncertainty."""

from .lab import np, read, write, save, measure, WD, W, S, OUT


def regress(v):
    e = v[:, 0].astype(int)
    U, groups = np.unique(e, return_inverse=True)
    pair = np.unique(v[:, 3:5], axis=0, return_inverse=True)[1].reshape(-1)
    levels = np.bincount(pair)
    flags = np.stack([(pair == k) for k in np.where(levels >= 10)[0]], 1)
    raw = np.column_stack([np.ones(len(e)), np.log(v[:, 6] / v[:, 5]), np.log(v[:, 7]), v[:, 8]])

    def fit(x, y):
        w = np.zeros(x.shape[1])
        for _ in range(50):
            p = 1 / (1 + np.exp(-np.clip(x @ w, -60, 60)))
            H = x.T @ (x * (p * (1 - p))[:, None]) + 1e-7 * np.eye(len(w))
            w += np.linalg.solve(H, x.T @ (y - p))
        bread = np.linalg.inv(H)
        s = np.zeros((len(U), x.shape[1]))
        np.add.at(s, groups, x * (y - p)[:, None])
        robust = bread @ s.T @ s @ bread * (len(U) / (len(U) - 1)) * ((len(x) - 1) / (len(x) - len(w)))
        return dict(
            coef=w[:4],
            naive=np.sqrt(bread.diagonal()[:4]),
            cluster=np.sqrt(robust.diagonal()[:4]),
            count_interval=w[1] + np.array([-1.0, 1.0]) * 1.96 * np.sqrt(robust[1, 1]),
        )

    info = {}
    for name, k in [("intact", 9), ("empty", 10), ("zero", 11), ("held", 12)]:
        y = v[:, k] == v[:, 4]
        info[name] = dict(
            raw=fit(raw, y),
            types=fit(np.c_[raw, flags], y),
            vs_empty=measure(e, y, y=v[:, 10] == v[:, 4]),
            vs_zero=measure(e, y, y=v[:, 11] == v[:, 4]),
        )
    return info


def check():
    stale = OUT / "stale.npz"
    if not stale.exists():
        preserved = OUT.parent / "diagnostic_rows.npz"
        if preserved.exists():
            x = np.load(preserved)["stale_x"]
        else:
            x = np.load("/tmp/claude-1000/s/311812486044/scratchpad/codex_s1/stale_rows.npz")["x"]
        save("stale", x=x)
    x = np.load(stale)["x"]
    results = dict(stale=regress(x))
    cpu = read(WD / "cpu_readings.json")
    coef = next(z for k, z in cpu["stale"].items() if k.startswith("logistic"))
    np.testing.assert_allclose(
        [p["coef"] for p in coef.values()], results["stale"]["intact"]["raw"]["coef"], atol=1e-5
    )
    for role in ["train400", "dev"]:
        with np.load(S.LABELS / ("s0_" + role + "_labels.npz")) as L:
            ach = L["s_ach"]
            e = np.repeat(np.arange(len(L["ep_T"])), L["ep_T"].astype(int) + 1)
            rr = {}
            for name, k in [("iron_pick", 20), ("diamond", 19), ("iron", 18), ("placed", 10)]:
                ids = ach[:, k].astype(bool)
                rr[name] = dict(
                    total_games=len(np.unique(e[ids])),
                    frames=int(ids.sum()),
                    rate=ids.mean(),
                    train_games=len(set(e[ids & (e % 10 != 9)])),
                    calibration_games=len(set(e[ids & (e % 10 == 9)])),
                )
            results[role] = rr
    with np.load(S.LABELS / "s0_dev_labels.npz") as L:
        a = dict(np.load(W / "s1/results.samples.npz"))
        b = dict(
            np.load(W.parents[1] / "experiments/20261216_s1_dissection/run/s1_uniform/results.samples.npz")
        )
        for k in ["checkpoint_sha256", "episode", "time", "slot", "shard"]:
            np.testing.assert_array_equal(a[k], b[k])
        episodes = a["episode"]
        t = a["time"]
        start = np.r_[0, (L["ep_T"].astype(int) + 1).cumsum()[:-1]][episodes] + t - 1

        def near(k, dist):
            rel = L["s_" + k + "_p"][start] - L["s_pos"][start, None]
            return (L["s_" + k + "_m"][start] & (np.abs(rel).max(-1) <= dist)).any(1)

        contexts = {
            "all": t > 0,
            "zombie adjacent": near("zombies", 1),
            "skeleton within 4": near("skeletons", 4),
            "arrow within 2": near("arrows", 2),
            "night (light < 0.5)": L["s_light"][start] < 0.5,
        }
        outcomes = {
            "death": L["t_terminated"][start - episodes].astype(bool),
            "negative_reward": L["t_reward"][start - episodes] < 0,
        }
        results["danger"] = {}
        for k, mask in contexts.items():
            row = {}
            for name, v in outcomes.items():
                z = [
                    s["generated_term"].astype(bool) if name == "death" else s["generated_r"] < 0
                    for s in [a, b]
                ]
                row[name] = measure(episodes, z[0], mask, z[1])
                for i, tag in enumerate(["eye", "uniform"]):
                    ref = cpu["danger"][tag][k][name]
                    np.testing.assert_allclose(
                        [z[i][mask].mean(), v[mask].mean()], [ref["mean"], ref["reference"]]
                    )
            results["danger"][k] = row
        save(
            "s1_outcomes",
            ep=episodes,
            t=t,
            **outcomes,
            **{"mask" + str(i): v for i, v in enumerate(contexts.values())},
        )
    print(results["stale"]["intact"], results["train400"])
    write("diagnostics", results)


if __name__ == "__main__":
    check()
